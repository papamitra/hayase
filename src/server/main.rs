//! Single-worker OpenAI-compatible server. No HTTP request bodies are logged.
mod worker;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request, State, rejection::JsonRejection},
    http::StatusCode,
    middleware::{self, Next},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    env,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, oneshot};
use worker::{Job, Part, Worker};

type Error = Box<dyn std::error::Error + Send + Sync>;
#[derive(Clone)]
struct Api {
    jobs: mpsc::Sender<Job>,
    model: Arc<str>,
    auth: Arc<str>,
}

fn main() -> Result<(), Error> {
    #[cfg(feature = "hip")]
    if env::var_os("HSA_ENABLE_MWAITX").is_none() {
        use std::os::unix::process::CommandExt;
        return Err(std::process::Command::new(env::current_exe()?)
            .env("HSA_ENABLE_MWAITX", "0")
            .args(env::args_os().skip(1))
            .exec()
            .into());
    }
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(run())
}
async fn run() -> Result<(), Error> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help") {
        println!(
            "Set HAYASE_API_KEY and HAYASE_CHAT_TEMPLATE, then run hayase-server --config PRESET --model GGUF --stream-json TOKENIZER [engine options]. Optional: HAYASE_BIND (127.0.0.1:8091), HAYASE_MODEL_ID, HAYASE_VISION_ENCODER, HAYASE_VISION_MODEL and HAYASE_MMPROJ. Prefix reuse is on by default."
        );
        return Ok(());
    }
    let key = env::var("HAYASE_API_KEY")?;
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("invalid API key".into());
    }
    let bind = env::var("HAYASE_BIND").unwrap_or_else(|_| "127.0.0.1:8091".into());
    let model =
        env::var("HAYASE_MODEL_ID").unwrap_or_else(|_| "hayase-deepseek-v4.1-flash-1017".into());
    let (jobs, rx) = mpsc::channel(2);
    let (ready, started) = oneshot::channel();
    let mut worker = Worker::new(rx, ready)?;
    let (exit, mut stopped) = oneshot::channel();
    std::thread::Builder::new()
        .name("inference".into())
        .spawn(move || {
            let result = hayase::models::serve(args, &mut worker);
            let _ = exit.send(result);
        })?;
    tokio::select! {
        result = &mut stopped => return result?,
        ready = started => ready?,
    }
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    eprintln!("Hayase listening on {}", listener.local_addr()?);
    let app = router(Api {
        jobs,
        model: model.into(),
        auth: format!("Bearer {key}").into(),
    });
    tokio::select! {
        result = &mut stopped => result?,
        result = axum::serve(listener,app) => Ok(result?),
    }
}

fn router(state: Api) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth))
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .layer(DefaultBodyLimit::max(20 << 20))
        .with_state(state)
}
fn error(status: StatusCode, message: &str) -> Response {
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        s if s.is_server_error() => "server_error",
        _ => "invalid_request_error",
    };
    (
        status,
        Json(json!({"error":{"message":message,"type":kind,"code":status.as_u16()}})),
    )
        .into_response()
}
async fn auth(State(api): State<Api>, req: Request, next: Next) -> Response {
    let token = req
        .headers()
        .get("authorization")
        .map(|h| h.as_bytes())
        .unwrap_or_default();
    if token.len() != api.auth.len()
        || token
            .iter()
            .zip(api.auth.bytes())
            .fold(0u8, |d, (a, b)| d | (a ^ b))
            != 0
    {
        return error(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    next.run(req).await
}
async fn models(State(api): State<Api>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":&*api.model,"object":"model","created":0,"owned_by":"hayase"}]}),
    )
}

// Dropping a handler before headers or an SSE body after headers cancels the same job.
struct Cancel(Arc<AtomicBool>);
impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}
static NEXT: AtomicU64 = AtomicU64::new(1);
async fn chat(State(api): State<Api>, body: Result<Json<Value>, JsonRejection>) -> Response {
    let data = match body {
        Ok(Json(v)) => v,
        Err(e) => return error(e.status(), "Invalid request body"),
    };
    if data["model"].as_str() != Some(&api.model) {
        return error(StatusCode::BAD_REQUEST, "Invalid model");
    }
    let max_tokens = data
        .get("max_tokens")
        .or_else(|| data.get("max_completion_tokens"))
        .map_or(Some(usize::MAX), |n| n.as_u64().map(|n| n as usize));
    let Some(limit) = max_tokens.filter(|&n| n > 0) else {
        return error(StatusCode::BAD_REQUEST, "Invalid token limit");
    };
    if data.get("n").is_some_and(|n| n != 1) || data.get("stream").is_some_and(|v| !v.is_boolean())
    {
        return error(StatusCode::BAD_REQUEST, "Expected n=1 and boolean stream");
    }
    let stream = data["stream"] == true;
    let usage = data["stream_options"]["include_usage"] == true;
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let base = json!({"id":format!("chatcmpl-{created}-{id}"),"created":created,"model":&*api.model,"object":if stream{"chat.completion.chunk"}else{"chat.completion"}});
    let guard = Cancel(Arc::default());
    let (tx, mut rx) = mpsc::channel(32);
    let job = Job {
        id,
        data,
        limit,
        tx,
        cancel: guard.0.clone(),
    };
    if let Err(e) = api.jobs.try_send(job) {
        return match e {
            mpsc::error::TrySendError::Full(_) => {
                error(StatusCode::TOO_MANY_REQUESTS, "Queue full")
            }
            _ => error(StatusCode::SERVICE_UNAVAILABLE, "Worker unavailable"),
        };
    }
    match rx.recv().await {
        Some(Part::Started) => {}
        Some(Part::Invalid(msg)) => return error(StatusCode::BAD_REQUEST, msg),
        _ => return error(StatusCode::SERVICE_UNAVAILABLE, "Worker unavailable"),
    }
    if stream {
        let events = async_stream::stream! {
            let _guard = guard;
            let mut base = base;
            let chunk = |base: &mut Value, delta: Value, finish: Option<&str>| {
                base["choices"] = json!([{"index":0, "delta":delta, "finish_reason":finish}]);
                Event::default().data(base.to_string())
            };
            yield Ok::<_, Infallible>(chunk(&mut base, json!({"role":"assistant"}), None));
            loop {
                match rx.recv().await {
                    Some(Part::Text(key, s)) => yield Ok(chunk(&mut base, json!({(key):s}), None)),
                    Some(Part::Done {reason, mut calls, counts}) => {
                        if !calls.is_empty() {
                            for (i, call) in calls.iter_mut().enumerate() {
                                call["index"] = json!(i);
                            }
                            yield Ok(chunk(&mut base, json!({"tool_calls":calls}), None));
                        }
                        yield Ok(chunk(&mut base, json!({}), Some(reason)));
                        if usage {
                            base["choices"] = json!([]);
                            base["usage"] = counts;
                            yield Ok(Event::default().data(base.to_string()));
                        }
                        yield Ok(Event::default().data("[DONE]"));
                        break;
                    }
                    _ => {
                        yield Ok(Event::default().data(r#"{"error":{"message":"Inference interrupted","type":"server_error"}}"#));
                        break;
                    }
                }
            }
        };
        return Sse::new(events)
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    let mut text = String::new();
    let mut reasoning = String::new();
    while let Some(part) = rx.recv().await {
        match part {
            Part::Text("content", s) => text.push_str(&s),
            Part::Text(_, s) => reasoning.push_str(&s),
            Part::Done {
                reason,
                calls,
                counts,
            } => {
                let mut msg = json!({"role":"assistant","content":text});
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = json!(reasoning);
                }
                if !calls.is_empty() {
                    msg["tool_calls"] = json!(calls);
                }
                let mut result = base;
                result["choices"] = json!([{"index":0,"message":msg,"finish_reason":reason}]);
                result["usage"] = counts;
                return Json(result).into_response();
            }
            _ => break,
        }
    }
    error(StatusCode::SERVICE_UNAVAILABLE, "Inference interrupted")
}

#[cfg(test)]
mod tests;
