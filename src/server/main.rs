//! Single-worker OpenAI-compatible server. No HTTP request bodies are logged.
use hayase::service;
mod format;
mod metrics;
mod stop;
mod worker;
use axum::serve::Listener;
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
    model_alias: Option<Arc<str>>,
    auth: Arc<str>,
    context: usize,
    activity: Arc<tokio::sync::Semaphore>,
}

pub(super) fn start() -> Result<(), Error> {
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
// Keep legacy checkpoints and custom server configurations unchanged.
fn server_defaults(args: &mut Vec<std::ffi::OsString>, fallback: &str) -> String {
    let Some(model) = args
        .windows(2)
        .rev()
        .find(|pair| pair[0] == "--model")
        .map(|pair| std::path::Path::new(&pair[1]))
    else {
        return fallback.into();
    };
    let gsq = match model.file_name().and_then(|name| name.to_str()) {
        Some(
            "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
            | "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf",
        ) => false,
        Some("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf") => true,
        _ => return fallback.into(),
    };
    if cfg!(feature = "hip") && !args.iter().any(|a| a == "--config") {
        let mut defaults = vec!["--config".into(), "auto".into()];
        for (flag, file) in [
            ("--stream-json", "tokenizer.json"),
            (
                "--dspark",
                "DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf",
            ),
            ("--ple", "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"),
        ] {
            if (flag == "--ple" && !gsq) || args.iter().any(|a| a == flag) {
                continue;
            }
            let mut path = model.with_file_name(file);
            if flag == "--dspark" && !path.is_file() {
                path = model.with_file_name("extra").join(file);
            }
            if path.is_file() {
                defaults.extend([flag.into(), path.into_os_string()]);
            }
        }
        args.splice(..0, defaults);
    }
    "hayase-deepseek-v4.1-flash-1214".into()
}

async fn run() -> Result<(), Error> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help") {
        println!(
            "Set HAYASE_API_KEY and HAYASE_CHAT_TEMPLATE (optional with a built-in renderer), then run hayase-server [--config PRESET] --model GGUF [--stream-json TOKENIZER] [engine options]. Optional: HAYASE_SAMPLING_MODE (custom, recipe, greedy), HAYASE_BIND (127.0.0.1:8091), HAYASE_ALLOWED_IPS, HAYASE_MODEL_ID, HAYASE_MODEL_ALIAS, HAYASE_VISION_ENCODER, HAYASE_VISION_MODEL and HAYASE_MMPROJ. On HIP, published 1214 shards select the preset and load adjacent tokenizer.json and DSpark files automatically unless --config is set. Prefix reuse is on by default."
        );
        return Ok(());
    }
    let key = env::var("HAYASE_API_KEY")?;
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("invalid API key".into());
    }
    let bind = env::var("HAYASE_BIND").unwrap_or_else(|_| "127.0.0.1:8091".into());
    let chat = hayase::models::chat::load()?;
    let default_id = server_defaults(&mut args, chat.default_model_id());
    let model = env::var("HAYASE_MODEL_ID").unwrap_or(default_id);
    let allow = env::var_os("HAYASE_ALLOWED_IPS");
    let allow = allow
        .as_ref()
        .map(|s| s.to_str().ok_or("invalid HAYASE_ALLOWED_IPS"))
        .transpose()?;
    let listener = service::Ingress::bind(&bind, allow).await?;
    let (jobs, rx) = mpsc::channel(CAPACITY - 1);
    let (ready, started) = oneshot::channel();
    let mut worker = Worker::new(rx, ready, chat);
    let (exit, mut stopped) = oneshot::channel();
    std::thread::Builder::new()
        .name("inference".into())
        .spawn(move || {
            let result = hayase::models::serve(args, &mut worker);
            let _ = exit.send(result);
        })?;
    let context = tokio::select! {
        result = &mut stopped => return result?,
        ready = started => ready?,
    };
    eprintln!("Hayase listening on {}", listener.local_addr()?);
    let app = router(Api {
        jobs,
        context,
        activity: Arc::new(tokio::sync::Semaphore::new(CAPACITY)),
        model: model.into(),
        model_alias: env::var("HAYASE_MODEL_ALIAS")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(Into::into),
        auth: format!("Bearer {key}").into(),
    });
    if let Some(path) = env::var_os("NOTIFY_SOCKET") {
        service::ready(&path)?;
    }
    tokio::select! {
        result = &mut stopped => result?,
        result = axum::serve(listener,app) => Ok(result?),
    }
}

fn router(state: Api) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route(
            "/v1/responses",
            post(chat).route_layer(axum::middleware::from_fn(hayase::responses::serve)),
        )
        .route(
            "/v1/responses/input_tokens",
            post(chat).route_layer(axum::middleware::from_fn(hayase::responses::serve)),
        )
        .route_layer(axum::Extension(hayase::responses::ExtendedChat))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth))
        .route("/health", get(health))
        .layer(DefaultBodyLimit::max(24 << 20))
        .with_state(state)
}
const CAPACITY: usize = 3;
async fn health(State(api): State<Api>) -> Json<Value> {
    Json(
        json!({"status":"ok","busy":api.activity.available_permits()<CAPACITY,"context":api.context}),
    )
}
fn constraint_error(code: &str) -> Value {
    json!({"error":{
        "code":code,
        "message":"Requested output constraint was not satisfied",
        "type":"server_error"
    }})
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
async fn chat(
    State(api): State<Api>,
    uri: axum::http::Uri,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let trace = metrics::Trace::new(id, body.as_ref().is_ok_and(|v| v.0["stream"] == true));
    let response = chat_inner(api, uri, body, id, trace.clone()).await;
    trace.update(|r, _| r.status = Some(response.status().as_u16()));
    response
}
async fn chat_inner(
    api: Api,
    uri: axum::http::Uri,
    body: Result<Json<Value>, JsonRejection>,
    id: u64,
    trace: metrics::Trace,
) -> Response {
    let data = match body {
        Ok(Json(v)) => v,
        Err(e) => return error(e.status(), "Invalid request body"),
    };
    if !data["model"]
        .as_str()
        .is_some_and(|id| id == &*api.model || Some(id) == api.model_alias.as_deref())
    {
        return error(StatusCode::BAD_REQUEST, "Invalid model");
    }
    if data["logprobs"] == true || !data["top_logprobs"].is_null() {
        return error(StatusCode::BAD_REQUEST, "logprobs are not supported");
    }
    if !data["parallel_tool_calls"].is_null() && !data["parallel_tool_calls"].is_boolean() {
        return error(
            StatusCode::BAD_REQUEST,
            "Expected boolean parallel_tool_calls",
        );
    }
    let max_tokens = data
        .get("max_completion_tokens")
        .filter(|n| !n.is_null())
        .or_else(|| data.get("max_tokens").filter(|n| !n.is_null()))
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

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let base = json!({"id":format!("chatcmpl-{created}-{id}"),"created":created,"model":&*api.model,"object":if stream{"chat.completion.chunk"}else{"chat.completion"}});
    let guard = Cancel(Arc::default());
    let (tx, mut rx) = mpsc::channel(32);
    let Ok(permit) = api.activity.clone().try_acquire_owned() else {
        trace.outcome("queue_full");
        return error(StatusCode::TOO_MANY_REQUESTS, "Queue full");
    };
    let (admit, waiting) = oneshot::channel();
    let job = Job {
        trace: trace.clone(),
        count_only: uri.path() == "/v1/responses/input_tokens",
        admit,
        permit,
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
    // Bound queue time only. Tokenization, vision, and prefill can take longer.
    match tokio::time::timeout(std::time::Duration::from_secs(30), waiting).await {
        Ok(Ok(())) => (),
        Ok(Err(_)) => return error(StatusCode::SERVICE_UNAVAILABLE, "Worker unavailable"),
        Err(_) => {
            trace.update(|r, t| {
                r.end = Some(t);
                r.result = Some("queue_timeout")
            });
            return error(StatusCode::TOO_MANY_REQUESTS, "Queue timeout");
        }
    }
    match rx.recv().await {
        Some(Part::Started) => {}
        Some(Part::InputTokens(tokens)) => {
            trace.outcome("count");
            return Json(json!({"object":"response.input_tokens","input_tokens":tokens}))
                .into_response();
        }
        Some(Part::Length(tokens)) => {
            trace.outcome("context_length");
            let detail = json!({
                "message":format!("Input has {tokens} tokens, context limit is {}", api.context),
                "type":"invalid_request_error",
                "code":"context_length_exceeded",
                "param":"messages",
                "prompt_tokens":tokens,
                "context_length":api.context
            });
            return (StatusCode::BAD_REQUEST, Json(json!({"error":detail}))).into_response();
        }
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
                        trace.outcome("done");yield Ok(Event::default().data("[DONE]"));
                        break;
                    }
                    Some(Part::Failed(code)) => {
                        trace.outcome("constraint");yield Ok(Event::default().data(constraint_error(code).to_string()));
                        break;
                    }
                    _ => {
                        trace.outcome("interrupted");yield Ok(Event::default().data(r#"{"error":{"message":"Inference interrupted","type":"server_error"}}"#));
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
                trace.outcome("done");
                return Json(result).into_response();
            }
            Part::Failed(code) => {
                trace.outcome("constraint");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(constraint_error(code)),
                )
                    .into_response();
            }
            _ => break,
        }
    }
    error(StatusCode::SERVICE_UNAVAILABLE, "Inference interrupted")
}

#[cfg(test)]
mod tests;
