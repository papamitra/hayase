//! One resident GPU session, accessed only by its owning thread.
use super::{LIMIT, Prefix, Result, Session, Tokenizer, V, chat, encode};
use crate::server_http::{self, Permit, Progress, RequestQueue};
use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{ffi::OsStr, path::Path, sync::Arc};
use tokio::sync::mpsc;

const MODEL: &str = "Muse-Glimmer-1.5-30B-NVFP4";
const Q8_MODEL: &str = "Muse-Glimmer-1.5-30B-Q8_0";

fn model_id(session: &Session) -> &'static str {
    if session.head.global.is_null() {
        Q8_MODEL
    } else {
        MODEL
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Request {
    prompt: Option<String>,
    messages: Option<Vec<chat::Message>>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<String>,
    reasoning_effort: Option<String>,
    model: Option<String>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<usize>,
    // SillyTavern sends neutral penalties even when they are disabled.
    frequency_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    n: Option<usize>,
    seed: Option<u64>,
    // OpenAI clients may explicitly opt out of storing completions.
    store: Option<bool>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}
type Http<T> = std::result::Result<T, StatusCode>;
struct Job(Request, mpsc::Sender<Http<Value>>, Permit);
#[derive(Clone)]
struct Api {
    model_id: &'static str,
    max_output: usize,
    edited: bool,
    bearer: Arc<str>,
    queue: RequestQueue,
    tx: mpsc::Sender<Job>,
}
impl Api {
    fn auth(&self, h: &HeaderMap) -> std::result::Result<(), StatusCode> {
        if server_http::authorized(h, &self.bearer) {
            Ok(())
        } else {
            Err(StatusCode::UNAUTHORIZED)
        }
    }
}
async fn health(State(api): State<Api>) -> Json<Value> {
    api.queue.health(json!({"uncensor":api.edited}))
}
async fn models(State(api): State<Api>, headers: HeaderMap) -> Http<Json<Value>> {
    api.auth(&headers)?;
    Ok(Json(
        json!({"object":"list","data":[{"object":"model","id":api.model_id,"max_model_len":LIMIT,"max_output_tokens":api.max_output}]}),
    ))
}
async fn complete(
    State(api): State<Api>,
    headers: HeaderMap,
    Json(req): Json<Request>,
) -> Http<Response> {
    dispatch(api, headers, req, false).await
}
async fn conversation(
    State(api): State<Api>,
    headers: HeaderMap,
    Json(req): Json<Request>,
) -> Http<Response> {
    dispatch(api, headers, req, true).await
}
async fn dispatch(api: Api, headers: HeaderMap, req: Request, chat: bool) -> Http<Response> {
    api.auth(&headers)?;
    let stream = req.stream.unwrap_or(false);
    if req.store == Some(true)
        || req.frequency_penalty.unwrap_or_default() != 0.
        || req.presence_penalty.unwrap_or_default() != 0.
        || req.n.unwrap_or(1) != 1
        || (!stream && req.stream_options.is_some())
        || chat != req.messages.is_some()
        || chat == req.prompt.is_some()
        || (!chat && req.reasoning_effort.is_some())
        || req
            .model
            .as_deref()
            .is_some_and(|m| m != MODEL && m != api.model_id)
        || req.temperature.is_some_and(|v| !(0.0..=100.).contains(&v))
        || req.top_p.is_some_and(|v| v <= 0. || v > 1.)
        || req.top_k.unwrap_or(0) > V
        || req.max_tokens.is_some_and(|v| v == 0 || v > api.max_output)
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let (tx, mut rx) = mpsc::channel(32);
    let progress = match api.queue.submit(&api.tx, |guard| Job(req, tx, guard)).await {
        Ok(progress) => progress,
        Err(response) => return Ok(response),
    };
    let first = rx.recv().await.ok_or(StatusCode::SERVICE_UNAVAILABLE)??;
    if !stream {
        return Ok(Json(first).into_response());
    }
    let events = async_stream::stream! {
        yield first;
        while let Some(chunk)=rx.recv().await {
            match chunk {
                Ok(v)=>yield v,
                Err(_)=>{yield json!({"error":{"message":"inference failed"}});return;}
            }
        }
    };
    Ok(server_http::sse(events, progress))
}

fn sample(logits: &[f32], req: &Request, rng: &mut StdRng) -> Result<u32> {
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("invalid logits".into());
    }
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    let order = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b));
    let k = req.top_k.unwrap_or(0);
    if k > 0 && k < ids.len() {
        ids.select_nth_unstable_by(k, order);
        ids.truncate(k)
    }
    if req.top_p.unwrap_or(1.) < 1. {
        ids.sort_unstable_by(order);
    }
    let peak = f64::from(
        ids.iter()
            .map(|&i| logits[i])
            .fold(f32::NEG_INFINITY, f32::max),
    );
    let weight = |i: usize| ((f64::from(logits[i]) - peak) / req.temperature.unwrap()).exp();
    let cutoff = ids.iter().map(|&i| weight(i)).sum::<f64>() * req.top_p.unwrap_or(1.);
    let mut mass = 0.;
    for (i, &id) in ids.iter().enumerate() {
        mass += weight(id);
        if mass >= cutoff {
            ids.truncate(i + 1);
            break;
        }
    }
    let mut draw = rng.random::<f64>() * mass;
    for &id in &ids {
        draw -= weight(id);
        if draw < 0. {
            return Ok(id as u32);
        }
    }
    Ok(*ids.last().unwrap() as u32)
}

fn infer(
    model: &mut Session,
    prefix: &mut Prefix,
    t: &Tokenizer,
    env: Option<&minijinja::Environment<'_>>,
    vision: Option<&super::vision::Vision>,
    mut req: Request,
    max_output: usize,
    progress: &Progress,
    tx: &mpsc::Sender<Http<Value>>,
) -> Http<()> {
    let chat = req.messages.is_some();
    if !chat && (!req.tools.is_empty() || req.tool_choice.is_some()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    match req.tool_choice.as_deref() {
        Some("none") => req.tools.clear(),
        Some("auto") | None => (),
        _ => return Err(StatusCode::BAD_REQUEST),
    }
    let mut images = Vec::new();
    let mut ids = if let Some(messages) = &mut req.messages {
        super::tools::prepare(messages, &req.tools).map_err(|_| StatusCode::BAD_REQUEST)?;
        images = super::vision::collect(messages).map_err(|_| StatusCode::BAD_REQUEST)?;
        chat::encode(
            env.ok_or(StatusCode::NOT_IMPLEMENTED)?,
            t,
            messages,
            &req.tools,
            req.reasoning_effort.as_deref(),
        )
    } else {
        encode(t, req.prompt.as_deref().unwrap())
    }
    .map_err(|_| StatusCode::BAD_REQUEST)?;
    if chat {
        super::vision::expand(&mut ids, &images).map_err(|_| StatusCode::BAD_REQUEST)?;
    }
    let budget = LIMIT.saturating_sub(ids.len()).min(max_output);
    let n = req
        .max_tokens
        .unwrap_or(budget.min(if chat { 1024 } else { 32 }));
    if n == 0 || n > budget {
        return Err(StatusCode::BAD_REQUEST);
    }
    // Image row indices are request-local. Never reuse them by token ID.
    model.image_count = 0;
    let mut isolated = Prefix::default();
    let prefix = if !images.is_empty() {
        *prefix = Prefix::default();
        vision
            .ok_or(StatusCode::NOT_IMPLEMENTED)?
            .project(model, &images)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        &mut isolated
    } else {
        prefix
    };
    drop(images);
    let stream = req.stream.unwrap_or(false);
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let id = format!("cmpl-{:016x}", rand::random::<u64>());
    let model_name = model_id(model);
    let envelope = |choice: Value| json!({"id":id,"created":created,"model":model_name,"object":if !chat{"text_completion"}else if stream{"chat.completion.chunk"}else{"chat.completion"},"choices":[choice]});
    let chunk = |key: &str, s: &str, finish: Option<&str>| {
        let mut c = json!({"index":0,"finish_reason":finish});
        if chat {
            c["delta"] = if finish.is_some() {
                json!({})
            } else {
                json!({(key):s})
            }
        } else {
            c["text"] = json!(s)
        }
        envelope(c)
    };
    if stream {
        tx.blocking_send(Ok(chunk("role", if chat { "assistant" } else { "" }, None)))
            .map_err(|_| StatusCode::GONE)?;
    }
    let mut decoder = t.decode_stream(!chat);
    let mut parser = chat::Parser::default();
    let mut content = String::new();
    let mut reasoning = String::new();
    let greedy = req.temperature.unwrap_or(0.) == 0. || req.top_k == Some(1);
    let mut rng = req
        .seed
        .map(StdRng::seed_from_u64)
        .unwrap_or_else(StdRng::from_os_rng);
    let mut logits = if greedy { vec![] } else { vec![0.; V] };
    let mut prefill = true;
    let result = super::generate_with(
        model,
        &ids,
        n,
        false,
        prefix,
        greedy,
        |m, input| {
            if tx.is_closed() {
                return Err("disconnected".into());
            }
            let token = if greedy {
                m.next(input)?
            } else {
                m.run(input, None, Some(&mut logits))?;
                sample(&logits, &req, &mut rng)?
            };
            if prefill {
                progress.prefill();
                prefill = false;
            }
            Ok(token)
        },
        |token| {
            if tx.is_closed() {
                return Err("disconnected".into());
            }
            if let Some(text) = decoder.step(token)? {
                let part = if chat {
                    parser.push(&text)
                } else {
                    Some(("text", text))
                };
                if let Some((key, s)) = part {
                    if stream {
                        tx.blocking_send(Ok(chunk(key, &s, None)))
                            .map_err(|_| "disconnected")?;
                    } else if key == "reasoning_content" {
                        reasoning.push_str(&s)
                    } else {
                        content.push_str(&s)
                    }
                }
            }
            Ok(())
        },
    )
    .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let mut calls = Vec::new();
    for (name, body) in parser.calls {
        if let Some(call) = super::tools::parse(&name, &body, &req.tools) {
            if stream {
                let mut delta = call.clone();
                delta["index"] = json!(calls.len());
                tx.blocking_send(Ok(envelope(
                    json!({"index":0,"delta":{"tool_calls":[delta]},"finish_reason":null}),
                )))
                .map_err(|_| StatusCode::GONE)?;
            }
            calls.push(call);
        } else if result.len() != n {
            return Err(StatusCode::INTERNAL_SERVER_ERROR);
        }
    }
    let finish = if !calls.is_empty() {
        "tool_calls"
    } else if result.len() == n {
        "length"
    } else {
        "stop"
    };
    let usage = json!({"prompt_tokens":ids.len(),"completion_tokens":result.len(),"total_tokens":ids.len()+result.len()});
    let response = if stream {
        chunk("", "", Some(finish))
    } else {
        let mut c = json!({"index":0,"finish_reason":finish});
        if chat {
            c["message"] = json!({"role":"assistant","content":content});
            if !calls.is_empty() {
                if content.is_empty() {
                    c["message"]["content"] = Value::Null;
                }
                c["message"]["tool_calls"] = json!(calls);
            }
            if !reasoning.is_empty() {
                c["message"]["reasoning_content"] = json!(reasoning)
            }
        } else {
            c["text"] = json!(content)
        }
        let mut v = envelope(c);
        v["usage"] = usage.clone();
        v
    };
    tx.blocking_send(Ok(response))
        .map_err(|_| StatusCode::GONE)?;
    if req.stream_options.is_some_and(|o| o.include_usage) {
        let mut last = envelope(Value::Null);
        last["choices"] = json!([]);
        last["usage"] = usage;
        tx.blocking_send(Ok(last)).map_err(|_| StatusCode::GONE)?;
    }
    Ok(())
}
fn assistant_path(dir: &Path, setting: Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    match setting {
        Some(value) if value == "off" => None,
        Some(value) => Some(value.into()),
        None => {
            let path = dir.join("assistant");
            path.is_dir().then_some(path)
        }
    }
}

#[test]
fn assistant_defaults_and_overrides() {
    let root = std::env::temp_dir().join(format!("hayase-muse-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    assert_eq!(assistant_path(&root, None), None);
    let path = root.join("assistant");
    std::fs::create_dir(&path).unwrap();
    assert_eq!(assistant_path(&root, None), Some(path.clone()));
    assert_eq!(assistant_path(&root, Some("off".into())), None);
    assert_eq!(
        assistant_path(&root, Some("other".into())),
        Some("other".into())
    );
    std::fs::remove_dir(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

pub fn serve(dir: &OsStr, edit_path: Option<&OsStr>) -> Result<()> {
    let dir = Path::new(dir);
    let key = std::env::var("HAYASE_API_KEY")?;
    if key.trim().is_empty() {
        return Err("empty HAYASE_API_KEY".into());
    }
    // Keep the existing 1,024-token chat and 32-token completion defaults.
    let max_output = match std::env::var("HAYASE_MUSE_MAX_OUTPUT") {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => LIMIT,
        Err(e) => return Err(e.into()),
    };
    if !(1..=LIMIT).contains(&max_output) {
        return Err(format!("HAYASE_MUSE_MAX_OUTPUT must be in 1..={LIMIT}").into());
    }
    let edits = super::edit::load(edit_path.map(Path::new))?;
    let t = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let env = dir
        .join("chat_template.jinja")
        .is_file()
        .then(|| chat::template(dir))
        .transpose()?;
    // Reserve the encoder before deciding whether wide prefill fits.
    let mut vision_weights = super::Loader::open(dir)?;
    let vision = super::vision::Vision::load(&mut vision_weights)?;
    let mut model = Session::load(dir, LIMIT)?;
    model.apply_edit(edits.as_deref())?;
    drop(edits);
    let assistant = assistant_path(dir, std::env::var_os("HAYASE_MUSE_ASSISTANT"));
    model.configure_draft(assistant.as_deref(), None)?;
    let (tx, mut rx) = mpsc::channel(1);
    let api = Api {
        model_id: model_id(&model),
        max_output,
        edited: edit_path.is_some(),
        bearer: format!("Bearer {key}").into(),
        queue: RequestQueue::new(),
        tx,
    };
    let app = server_http::routes(get(models), post(conversation))
        .route("/health", get(health))
        .route("/v1/completions", post(complete))
        .layer(axum::extract::DefaultBodyLimit::max(16 << 20))
        .with_state(api);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:8092"))?;
    let server = runtime.spawn(async move { axum::serve(listener, app).await });
    let mut prefix = Prefix::default();
    while let Some(Job(req, reply, guard)) = rx.blocking_recv() {
        if !reply.is_closed() {
            if let Err(status) = infer(
                &mut model,
                &mut prefix,
                &t,
                env.as_ref(),
                vision.as_ref(),
                req,
                max_output,
                &guard.progress,
                &reply,
            ) {
                let _ = reply.blocking_send(Err(status));
            }
        }
    }
    runtime.block_on(server)??;
    Ok(())
}

#[test]
fn queue_serializes_requests_and_releases_cancelled_waiters() {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            let (tx, mut rx) = mpsc::channel(1);
            let api = Api {
                model_id: MODEL,
                max_output: 8,
                edited: false,
                bearer: "Bearer test".into(),
                queue: RequestQueue::new(),
                tx,
            };
            let submit = |id: u64| {
                let mut headers = HeaderMap::new();
                headers.insert("authorization", "Bearer test".parse().unwrap());
                let req = Request {
                    prompt: Some(id.to_string()),
                    ..Default::default()
                };
                tokio::spawn(dispatch(api.clone(), headers, req, false))
            };
            let running = api.queue.acquire().await.unwrap();
            let cancelled = submit(1);
            let queued = submit(2);
            while api.queue.queued() != 2 {
                tokio::task::yield_now().await;
            }
            let full = submit(3).await.unwrap().unwrap();
            assert_eq!(full.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(full.headers()["retry-after"], "2");
            cancelled.abort();
            assert!(cancelled.await.unwrap_err().is_cancelled());
            assert_eq!(api.queue.queued(), 1);
            assert!(rx.try_recv().is_err());
            drop(running);
            let Job(req, reply, guard) = rx.recv().await.unwrap();
            assert_eq!(req.prompt.as_deref(), Some("2"));
            reply.send(Ok(json!({}))).await.unwrap();
            assert_eq!(queued.await.unwrap().unwrap().status(), StatusCode::OK);
            drop(guard);
            assert_eq!(api.queue.queued(), 0);
        });
}

#[test]
fn chat_store_dispatch() {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            let (tx, mut rx) = mpsc::channel(1);
            let api = Api {
                model_id: MODEL,
                max_output: 16384,
                edited: false,
                bearer: "Bearer test".into(),
                queue: RequestQueue::new(),
                tx,
            };
            let mut headers = HeaderMap::new();
            headers.insert("authorization", "Bearer test".parse().unwrap());
            tokio::spawn(async move {
                let Job(req, reply, permit) = rx.recv().await.unwrap();
                permit.progress.prefill();
                assert_eq!(req.store, Some(false));
                reply.send(Ok(json!({"choices":[]}))).await.unwrap();
            });
            for (store, freq, presence, n) in [
                (true, 0., 0., 1),
                (false, -0.1, 0., 1),
                (false, 0., 0.1, 1),
                (false, 0., 0., 2),
                (false, 0., 0., 1),
            ] {
                let req = serde_json::from_value(json!({
                    "messages":[{"role":"user","content":"test"}],
                    "store":store, "stream":true, "stream_options":{"include_usage":true},
                    "frequency_penalty":freq, "presence_penalty":presence, "n":n
                }))
                .unwrap();
                let result = conversation(State(api.clone()), headers.clone(), Json(req)).await;
                if store || freq != 0. || presence != 0. || n != 1 {
                    assert_eq!(result.unwrap_err(), StatusCode::BAD_REQUEST);
                } else {
                    let response = result.unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    let bytes = axum::body::to_bytes(response.into_body(), 4096)
                        .await
                        .unwrap();
                    let s = std::str::from_utf8(&bytes).unwrap();
                    assert!(s.contains(": prefill") && s.contains("data: [DONE]"));
                }
            }
        });
}

#[test]
fn chat_store_option() {
    let mut body = json!({"messages":[{"role":"user","content":"test"}],"stream":true});
    for value in [Value::Null, json!(false), json!(true)] {
        body["store"] = value.clone();
        let request: Request = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(request.store, value.as_bool());
    }
    body["store"] = json!("false");
    assert!(serde_json::from_value::<Request>(body).is_err());
}

#[test]
fn sampling_respects_filters() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut req = Request {
        temperature: Some(1.),
        top_p: Some(0.1),
        ..Default::default()
    };
    let logits = [1., 3., 2.];
    for _ in 0..16 {
        assert_eq!(sample(&logits, &req, &mut rng).unwrap(), 1);
    }
    req.top_p = None;
    req.top_k = Some(2);
    for _ in 0..32 {
        assert_ne!(sample(&logits, &req, &mut rng).unwrap(), 0);
    }
}
