//! One resident GPU session, accessed only by its owning thread.
use super::{LIMIT, Prefix, Result, Session, Tokenizer, encode};
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{ffi::OsStr, path::Path, sync::Arc};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

const MODEL: &str = "Muse-Glimmer-1.5-30B-NVFP4";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    prompt: String,
    model: Option<String>,
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    stream: Option<bool>,
}
type Response = std::result::Result<Json<Value>, StatusCode>;
struct Job(Request, oneshot::Sender<Response>, OwnedSemaphorePermit);
#[derive(Clone)]
struct Api {
    bearer: Arc<str>,
    slot: Arc<Semaphore>,
    tx: mpsc::Sender<Job>,
}
impl Api {
    fn auth(&self, h: &HeaderMap) -> std::result::Result<(), StatusCode> {
        if h.get("authorization")
            .is_some_and(|v| v.as_bytes() == self.bearer.as_bytes())
        {
            Ok(())
        } else {
            Err(StatusCode::UNAUTHORIZED)
        }
    }
}
async fn health(State(api): State<Api>) -> Json<Value> {
    Json(json!({"status":"ok","busy":api.slot.available_permits()==0}))
}
async fn models(State(api): State<Api>, headers: HeaderMap) -> Response {
    api.auth(&headers)?;
    Ok(Json(
        json!({"object":"list","data":[{"object":"model","id":MODEL}]}),
    ))
}
async fn complete(
    State(api): State<Api>,
    headers: HeaderMap,
    Json(req): Json<Request>,
) -> Response {
    api.auth(&headers)?;
    if req.stream == Some(true)
        || req.temperature.unwrap_or(0.) != 0.
        || req.model.as_deref().is_some_and(|m| m != MODEL)
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let guard = api
        .slot
        .try_acquire_owned()
        .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
    let (tx, rx) = oneshot::channel();
    api.tx
        .send(Job(req, tx, guard))
        .await
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    rx.await.map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?
}
fn infer(model: &mut Session, prefix: &mut Prefix, t: &Tokenizer, req: Request) -> Response {
    let ids = encode(t, &req.prompt).map_err(|_| StatusCode::BAD_REQUEST)?;
    let n = req.max_tokens.unwrap_or(32);
    if n == 0 || n > LIMIT.saturating_sub(ids.len()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let result = super::complete(model, &ids, n, false, prefix)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let text = t
        .decode(&result, true)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(Json(json!({"object":"text_completion","model":MODEL,
      "choices":[{"index":0,"text":text,"finish_reason":if result.len()==n {"length"}else{"stop"}}],
      "usage":{"prompt_tokens":ids.len(),"completion_tokens":result.len(),"total_tokens":ids.len()+result.len()}})))
}
pub fn serve(dir: &OsStr) -> Result<()> {
    let dir = Path::new(dir);
    let key = std::env::var("HAYASE_API_KEY")?;
    if key.trim().is_empty() {
        return Err("empty HAYASE_API_KEY".into());
    }
    let t = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let mut model = Session::load(dir, LIMIT)?;
    if let Some(path) = std::env::var_os("HAYASE_MUSE_ASSISTANT") {
        model.configure_draft(Some(Path::new(&path)), None)?;
    }
    let (tx, mut rx) = mpsc::channel(1);
    let api = Api {
        bearer: format!("Bearer {key}").into(),
        slot: Arc::new(Semaphore::new(1)),
        tx,
    };
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/completions", post(complete))
        .with_state(api);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:8092"))?;
    let server = runtime.spawn(async move { axum::serve(listener, app).await });
    let mut prefix = Prefix::default();
    while let Some(Job(req, reply, _guard)) = rx.blocking_recv() {
        if !reply.is_closed() {
            let _ = reply.send(infer(&mut model, &mut prefix, &t, req));
        }
    }
    runtime.block_on(server)??;
    Ok(())
}
