//! One resident GPU session, owned by the launch thread. No request logging.
mod sampling;
use super::*;
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use sampling::Sampler;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

const MODEL: &str = "hayase-nemochonk-nano-95b-a7b";

struct Api {
    key: String,
    tokenizer: Tekken,
    worker: mpsc::Sender<Job>,
    slot: Arc<Semaphore>,
    serial: AtomicU64,
    edited: bool,
}
struct Job {
    ids: Vec<u32>,
    boundary: usize,
    limit: usize,
    settings: crate::sampling::Sampling,
    tools: bool,
    number: u64,
    tx: mpsc::Sender<Value>,
    _permit: OwnedSemaphorePermit,
}
fn content(v: &Value) -> Result<String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for p in parts {
                if p["type"] != "text" {
                    return Err("NC accepts text only".into());
                }
                text.push_str(p["text"].as_str().ok_or("missing text")?);
            }
            Ok(text)
        }
        _ => Err("invalid message content".into()),
    }
}
fn prompt(t: &Tekken, req: &Value) -> Result<(Vec<u32>, bool, usize)> {
    let mut ids = vec![1];
    let effort = match req["reasoning_effort"].as_str() {
        Some("low" | "minimal" | "none") => "low",
        Some("max" | "xhigh") => "max",
        _ => "high",
    };
    let tools =
        req["tool_choice"] != "none" && req["tools"].as_array().is_some_and(|v| !v.is_empty());
    let mut boundary = 0;
    let mut first = true;
    for m in req["messages"].as_array().ok_or("missing messages")? {
        let text = content(&m["content"])?;
        let body = t.encode(&text)?;
        match m["role"].as_str() {
            Some("system" | "developer") => {
                ids.push(17);
                ids.extend(body);
                ids.push(18);
            }
            Some("user") => {
                if first {
                    if tools {
                        ids.push(5);
                        ids.extend(t.encode(&serde_json::to_string(&req["tools"])?)?);
                        ids.push(6);
                    }
                    ids.push(36);
                    ids.extend(t.encode(&format!(r#"{{"reasoning_effort": "{effort}"}}"#))?);
                    ids.push(37);
                    boundary = ids.len();
                    first = false;
                }
                ids.push(3);
                ids.extend(body);
                ids.push(4);
            }
            Some("assistant") => {
                ids.extend(body);
                if let Some(calls) = m["tool_calls"].as_array() {
                    for call in calls {
                        let f = &call["function"];
                        ids.push(9);
                        ids.extend(t.encode(f["name"].as_str().ok_or("missing tool name")?)?);
                        ids.push(32);
                        ids.extend(t.encode(f["arguments"].as_str().ok_or("missing arguments")?)?);
                    }
                }
                ids.push(2);
            }
            Some("tool") => {
                ids.push(7);
                ids.extend(body);
                ids.push(8);
            }
            _ => return Err("unsupported role".into()),
        }
        if ids.len() >= SERVER_CONTEXT {
            return Err("context overflow".into());
        }
    }
    if first {
        return Err("missing user message".into());
    }
    Ok((ids, tools, boundary))
}

fn authorized(api: &Api, headers: &HeaderMap) -> bool {
    headers
        .get("authorization")
        .is_some_and(|h| h.as_bytes() == api.key.as_bytes())
}
fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":message,"type":"invalid_request_error"}})),
    )
        .into_response()
}
async fn health(State(api): State<Arc<Api>>) -> Json<Value> {
    Json(
        json!({"status":"ok","model":MODEL,"busy":api.slot.available_permits()==0,"uncensor":api.edited,"context":SERVER_CONTEXT}),
    )
}
async fn models(State(api): State<Arc<Api>>, headers: HeaderMap) -> Response {
    if !authorized(&api, &headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    Json(json!({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"hayase"}]}))
        .into_response()
}
async fn chat(State(api): State<Arc<Api>>, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    if !authorized(&api, &headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if req["model"] != MODEL {
        return error(StatusCode::NOT_FOUND, "Unknown NC model");
    }
    let Ok(permit) = api.slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "NC busy");
    };
    let settings = match sampling::parse(&req) {
        Ok(value) => value,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let (ids, tools, boundary) = match prompt(&api.tokenizer, &req) {
        Ok(p) => p,
        Err(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "Expected text messages with a user turn below 262144 tokens",
            );
        }
    };
    let limit = req["max_completion_tokens"]
        .as_u64()
        .or_else(|| req["max_tokens"].as_u64())
        .unwrap_or(4096) as usize;
    let limit = limit.min(SERVER_CONTEXT - ids.len());
    if limit == 0 {
        return error(StatusCode::BAD_REQUEST, "No output space");
    }
    let (tx, mut rx) = mpsc::channel(128);
    let number = api.serial.fetch_add(1, Ordering::Relaxed);
    let id = format!("chatcmpl-nc-{number}");
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let job = Job {
        settings,
        ids,
        boundary,
        limit,
        tools,
        number,
        tx,
        _permit: permit,
    };
    if api.worker.send(job).await.is_err() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    if req["stream"] == true {
        let stream = async_stream::stream! {
            let chunk=|delta:Value,finish:Value|json!({"id":id,"created":created,"model":MODEL,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
            yield Ok::<_,Infallible>(Event::default().data(chunk(json!({"role":"assistant"}),Value::Null).to_string()));
            while let Some(v)=rx.recv().await{
                if v.get("usage").is_some(){
                    yield Ok(Event::default().data(chunk(json!({}),v["finish"].clone()).to_string()));
                    yield Ok(Event::default().data(json!({"id":id,"created":created,"model":MODEL,"object":"chat.completion.chunk","choices":[],"usage":v["usage"]}).to_string()));
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
                yield Ok(Event::default().data(chunk(v,Value::Null).to_string()));
            }
            yield Ok(Event::default().data(r#"{"error":{"message":"NC inference failed"}}"#));
        };
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    let mut message = json!({"role":"assistant","content":""});
    let mut text = String::new();
    let mut thought = String::new();
    while let Some(v) = rx.recv().await {
        if v.get("usage").is_some() {
            message["content"] = text.into();
            if !thought.is_empty() {
                message["reasoning_content"] = thought.into()
            }
            return Json(json!({"id":id,"model":MODEL,"created":created,"object":"chat.completion","choices":[{"index":0,"message":message,"finish_reason":v["finish"]}],"usage":v["usage"]})).into_response();
        }
        if let Some(calls) = v["tool_calls"].as_array() {
            let mut calls = calls.clone();
            for c in &mut calls {
                c.as_object_mut().unwrap().remove("index");
            }
            message["tool_calls"] = calls.into();
        }
        if let Some(s) = v["content"].as_str() {
            text.push_str(s)
        }
        if let Some(s) = v["reasoning_content"].as_str() {
            thought.push_str(s)
        }
    }
    error(StatusCode::INTERNAL_SERVER_ERROR, "NC inference failed")
}

#[derive(Default)]
struct Output {
    thinking: bool,
    pending: Vec<u8>,
    calls: Vec<(String, String)>,
    arguments: bool,
}
impl Output {
    fn push(&mut self, id: u32, bytes: &[u8]) -> Result<Option<Value>> {
        match id {
            34 => self.thinking = true,
            35 => self.thinking = false,
            9 => {
                self.calls.push(Default::default());
                self.arguments = false;
            }
            32 if !self.calls.is_empty() => self.arguments = true,
            32 => return Err("unexpected tool arguments".into()),
            _ => {
                self.pending.extend_from_slice(bytes);
                let text = match std::str::from_utf8(&self.pending) {
                    Ok(t) => t,
                    Err(e) if e.error_len().is_none() => return Ok(None),
                    Err(_) => return Err("invalid NC output encoding".into()),
                };
                let delta = if let Some((name, args)) = self.calls.last_mut() {
                    if self.arguments {
                        args.push_str(text)
                    } else {
                        name.push_str(text)
                    }
                    None
                } else if self.thinking {
                    Some(json!({"reasoning_content":text}))
                } else {
                    Some(json!({"content":text}))
                };
                self.pending.clear();
                return Ok(delta);
            }
        }
        Ok(None)
    }
    fn tool_delta(&self, number: u64) -> Result<Value> {
        let mut calls = vec![];
        for (i, (name, args)) in self.calls.iter().enumerate() {
            if name.trim().is_empty() || !serde_json::from_str::<Value>(args)?.is_object() {
                return Err("invalid NC tool call".into());
            }
            calls.push(
                json!({"index":i,"id":format!("nc{number:05}{i:02}"),"type":"function",
              "function":{"name":name.trim(),"arguments":args}}),
            );
        }
        Ok(json!({"tool_calls":calls}))
    }
}
// DSH may omit reasoning from the next turn. Preserve the state just
// before the answer as well as the live continuation. KV is append-only.
// A restore after an unrelated request must also restore the attention rows.
// The recurrent state alone is valid only while those rows are still live.
struct Prefix {
    ids: Vec<u32>,
    capacity: usize,
    states: Vec<(Ptr, Buffer)>,
    rows: Vec<(Ptr, Buffer, usize)>,
}
impl Prefix {
    fn new(session: &Session, capacity: usize) -> Result<Self> {
        let mut states = Vec::new();
        let mut rows = Vec::new();
        let mut attention = |kv, keys| -> Result<()> {
            for (ptr, stride) in [(kv, 512 * 4), (keys, 128 * 4)] {
                rows.push((ptr, Buffer::new(capacity * stride)?, stride));
            }
            Ok(())
        };
        for stage in &session.model.stages {
            if let Some(m) = &stage.mixer {
                if m.cq.is_null() {
                    attention(stage.state, m.keys)?;
                } else {
                    states.push((stage.state, Buffer::new(unsafe { nc_history_bytes() })?));
                }
            }
        }
        if let Some(m) = &session.model.mtp {
            attention(m.cache, m.mixer.keys)?;
            states.push((m.last, Buffer::new(3072 * 4)?));
            states.push((m.list, Buffer::new(2048 * 4)?));
        }
        Ok(Self {
            ids: Vec::new(),
            capacity,
            states,
            rows,
        })
    }
    fn copy(&self, restore: bool, start: usize, len: usize) -> Result<()> {
        let transfer = |live: Ptr, backup: &Buffer, offset: usize, bytes| {
            let (dst, src) = if restore {
                (live, backup.0)
            } else {
                (backup.0, live)
            };
            ok(unsafe {
                super::super::cudaMemcpy(dst.byte_add(offset), src.byte_add(offset), bytes, 3)
            })
        };
        for (live, backup) in &self.states {
            transfer(*live, backup, 0, backup.1)?;
        }
        for (live, backup, stride) in &self.rows {
            transfer(*live, backup, start * stride, (len - start) * stride)?;
        }
        Ok(())
    }
    fn save(&mut self, ids: &[u32]) -> Result<()> {
        // A continuing prompt only adds rows to its immutable prefix.
        let offset = if ids.starts_with(&self.ids) {
            self.ids.len()
        } else {
            0
        };
        self.ids.clear();
        self.copy(false, offset, ids.len())?;
        self.ids.extend_from_slice(ids);
        Ok(())
    }
}

struct Checkpoints {
    system: Option<Prefix>,
    recent: Vec<Prefix>,
}
impl Checkpoints {
    fn new(session: &Session) -> Self {
        // Bound optional storage on shared-memory GPUs. Keep room for the OS
        // and graph creation. Retry smaller slots before disabling reuse.
        let allocate = |mut n: usize| {
            while n >= 2048 {
                if crate::memory::host_available() > (5usize << 30) + n * 9 * 640 * 4
                    && let Ok(slot) = Prefix::new(session, n)
                {
                    return Some(slot);
                }
                n /= 2;
            }
            None
        };
        let system = allocate(session.model.context.min(65536));
        let recent = (0..2)
            .map_while(|_| allocate(session.model.context))
            .collect();
        Self { system, recent }
    }
    fn prepare(
        &mut self,
        session: &mut Session,
        ids: &[u32],
        boundary: usize,
        history: &[u32],
        cancelled: impl Fn() -> bool,
    ) -> Result<usize> {
        // Leave at least one token for computing the next distribution.
        let matches = |prefix: &[u32]| {
            !prefix.is_empty() && prefix.len() < ids.len() && ids.starts_with(prefix)
        };
        let live = if history.len() == session.pos as usize && matches(history) {
            history.len()
        } else {
            0
        };
        let best = self
            .system
            .iter()
            .chain(&self.recent)
            .filter(|p| p.ids.len() > live && matches(&p.ids))
            .max_by_key(|p| p.ids.len());
        let cache = if let Some(p) = best {
            p.copy(true, 0, p.ids.len())?;
            session.pos = p.ids.len() as u32;
            p.ids.len()
        } else {
            if live == 0 {
                session.reset_chat()?;
            }
            live
        };
        let mut start = cache;
        if let Some(slot) = &mut self.system {
            let end = boundary.min(slot.capacity);
            if start < end {
                session.prompt_until(&ids[start..end], false, &cancelled)?;
                slot.save(&ids[..end])?;
                start = end;
            }
        }
        // Refresh a continuing conversation in place. Otherwise evict LRU.
        let index = self
            .recent
            .iter()
            .rposition(|p| matches(&p.ids))
            .unwrap_or(0);
        if let Some(slot) = self.recent.get_mut(index) {
            let end = (ids.len() - 1).min(slot.capacity);
            if start < end {
                session.prompt_until(&ids[start..end], false, &cancelled)?;
                slot.save(&ids[..end])?;
                start = end;
            }
            self.recent[index..].rotate_left(1);
        }
        session.prompt_until(&ids[start..], true, cancelled)?;
        Ok(cache)
    }
}
impl Session {
    fn reset_chat(&mut self) -> Result<()> {
        self.pos = 0;
        // Only GDP is recurrent. Attention reads just the newly populated prefix.
        for stage in &self.model.stages {
            if stage.mixer.as_ref().is_some_and(|m| !m.cq.is_null()) {
                ok(unsafe { cudaMemset(stage.state, 0, nc_history_bytes()) })?;
            }
        }
        Ok(())
    }
    fn respond(
        &mut self,
        t: &Tekken,
        job: &Job,
        history: &mut Vec<u32>,
        prefix: &mut Checkpoints,
        sampler: &mut Sampler,
    ) -> Result<()> {
        let input = job.ids.len();
        let cache = prefix.prepare(self, &job.ids, job.boundary, history, || job.tx.is_closed())?;
        history.clear();
        history.extend_from_slice(&job.ids);
        let mut output = Output::default();
        let greedy = job.settings.is_greedy();
        if !greedy {
            sampler.start(job.settings, &job.ids)?;
        }
        let mut draw = |s: &Session, row, pos| sampler.draw(s, row, pos);
        let n = self.generate_chat(
            job.limit,
            job.tools,
            if greedy { None } else { Some(&mut draw) },
            |id| {
                if job.tx.is_closed() {
                    return Err("cancelled".into());
                }
                history.push(id);
                let bytes = if id >= 1000 { t.token_bytes(id)? } else { &[] };
                if let Some(delta) = output.push(id, bytes)? {
                    job.tx.blocking_send(delta)?
                }
                Ok(())
            },
        )?;
        // Only the positions consumed by the target have valid state.
        history.truncate(self.pos as usize);
        let finish = if n == job.limit {
            "length"
        } else if !output.calls.is_empty() {
            job.tx.blocking_send(output.tool_delta(job.number)?)?;
            "tool_calls"
        } else {
            "stop"
        };
        job.tx.blocking_send(json!({"finish":finish,"usage":{
            "prompt_tokens":input,"completion_tokens":n,"total_tokens":input+n,
            "prompt_tokens_details":{"cached_tokens":cache}
        }}))?;
        Ok(())
    }
}
pub(super) fn serve(
    loader: Loader,
    tokenizer: Tekken,
    edits: Option<Vec<Edit>>,
    graph: bool,
) -> Result<()> {
    let key = std::env::var("HAYASE_API_KEY")?;
    if key.trim().is_empty() {
        return Err("empty API key".into());
    }
    let bind: std::net::SocketAddr = std::env::var("HAYASE_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8091".into())
        .parse()?;
    if !bind.ip().is_loopback() {
        return Err("NC server requires loopback".into());
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let listener = runtime.block_on(tokio::net::TcpListener::bind(bind))?;
    let mut sampler = Sampler::new()?;
    let mut session = Session::new(loader, edits.as_deref())?;
    if graph {
        session.graphs = Some([None, None]);
    }
    let (worker, mut jobs) = mpsc::channel(1);
    let api = Arc::new(Api {
        key: format!("Bearer {key}"),
        tokenizer,
        worker,
        slot: Arc::new(Semaphore::new(1)),
        serial: AtomicU64::new(1),
        edited: edits.is_some(),
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .with_state(api.clone());
    runtime.spawn(async move {
        if axum::serve(listener, app).await.is_err() {
            std::process::exit(1)
        }
    });
    let mut history = Vec::new();
    let mut prefix = Checkpoints::new(&session);
    while let Some(job) = jobs.blocking_recv() {
        if session
            .respond(
                &api.tokenizer,
                &job,
                &mut history,
                &mut prefix,
                &mut sampler,
            )
            .is_err()
        {
            history.clear();
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires GB10 and NC_MODEL"]
    fn nc_chat_resume() -> Result<()> {
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let root = Path::new(&path);
        let tokenizer = Tekken::load(&root.join("tekken.json"))?;
        let request = |user: &str| {
            json!({
                "messages":[{"role":"system","content":" test".repeat(2300)},{"role":"user","content":user}],
                "tools":[{"type":"function","function":{"name":"example","parameters":{"type":"object"}}}]
            })
        };
        let (a, _, boundary) = prompt(&tokenizer, &request("List three colors."))?;
        let (b, _, other) = prompt(&tokenizer, &request("What is two plus two?"))?;
        assert_eq!(boundary, other);
        assert!(boundary > 2048 && a[..boundary] == b[..boundary]);
        let mut loader = Loader::open(root)?;
        loader.context = SERVER_CONTEXT;
        loader.depth = 2;
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        engine.graphs = Some([None, None]);
        let mut checkpoints = Checkpoints::new(&engine);
        assert_eq!(checkpoints.recent.len(), 2);
        let mut run = |ids: &[u32], expected: Option<usize>| -> Result<_> {
            let start = std::time::Instant::now();
            if let Some(hit) = expected {
                let n = checkpoints.prepare(&mut engine, ids, boundary, &[], || false)?;
                assert_eq!(n, hit);
            } else {
                engine.reset_chat()?;
                engine.prompt(ids)?;
            }
            let mut logits = vec![0f32; 262144];
            ok(unsafe { nc_copy_logits(engine.scratch.0, logits.as_mut_ptr()) })?;
            assert!(logits.iter().all(|x| x.is_finite()));
            eprintln!(
                "tokens={} cached={expected:?} ttft={:.4}",
                ids.len(),
                start.elapsed().as_secs_f64()
            );
            let mut output = Vec::new();
            engine.generate_chat(16, true, None, |id| {
                output.push(id);
                Ok(())
            })?;
            Ok((
                logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                output,
            ))
        };
        let cold = run(&a, None)?;
        let cold_b = run(&b, None)?;
        assert!(cold == run(&a, Some(0))?);
        assert!(cold_b == run(&b, Some(boundary))?);
        assert!(cold == run(&a, Some(a.len() - 1))?);
        let mut continued = a.clone();
        continued.extend_from_slice(&[2, 3, 1234, 4]);
        let reference = run(&continued, None)?;
        assert!(reference == run(&continued, Some(a.len() - 1))?);
        assert!(cold_b == run(&b, Some(b.len() - 1))?);
        assert!(reference == run(&continued, Some(continued.len() - 1))?);
        // Exercise final positions with zero-filled history. This checks
        // addressing and capacity, not long-range model quality.
        engine.reset_chat()?;
        for stage in &engine.model.stages {
            if let Some(m) = &stage.mixer
                && !m.keys.is_null()
            {
                ok(unsafe { cudaMemset(stage.state, 0, SERVER_CONTEXT * 512 * 4) })?;
                ok(unsafe { cudaMemset(m.keys, 0, SERVER_CONTEXT * 128 * 4) })?;
            }
        }
        if let Some(m) = &engine.model.mtp {
            ok(unsafe { cudaMemset(m.cache, 0, SERVER_CONTEXT * 512 * 4) })?;
            ok(unsafe { cudaMemset(m.mixer.keys, 0, SERVER_CONTEXT * 128 * 4) })?;
        }
        engine.pos = (SERVER_CONTEXT - 35) as u32;
        engine.prompt(&[1234; 35])?;
        engine.token.words()?;
        assert_eq!(engine.pos as usize, SERVER_CONTEXT);
        assert!(engine.step(Some(1234), true).is_err());
        Ok(())
    }
    use super::*;
    #[test]
    fn split_unicode_thought_and_tool() {
        let mut out = Output::default();
        out.push(34, &[]).unwrap();
        assert!(out.push(1000, &[0xe3]).unwrap().is_none());
        assert_eq!(
            out.push(1001, &[0x81, 0x82]).unwrap().unwrap()["reasoning_content"],
            "あ"
        );
        out.push(35, &[]).unwrap();
        out.push(9, &[]).unwrap();
        out.push(1000, b"sum").unwrap();
        out.push(32, &[]).unwrap();
        out.push(1000, br#"{"x":2}"#).unwrap();
        assert_eq!(
            out.tool_delta(1).unwrap()["tool_calls"][0]["function"]["name"],
            "sum"
        );
    }
}
