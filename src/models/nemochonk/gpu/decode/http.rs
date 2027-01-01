//! One resident GPU session, owned by the launch thread. No request logging.
#[cfg(any(test, feature = "nc-hip-server"))]
mod host_prefix;
#[cfg(feature = "nc-hip-server")]
use host_prefix::Checkpoints;
mod metrics;
mod sampling;
use super::*;
use crate::server_http::{self, Permit, Progress, RequestQueue};
use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use sampling::Sampler;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Instant;
use tokio::sync::mpsc;

const MODEL: &str = "hayase-nemochonk-nano-95b-a7b";

struct Api {
    metrics: metrics::Metrics,
    key: String,
    tokenizer: Tekken,
    worker: mpsc::Sender<Job>,
    queue: RequestQueue,
    serial: AtomicU64,
    edited: bool,
}
struct Job {
    started: Instant,
    queue_seconds: f64,
    names: Vec<String>,
    ids: Vec<u32>,
    images: Vec<vision::Image>,
    boundary: usize,
    limit: usize,
    settings: crate::sampling::Sampling,
    tools: bool,
    number: u64,
    tx: mpsc::Sender<Value>,
    permit: Permit,
}
fn content(v: &Value) -> Result<String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for p in parts {
                if p["type"] != "text" {
                    return Err("images require user role".into());
                }
                text.push_str(p["text"].as_str().ok_or("missing text")?);
            }
            Ok(text)
        }
        _ => Err("invalid message content".into()),
    }
}
#[cfg(test)]
fn prompt(t: &Tekken, req: &Value) -> Result<(Vec<u32>, bool, usize)> {
    build_prompt(t, req, &mut Vec::new())
}
fn build_prompt(
    t: &Tekken,
    req: &Value,
    images: &mut Vec<vision::Image>,
) -> Result<(Vec<u32>, bool, usize)> {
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
        let mut body = Vec::new();
        if m["role"] == "user"
            && let Some(parts) = m["content"].as_array()
        {
            let mut text = String::new();
            for part in parts {
                match part["type"].as_str() {
                    Some("text") => text.push_str(part["text"].as_str().ok_or("missing text")?),
                    Some("image_url") => {
                        if images.len() >= MAX_IMAGES {
                            return Err("too many images".into());
                        }
                        body.extend(t.encode(&text)?);
                        text.clear();
                        let url = part["image_url"]["url"].as_str().ok_or("missing image")?;
                        let budget =
                            IMAGE_ROWS - images.iter().map(vision::Image::len).sum::<usize>();
                        let image = vision::Image::decode(url, budget)?;
                        image.tokens(&mut body);
                        images.push(image);
                    }
                    _ => return Err("unsupported user content".into()),
                }
            }
            body.extend(t.encode(&text)?);
        } else {
            body = t.encode(&content(&m["content"])?)?;
        }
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

// A short question after a long user document is likely to change on
// the next request. Cache only complete tokens and require an exact match.
fn document_boundary(t: &Tekken, ids: &[u32], boundary: usize, history: &[u32]) -> usize {
    if ids.last() != Some(&4) || ids.len() < boundary + 516 {
        return 0;
    }
    let end = ids.len() - 1;
    for i in (end - 129..end).rev() {
        if ids[i] < 1000 {
            return 0;
        }
        if t.token_bytes(ids[i]).is_ok_and(|b| b.ends_with(b"\n")) {
            let split = i + 1;
            if split >= boundary + 513
                && end - split >= 3
                && ids[boundary + 1..split].iter().all(|&id| id >= 1000)
            {
                return split;
            }
            break;
        }
    }
    // On the second pass learn the actual split even without a newline.
    let common = history.iter().zip(ids).take_while(|(x, y)| x == y).count();
    if common >= boundary + 513
        && (1..=128).contains(&end.saturating_sub(common))
        && ids[boundary + 1..common].iter().all(|&id| id >= 1000)
    {
        common
    } else {
        0
    }
}
fn authorized(api: &Api, headers: &HeaderMap) -> bool {
    server_http::authorized(headers, &api.key)
}
fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":message,"type":"invalid_request_error"}})),
    )
        .into_response()
}
async fn health(State(api): State<Arc<Api>>) -> Json<Value> {
    api.queue
        .health(json!({"model":MODEL,"uncensor":api.edited,"context":SERVER_CONTEXT}))
}
async fn models(State(api): State<Arc<Api>>, headers: HeaderMap) -> Response {
    if !authorized(&api, &headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    Json(json!({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"hayase"}]}))
        .into_response()
}
// Never echo input, URLs, or decoder diagnostics in client errors.
fn prompt_error(reason: &str) -> &'static str {
    match reason {
        "missing image" | "missing image data" | "unsupported image format" => {
            "Expected an inline base64 PNG, JPEG, WebP or GIF in image_url.url"
        }
        "invalid image data" | "invalid image base64" => "Invalid image data or encoding",
        "invalid image size" => "Image exceeds 8192 pixels per side or 33554432 pixels total",
        "too many images" => "At most 16 images per request",
        #[cfg(feature = "nc-hip-server")]
        "image token budget exceeded" => "Images exceed the 8192 image token limit",
        #[cfg(not(feature = "nc-hip-server"))]
        "image token budget exceeded" => "Images exceed the 48400 image token limit",
        "context overflow" => "NC input must be shorter than 262144 tokens",
        "images require user role" => "Images are only supported in user messages",
        "unsupported user content" => "Expected text or image_url user content",
        "missing user message" => "NC requires a user message",
        "invalid role" => "Unsupported NC message role",
        "missing arguments" | "missing tool name" => "Invalid NC tool call name or arguments",
        _ => "Invalid NC messages",
    }
}
async fn chat(State(api): State<Arc<Api>>, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    if !authorized(&api, &headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if req["model"] != MODEL {
        return error(StatusCode::NOT_FOUND, "Unknown NC model");
    }
    let started = Instant::now();
    let settings = match sampling::parse(&req) {
        Ok(value) => value,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let queued = Instant::now();
    let permit = match api.queue.acquire().await {
        Ok(permit) => permit,
        Err(response) => return response,
    };
    let queue_seconds = queued.elapsed().as_secs_f64();
    let worker = api.clone();
    let Ok((req, parsed, images)) = tokio::task::spawn_blocking(move || {
        let mut images = Vec::new();
        let parsed = build_prompt(&worker.tokenizer, &req, &mut images);
        (req, parsed, images)
    })
    .await
    else {
        return error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "NC input processing failed",
        );
    };
    let (ids, tools, boundary) = match parsed {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, prompt_error(&e.to_string())),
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
    let progress = permit.progress.clone();
    let job = Job {
        started,
        queue_seconds,
        names: req["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v["function"]["name"].as_str().map(str::to_owned))
            .collect(),
        settings,
        ids,
        images,
        boundary,
        limit,
        tools,
        number,
        tx,
        permit,
    };
    if api.worker.send(job).await.is_err() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    if req["stream"] == true {
        let stream = async_stream::stream! {
            let chunk=|delta:Value,finish:Value|json!({"id":id,"created":created,"model":MODEL,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
            yield chunk(json!({"role":"assistant"}),Value::Null);
            while let Some(v)=rx.recv().await {
                if v.get("error").is_some() {
                    yield v;
                    return;
                }
                if v.get("usage").is_some() {
                    yield chunk(json!({}),v["finish"].clone());
                    yield json!({"id":id,"created":created,"model":MODEL,"object":"chat.completion.chunk","choices":[],"usage":v["usage"]});
                    return;
                }
                yield chunk(v,Value::Null);
            }
            yield json!({"error":{"message":"NC inference failed"}});
        };
        return server_http::sse(stream, progress);
    }
    let mut message = json!({"role":"assistant","content":""});
    let mut text = String::new();
    let mut thought = String::new();
    while let Some(v) = rx.recv().await {
        if v.get("error").is_some() {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(v)).into_response();
        }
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
    fn push(&mut self, id: u32, bytes: &[u8]) -> std::result::Result<Option<Value>, &'static str> {
        match id {
            34 => self.thinking = true,
            35 => self.thinking = false,
            9 => {
                self.calls.push(Default::default());
                self.arguments = false;
            }
            32 if !self.calls.is_empty() => self.arguments = true,
            32 => return Err("unexpected_tool_arguments"),
            _ => {
                self.pending.extend_from_slice(bytes);
                let text = match std::str::from_utf8(&self.pending) {
                    Ok(t) => t,
                    Err(e) if e.error_len().is_none() => return Ok(None),
                    Err(_) => return Err("invalid_output_encoding"),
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
    fn can_retry(&self, code: &str, names: &[String], remaining: usize) -> bool {
        matches!(code, "invalid_tool_json" | "invalid_tool_object")
            && self.arguments
            && remaining >= 64
            && self.calls.len() == 1
            && names
                .iter()
                .filter(|n| n.as_str() == self.calls[0].0.trim())
                .count()
                == 1
    }
    fn tool_delta(&self, number: u64) -> std::result::Result<Value, &'static str> {
        let mut calls = vec![];
        for (i, (name, args)) in self.calls.iter().enumerate() {
            if name.trim().is_empty() {
                return Err("missing_tool_name");
            }
            let value = serde_json::from_str::<Value>(args).map_err(|_| "invalid_tool_json")?;
            if !value.is_object() {
                return Err("invalid_tool_object");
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
// Keep immutable KV/index rows once per slot. Only recurrent and draft
// state need a separate image at each interior restart point.
#[cfg(not(feature = "nc-hip-server"))]
const INTERVAL: usize = 8192;
#[cfg(not(feature = "nc-hip-server"))]
struct Prefix {
    valid: Vec<bool>,
    document: usize,
    ids: Vec<u32>,
    capacity: usize,
    states: Vec<(Ptr, Buffer)>,
    rows: Vec<(Ptr, Buffer, usize)>,
}
#[cfg(not(feature = "nc-hip-server"))]
impl Prefix {
    fn new(session: &Session, capacity: usize) -> Result<Self> {
        let copies = 2 + capacity / INTERVAL;
        let mut states = Vec::new();
        let mut rows = Vec::new();
        let mut attention = |kv, keys| -> Result<()> {
            for (ptr, stride) in [(kv, 512 * 4), (keys, KEY_ROW_BYTES)] {
                rows.push((ptr, Buffer::new(capacity * stride)?, stride));
            }
            Ok(())
        };
        for stage in &session.model.stages {
            if let Some(m) = &stage.mixer {
                if m.cq.is_null() {
                    attention(stage.state, m.keys)?;
                } else {
                    states.push((
                        stage.state,
                        Buffer::new(copies * unsafe { nc_history_bytes() })?,
                    ));
                }
            }
        }
        if let Some(m) = &session.model.mtp {
            attention(m.cache, m.mixer.keys)?;
            states.push((m.last, Buffer::new(copies * 3072 * 4)?));
            states.push((m.list, Buffer::new(copies * 2048 * 4)?));
        }
        Ok(Self {
            ids: Vec::new(),
            capacity,
            valid: vec![false; copies],
            document: 0,
            states,
            rows,
        })
    }
    fn matched(&self, ids: &[u32]) -> usize {
        let common = self
            .ids
            .iter()
            .zip(&ids[..ids.len() - 1])
            .take_while(|(a, b)| a == b)
            .count();
        if common == self.ids.len() {
            return common;
        }
        (1..=common / INTERVAL)
            .rev()
            .find(|&i| self.valid[i])
            .map_or(0, |i| i * INTERVAL)
            .max(if self.document <= common {
                self.document
            } else {
                0
            })
    }
    fn copy(&self, restore: bool, start: usize, len: usize) -> Result<()> {
        let slot = if len == self.document && len != 0 {
            self.valid.len() - 1
        } else if len % INTERVAL == 0 {
            len / INTERVAL
        } else {
            0
        };
        let transfer = |live: Ptr, backup: Ptr, bytes: usize| {
            let (dst, src) = if restore {
                (live, backup)
            } else {
                (backup, live)
            };
            ok(unsafe { super::super::cudaMemcpy(dst, src, bytes, 3) })
        };
        for (live, backup) in &self.states {
            let size = backup.1 / self.valid.len();
            transfer(*live, unsafe { backup.0.byte_add(size * slot) }, size)?;
        }
        for (live, backup, stride) in &self.rows {
            // Page tails contain the exception flags. Copy the entire
            // partial page so that a resumed prefix retains those flags.
            let (start, len) = if *stride == KEY_ROW_BYTES {
                (start / 32 * 32, len.next_multiple_of(32))
            } else {
                (start, len)
            };
            let offset = start * stride;
            unsafe {
                transfer(
                    live.byte_add(offset),
                    backup.0.byte_add(offset),
                    (len - start) * stride,
                )?;
            }
        }
        Ok(())
    }
    fn save(&mut self, ids: &[u32]) -> Result<()> {
        let offset = self.ids.iter().zip(ids).take_while(|(a, b)| a == b).count();
        self.valid[1 + offset / INTERVAL..].fill(false);
        if self.document > offset {
            self.document = 0;
        }
        self.ids.clear();
        self.copy(false, offset, ids.len())?;
        if ids.len() % INTERVAL == 0 {
            self.valid[ids.len() / INTERVAL] = true;
        }
        self.ids.extend_from_slice(ids);
        Ok(())
    }
    fn extend(
        &mut self,
        session: &mut Session,
        ids: &[u32],
        mut start: usize,
        document: usize,
        progress: &Progress,
        cancelled: &impl Fn() -> bool,
    ) -> Result<()> {
        while start < ids.len() {
            let mut end = ids.len().min((1 + start / INTERVAL) * INTERVAL);
            if start < document {
                end = end.min(document);
            }
            session.prompt_until(&ids[start..end], false, cancelled)?;
            self.save(&ids[..end])?;
            progress.prefill();
            if end == document && end % INTERVAL != 0 {
                self.document = end;
                self.copy(false, end, end)?;
            }
            start = end;
        }
        Ok(())
    }
}

#[cfg(not(feature = "nc-hip-server"))]
struct Checkpoints {
    system: Option<Prefix>,
    document: usize,
    recent: Vec<Prefix>,
}
#[cfg(not(feature = "nc-hip-server"))]
impl Checkpoints {
    fn new(session: &Session) -> Self {
        // Bound optional storage on shared-memory GPUs. Keep room for the OS
        // and graph creation. Retry smaller slots before disabling reuse.
        let allocate = |mut n: usize| {
            while n >= 2048 {
                let available = crate::memory::host_available();
                if available
                    > (5usize << 30)
                        + n * 9 * (512 * 4 + KEY_ROW_BYTES)
                        + (2 + n / INTERVAL) * (32 << 20)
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
        Self {
            system,
            recent,
            document: 0,
        }
    }
    fn prepare(
        &mut self,
        session: &mut Session,
        ids: &[u32],
        boundary: usize,
        history: &[u32],
        progress: &Progress,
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
        let recent = self
            .recent
            .iter()
            .enumerate()
            .map(|(i, p)| (p.matched(ids), i))
            .max();
        let system = self.system.as_ref().map_or(0, |p| p.matched(ids));
        let (saved, index) = recent.unwrap_or_default();
        let cache = live.max(system).max(saved);
        if cache == 0 {
            session.reset_chat()?;
        } else if cache > live {
            let p = if saved == cache {
                &self.recent[index]
            } else {
                self.system.as_ref().unwrap()
            };
            p.copy(true, 0, cache)?;
            session.pos = cache as u32;
        }
        let mut start = cache;
        if let Some(slot) = &mut self.system {
            let end = boundary.min(slot.capacity);
            if start < end {
                slot.extend(session, &ids[..end], start, 0, progress, &cancelled)?;
                start = end;
            }
        }
        // Refresh a continuing conversation in place. Otherwise evict LRU.
        let index = if saved > system { index } else { 0 };
        if let Some(slot) = self.recent.get_mut(index) {
            let end = (ids.len() - 1).min(slot.capacity);
            if start < end {
                slot.extend(
                    session,
                    &ids[..end],
                    start,
                    self.document,
                    progress,
                    &cancelled,
                )?;
                start = end;
            }
            self.recent[index..].rotate_left(1);
        }
        session.prompt_until(&ids[start..], true, cancelled)?;
        Ok(cache)
    }
}
impl Session {
    pub(super) fn reset_chat(&mut self) -> Result<()> {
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
        api: &Api,
        job: &Job,
        history: &mut Vec<u32>,
        prefix: &mut Checkpoints,
        sampler: &mut Sampler,
    ) -> Result<()> {
        let t = &api.tokenizer;
        let input = job.ids.len();
        let (accepted, proposed) = (self.accepted, self.proposed);
        let prepare = Instant::now();
        let cache = if job.images.is_empty() {
            prefix.document = document_boundary(t, &job.ids, job.boundary, history);
            prefix.prepare(
                self,
                &job.ids,
                job.boundary,
                history,
                &job.permit.progress,
                || job.tx.is_closed(),
            )?
        } else {
            // Equal-sized images have identical token IDs. Never reuse their KV
            // by ID. HIP snapshots also depend on the live KV lineage.
            #[cfg(feature = "nc-hip-server")]
            {
                *prefix = Checkpoints::new(self);
            }
            self.reset_chat()?;
            self.encode_images(&job.images, &job.ids, || job.tx.is_closed())?;
            job.permit.progress.prefill();
            self.prompt_until(&job.ids, true, || job.tx.is_closed())?;
            0
        };
        let prefill = prepare.elapsed().as_secs_f64();
        history.clear();
        history.extend_from_slice(&job.ids);
        let report = |code: &'static str| {
            let _ = job
                .tx
                .blocking_send(json!({"error":{"code":code,"message":code}}));
            code
        };
        let mut output = Output::default();
        let mut first = None;
        let mut reasoning = 0;
        let greedy = job.settings.is_greedy();
        if !greedy {
            sampler.start(job.settings, &job.ids)?;
        }
        let mut draw = |s: &Session, row, pos| sampler.draw(s, row, pos);
        let mut n = self.generate_chat(
            job.limit,
            job.tools,
            if greedy { None } else { Some(&mut draw) },
            |id| {
                if job.tx.is_closed() {
                    return Err("cancelled".into());
                }
                first.get_or_insert_with(Instant::now);
                reasoning += usize::from(output.thinking && id >= 1000);
                history.push(id);
                let bytes = if id >= 1000 { t.token_bytes(id)? } else { &[] };
                if let Some(delta) = output.push(id, bytes).map_err(report)? {
                    job.tx.blocking_send(delta)?
                }
                Ok(())
            },
        )?;
        // Calls are buffered. Retry only one unambiguous, uncommitted
        // call, never replay streamed prose, and share the original budget.
        let mut delta = output.tool_delta(job.number);
        if let Err(code) = delta.as_ref()
            && output.can_retry(code, &job.names, job.limit - n)
            && let Some(mark) = history[input..].iter().rposition(|&id| id == 32)
            && !job.tx.is_closed()
        {
            // A bare call lacks Nano's assistant reasoning boundary. Restore
            // the empty block only in the private retry, without resending it.
            let bare = history[input] == 9;
            let opening = t.encode(if output.calls[0].1.starts_with("{\n") {
                "{"
            } else {
                "{\n"
            })?;
            let split = input + mark + 1;
            let forced = opening.len() + 2 * usize::from(bare);
            if forced < job.limit - n && split + forced < self.model.context {
                history.truncate(split);
                if bare {
                    history.splice(input..input, [34, 35]);
                }
                history.extend_from_slice(&opening);
                api.metrics.retries.fetch_add(1, Ordering::Relaxed);
                if job.images.is_empty() {
                    prefix.prepare(
                        self,
                        history,
                        job.boundary,
                        &[],
                        &job.permit.progress,
                        || job.tx.is_closed(),
                    )?;
                } else {
                    self.reset_chat()?;
                    self.prompt_until(history, true, || job.tx.is_closed())?;
                }
                if !greedy {
                    sampler.start(job.settings, history)?;
                }
                let mut args = Vec::new();
                for id in &opening {
                    args.extend_from_slice(t.token_bytes(*id)?);
                }
                let mut draw = |s: &Session, row, pos| sampler.draw(s, row, pos);
                n += forced;
                n += self.generate_chat(
                    job.limit - n,
                    true,
                    if greedy { None } else { Some(&mut draw) },
                    |id| {
                        if job.tx.is_closed() {
                            return Err("cancelled".into());
                        }
                        if id < 1000 {
                            return Err(report("invalid_tool_json").into());
                        }
                        history.push(id);
                        args.extend_from_slice(t.token_bytes(id)?);
                        Ok(())
                    },
                )?;
                output.calls[0].1 =
                    String::from_utf8(args).map_err(|_| report("invalid_output_encoding"))?;
                delta = output.tool_delta(job.number);
            }
        }
        history.truncate(self.pos as usize);
        let finished = Instant::now();
        let first = first.unwrap_or(finished);
        let finish = if n == job.limit {
            "length"
        } else if !output.calls.is_empty() {
            job.tx.blocking_send(delta.map_err(report)?)?;
            "tool_calls"
        } else {
            "stop"
        };
        job.tx.blocking_send(json!({"finish":finish,"usage":{
            "prompt_tokens":input,"completion_tokens":n,"total_tokens":input+n,
            "completion_tokens_details":{"reasoning_tokens":reasoning},
            "prompt_tokens_details":{"cached_tokens":cache}
        }}))?;
        api.metrics.record(metrics::Stats {
            input,
            cached: cache,
            generated: n,
            reasoning,
            accepted: self.accepted - accepted,
            proposed: self.proposed - proposed,
            queue: job.queue_seconds,
            prefill,
            ttft: (first - job.started).as_secs_f64(),
            decode: (finished - first).as_secs_f64(),
            elapsed: (finished - job.started).as_secs_f64(),
            ..Default::default()
        });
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
    #[cfg(feature = "nc-hip-server")]
    let allow = std::env::var_os("HAYASE_ALLOWED_IPS");
    #[cfg(feature = "nc-hip-server")]
    let allow = allow
        .as_ref()
        .map(|s| s.to_str().ok_or("invalid HAYASE_ALLOWED_IPS"))
        .transpose()?;
    #[cfg(not(feature = "nc-hip-server"))]
    let allow: Option<&str> = None;
    if !bind.ip().is_loopback() && allow.is_none() {
        return Err("NC server requires loopback".into());
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    #[cfg(feature = "nc-hip-server")]
    let listener = runtime.block_on(crate::service::Ingress::bind(&bind.to_string(), allow))?;
    #[cfg(not(feature = "nc-hip-server"))]
    let listener = runtime.block_on(tokio::net::TcpListener::bind(bind))?;
    let mut sampler = Sampler::new()?;
    let mut session = Session::new(loader, edits.as_deref())?;
    if graph {
        session.graphs = Some([None, None]);
    }
    let (worker, mut jobs) = mpsc::channel(1);
    let api = Arc::new(Api {
        metrics: Default::default(),
        key: format!("Bearer {key}"),
        tokenizer,
        worker,
        queue: RequestQueue::new(),
        serial: AtomicU64::new(1),
        edited: edits.is_some(),
    });
    let app = server_http::routes(get(models), post(chat))
        .route("/health", get(health))
        .route("/metrics", get(metrics::get_metrics))
        .layer(axum::extract::DefaultBodyLimit::max(16 << 20))
        .with_state(api.clone());
    runtime.spawn(async move {
        if axum::serve(listener, app).await.is_err() {
            std::process::exit(1)
        }
    });
    #[cfg(feature = "nc-hip-server")]
    if let Some(path) = std::env::var_os("NOTIFY_SOCKET") {
        crate::service::ready(&path)?;
    }
    let mut history = Vec::new();
    let mut prefix = Checkpoints::new(&session);
    while let Some(job) = jobs.blocking_recv() {
        if session
            .respond(&api, &job, &mut history, &mut prefix, &mut sampler)
            .is_err()
        {
            api.metrics.failed.fetch_add(1, Ordering::Relaxed);
            history.clear();
        }
        if !job.images.is_empty() {
            history.clear();
            session.image_rows.clear();
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn retry_only_a_single_unambiguous_call() {
        let mut output = Output::default();
        let names = ["example".to_string()];
        for (id, b) in [(9, ""), (1001, "example"), (32, ""), (1002, "{bad")] {
            assert!(output.push(id, b.as_bytes()).unwrap().is_none());
        }
        let code = output.tool_delta(1).unwrap_err();
        assert!(output.can_retry(code, &names, 64));
        assert!(!output.can_retry(code, &names, 63));
        assert!(!output.can_retry(code, &[], 64));
        assert!(!output.can_retry(code, &[names[0].clone(), names[0].clone()], 64));
        output.calls[0].1 = "{}".into();
        assert!(output.tool_delta(1).is_ok());
        output.calls.push(Default::default());
        assert!(!output.can_retry(code, &names, 64));
    }
    #[test]
    #[ignore = "requires NC_MODEL"]
    fn nc_document_reuse() -> Result<()> {
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let path = std::env::var_os("NC_MODEL").unwrap();
        let root = Path::new(&path);
        let t = Tekken::load(&root.join("tekken.json"))?;
        let make = |question: &str| {
            prompt(
                &t,
                &json!({"messages":[{"role":"user","content":format!("{}\n{question}", " test".repeat(1024))}]}),
            )
        };
        let (a, _, boundary) = make("What is the total count?")?;
        let (b, _, _) = make("Which item is most frequent?")?;
        let doc = document_boundary(&t, &a, boundary, &[]);
        assert!(doc > 1024 && doc == document_boundary(&t, &b, boundary, &[]));
        let mut loader = Loader::open(root)?;
        loader.context = SERVER_CONTEXT;
        loader.depth = 2;
        loader.bind(None)?;
        let mut session = Session::new(loader, None)?;
        session.graphs = Some([None, None]);
        let mut cache = Checkpoints::new(&session);
        let mut run = |c: &mut Checkpoints, ids: &[u32], expected| -> Result<_> {
            c.document = document_boundary(&t, ids, boundary, &[]);
            let now = Instant::now();
            let hit = c.prepare(
                &mut session,
                ids,
                boundary,
                &[],
                &Progress::default(),
                || false,
            )?;
            let mut logits = vec![0f32; 262144];
            ok(unsafe { nc_copy_logits(session.scratch.0, logits.as_mut_ptr()) })?;
            eprintln!(
                "document tokens={} hit={hit} ms={:.2}",
                ids.len(),
                now.elapsed().as_secs_f64() * 1000.
            );
            assert_eq!(hit, expected);
            assert!(logits.iter().all(|x| x.is_finite()));
            Ok(logits)
        };
        run(&mut cache, &a, 0)?;
        let warm = run(&mut cache, &b, doc)?;
        drop(cache);
        let mut cache = Checkpoints::new(&session);
        cache.document = doc;
        assert_eq!(
            cache.prepare(
                &mut session,
                &b,
                boundary,
                &[],
                &Progress::default(),
                || false
            )?,
            0
        );
        let mut cold = vec![0f32; 262144];
        ok(unsafe { nc_copy_logits(session.scratch.0, cold.as_mut_ptr()) })?;
        assert!(warm == cold);
        let (worker, _) = mpsc::channel(1);
        let api = Api {
            metrics: Default::default(),
            key: String::new(),
            tokenizer: t,
            worker,
            queue: RequestQueue::new(),
            serial: AtomicU64::new(1),
            edited: false,
        };
        let (tx, mut rx) = mpsc::channel(256);
        let permit = tokio::runtime::Builder::new_current_thread()
            .build()?
            .block_on(api.queue.acquire())
            .unwrap();
        let job = Job {
            started: Instant::now(),
            queue_seconds: 0.,
            names: vec!["example".into()],
            ids: b,
            images: Vec::new(),
            boundary,
            limit: 128,
            settings: sampling::parse(&json!({}))?,
            tools: true,
            number: 1,
            tx,
            permit,
        };
        let mut sampler = Sampler::new()?;
        session.respond(&api, &job, &mut Vec::new(), &mut cache, &mut sampler)?;
        let mut finished = false;
        while let Ok(event) = rx.try_recv() {
            assert!(event.get("error").is_none());
            if let Some(usage) = event.get("usage") {
                assert_eq!(
                    usage["prompt_tokens_details"]["cached_tokens"],
                    job.ids.len() - 1
                );
                finished = true;
            }
        }
        assert!(finished);
        Ok(())
    }
    #[tokio::test]
    #[ignore = "requires NC_MODEL/tekken.json only"]
    async fn nc_chat_queue() {
        let root = std::env::var_os("NC_MODEL").unwrap();
        let (worker, mut jobs) = mpsc::channel(1);
        let api = Arc::new(Api {
            metrics: Default::default(),
            key: "Bearer test".into(),
            tokenizer: Tekken::load(&Path::new(&root).join("tekken.json")).unwrap(),
            worker,
            queue: RequestQueue::new(),
            serial: AtomicU64::new(1),
            edited: false,
        });
        assert_eq!(
            metrics::get_metrics(State(api.clone()), HeaderMap::new())
                .await
                .status(),
            StatusCode::UNAUTHORIZED
        );
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer test".parse().unwrap());
        assert_eq!(
            metrics::get_metrics(State(api.clone()), headers)
                .await
                .status(),
            StatusCode::OK
        );
        let mut ids = vec![1001; 640];
        ids.push(4);
        let mut old = ids.clone();
        old[600] = 1002;
        assert_eq!(document_boundary(&api.tokenizer, &ids, 1, &old), 600);
        assert_eq!(document_boundary(&api.tokenizer, &ids, 1, &ids), 0);
        // Exercise dsh-style inline attachments through the shared FIFO.
        use base64::{Engine, engine::general_purpose::STANDARD};
        let mut webp = std::io::Cursor::new(Vec::new());
        image::RgbaImage::new(56, 28)
            .write_to(&mut webp, image::ImageFormat::WebP)
            .unwrap();
        let url = format!(
            "data:image/webp;base64,{}",
            STANDARD.encode(webp.into_inner())
        );
        let submit = |limit| {
            let mut headers = HeaderMap::new();
            headers.insert("authorization", "Bearer test".parse().unwrap());
            let req = json!({"model":MODEL,"stream":true,"max_tokens":limit,
                "messages":[{"role":"user","content":[
                    {"type":"image_url","image_url":{"url":url}},
                    {"type":"text","text":"test"}]}]});
            chat(State(api.clone()), headers, Json(req))
        };
        let first = submit(1).await;
        assert_eq!(first.status(), StatusCode::OK);
        let running = jobs.recv().await.unwrap();
        assert_eq!(running.images.len(), 1);
        assert_eq!(running.images[0].len(), 2);
        assert!(running.ids.windows(3).any(|w| w == [10, 10, 13]));
        let mut second = Box::pin(submit(2));
        let mut third = Box::pin(submit(3));
        for pending in [&mut second, &mut third] {
            tokio::select! {
                biased;
                _ = pending => panic!("request should wait"),
                _ = std::future::ready(()) => {}
            }
        }
        assert_eq!(health(State(api.clone())).await.0["queued"], 2);
        let full = submit(4).await;
        assert_eq!(full.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(full.headers()["retry-after"], "2");
        drop(second);
        assert_eq!(api.queue.queued(), 1);
        assert!(jobs.try_recv().is_err());
        running.permit.progress.prefill();
        running
            .tx
            .send(json!({"finish":"stop","usage":{}}))
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(first.into_body(), 4096).await.unwrap();
        let body = std::str::from_utf8(&bytes).unwrap();
        assert!(body.contains(": prefill") && body.contains("data: [DONE]"));
        drop(running);
        assert_eq!(third.await.status(), StatusCode::OK);
        assert_eq!(jobs.recv().await.unwrap().limit, 3);
        assert!(!api.queue.busy());
    }

    #[test]
    #[cfg(not(feature = "nc-hip-server"))]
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
        const SPLIT_LAST: Option<usize> = Some(usize::MAX);
        let mut run = |ids: &[u32], expected: Option<usize>| -> Result<_> {
            let start = std::time::Instant::now();
            if expected == SPLIT_LAST {
                engine.reset_chat()?;
                engine.prompt_until(&ids[..ids.len() - 1], false, || false)?;
                engine.step(ids.last().copied(), true)?;
            } else if let Some(hit) = expected {
                let n = checkpoints.prepare(
                    &mut engine,
                    ids,
                    boundary,
                    &[],
                    &Progress::default(),
                    || false,
                )?;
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
        // A full tile must predict exactly as if the last token were
        // processed separately, including the next MTP verification steps.
        for n in [4, 16, 32, 256, 512, 768, 3840, 4096] {
            let ids: Vec<_> = a.iter().copied().cycle().take(n).collect();
            let full = run(&ids, None)?;
            let split = run(&ids, SPLIT_LAST)?;
            assert!(full == split, "prompt length {n}");
        }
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
        let mut long = a.clone();
        long.resize(INTERVAL + 64, 1234);
        long.push(4);
        run(&long, Some(boundary))?;
        let mut edited = long.clone();
        edited[INTERVAL + 3] = 4321;
        let expected = run(&edited, None)?;
        assert!(expected == run(&edited, Some(INTERVAL))?);
        assert!(expected == run(&edited, Some(edited.len() - 1))?);
        // Exercise final positions with zero-filled history. This checks
        // addressing and capacity, not long-range model quality.
        engine.reset_chat()?;
        for stage in &engine.model.stages {
            if let Some(m) = &stage.mixer
                && !m.keys.is_null()
            {
                ok(unsafe { cudaMemset(stage.state, 0, SERVER_CONTEXT * 512 * 4) })?;
                ok(unsafe { cudaMemset(m.keys, 0, SERVER_CONTEXT * KEY_ROW_BYTES) })?;
            }
        }
        if let Some(m) = &engine.model.mtp {
            ok(unsafe { cudaMemset(m.cache, 0, SERVER_CONTEXT * 512 * 4) })?;
            ok(unsafe { cudaMemset(m.mixer.keys, 0, SERVER_CONTEXT * KEY_ROW_BYTES) })?;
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
    fn tool_errors_do_not_include_arguments() {
        let mut out = Output::default();
        assert_eq!(out.push(32, &[]), Err("unexpected_tool_arguments"));
        out.calls.push(("test".into(), "{".into()));
        assert_eq!(out.tool_delta(1), Err("invalid_tool_json"));
        out.calls[0].1 = "[]".into();
        assert_eq!(out.tool_delta(1), Err("invalid_tool_object"));
    }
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
