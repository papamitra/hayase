use super::*;
use hayase::models::{
    chat::{ChatAdapter, OutputParser},
    session::{Event, Request, Session},
};
use std::time::Duration;
use tokio::runtime::Handle;

pub(super) struct Job {
    pub trace: metrics::Trace,
    pub count_only: bool,
    pub admit: oneshot::Sender<()>,
    pub permit: tokio::sync::OwnedSemaphorePermit,
    pub id: u64,
    pub data: Value,
    pub limit: usize,
    pub tx: mpsc::Sender<Part>,
    pub cancel: Arc<AtomicBool>,
}
pub(super) enum Part {
    Started,
    PrefillProgress,
    InputTokens(usize),
    Length(usize),
    Failed(&'static str),
    Invalid(&'static str),
    Text(&'static str, String),
    Done {
        reason: &'static str,
        calls: Vec<Value>,
        counts: Value,
    },
}

struct Active {
    trace: metrics::Trace,
    streaming: bool,
    stops: stop::Stops,
    parallel: bool,
    required: bool,
    format: Option<format::Structured>,
    _permit: tokio::sync::OwnedSemaphorePermit,
    id: u64,
    parser: Box<dyn OutputParser>,
    tx: mpsc::Sender<Part>,
    cancel: Arc<AtomicBool>,
    cached: usize,
    // Keep embeddings alive until the model has consumed them.
    files: Option<tempfile::TempDir>,
}
pub(super) struct Worker {
    jobs: mpsc::Receiver<Job>,
    ready: Option<oneshot::Sender<usize>>,
    chat: Box<dyn ChatAdapter>,
    active: Option<Active>,
    runtime: Handle,
}
impl Worker {
    pub fn new(
        jobs: mpsc::Receiver<Job>,
        ready: oneshot::Sender<usize>,
        chat: Box<dyn ChatAdapter>,
    ) -> Self {
        Self {
            jobs,
            ready: Some(ready),
            chat,
            active: None,
            runtime: Handle::current(),
        }
    }
}
fn deliver(
    runtime: &Handle,
    tx: &mpsc::Sender<Part>,
    cancel: &AtomicBool,
    trace: &metrics::Trace,
    part: Part,
) {
    if cancel.load(Ordering::Relaxed) {
        return;
    }
    let failed = match tx.try_send(part) {
        Ok(()) => false,
        Err(mpsc::error::TrySendError::Closed(_)) => true,
        Err(mpsc::error::TrySendError::Full(p)) => runtime.block_on(async {
            match tokio::time::timeout(Duration::from_secs(10), tx.send(p)).await {
                Ok(v) => v.is_err(),
                Err(_) => {
                    trace.outcome("send_timeout");
                    true
                }
            }
        }),
    };
    if failed {
        cancel.store(true, Ordering::Release);
    }
}
impl Session for Worker {
    fn stop_requested(&self) -> bool {
        self.active.as_ref().is_some_and(|a| a.stops.matched)
    }
    fn receive(&mut self) -> Option<(Request, Arc<AtomicBool>)> {
        self.active = None;
        while let Some(Job {
            trace,
            count_only,
            admit,
            permit,
            id,
            data,
            limit,
            tx,
            cancel,
        }) = self.jobs.blocking_recv()
        {
            if tx.is_closed() || cancel.load(Ordering::Acquire) || admit.send(()).is_err() {
                continue;
            }
            trace.update(|r, t| r.admitted = Some(t));
            let stops = match stop::Stops::parse(&data["stop"]) {
                Ok(s) => s,
                Err(msg) => {
                    let _ = tx.try_send(Part::Invalid(msg));
                    continue;
                }
            };
            let logit_bias = match bias(&data["logit_bias"]) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.try_send(Part::Invalid(e));
                    continue;
                }
            };
            let format = match format::Structured::parse(&data["response_format"]) {
                Ok(format) => format,
                Err(e) => {
                    let _ = tx.try_send(Part::Invalid(e));
                    continue;
                }
            };
            let required = data["tool_choice"] == "required" || data["tool_choice"].is_object();
            let streaming = data["stream"] == true;
            let parallel = data["parallel_tool_calls"] != false;
            let result = self.runtime.block_on(async {
                tokio::select! {
                    _ = tx.closed() => None,
                    result = self.chat.prepare(data) => Some(result),
                }
            });
            let prompt = match result {
                None => continue,
                Some(Ok(p)) => p,
                Some(Err(msg)) => {
                    let _ = tx.try_send(Part::Invalid(msg));
                    continue;
                }
            };
            if cancel.load(Ordering::Acquire) {
                continue;
            }
            self.active = Some(Active {
                trace,
                stops,
                streaming,
                parallel,
                required,
                format,
                _permit: permit,
                id,
                parser: prompt.parser,
                tx,
                cancel: cancel.clone(),
                cached: 0,
                files: prompt.files,
            });
            return Some((
                Request {
                    count_only,
                    logit_bias,
                    sampling: prompt.sampling,
                    request_id: Some(id),
                    prompt: prompt.text,
                    max_tokens: limit,
                    image_files: prompt.image_files,
                    special_ranges: prompt.special_ranges,
                },
                cancel,
            ));
        }
        None
    }
    fn send(&mut self, event: Event<'_>) {
        if let Event::Ready { context, .. } = event {
            if let Some(ready) = self.ready.take() {
                let _ = ready.send(context);
            }
            return;
        }
        let a = self.active.as_mut().expect("active inference");
        match &event {
            Event::Prefill { prefill, reused } => a.trace.update(|r, t| {
                r.prefill = Some(t);
                r.prompt = Some(*prefill);
                r.cached = Some(*reused);
            }),
            Event::Progress { tokens } => a.trace.progress(Some(*tokens)),
            Event::Delta { .. } => a.trace.progress(None),
            Event::Finish {
                completion_tokens, ..
            } => a.trace.update(|r, t| {
                r.end = Some(t);
                r.output = Some(*completion_tokens);
            }),
            Event::Length { prompt_tokens, .. } => {
                a.trace.update(|r, _| r.prompt = Some(*prompt_tokens))
            }
            _ => {}
        }
        let send = |part| deliver(&self.runtime, &a.tx, &a.cancel, &a.trace, part);
        let mut content = |piece: &str| {
            if let Some(f) = a.format.as_mut() {
                f.text.push_str(piece);
            } else if !a.required {
                send(Part::Text("content", piece.to_owned()));
            }
        };
        let mut text = |key, s: &str| {
            if key == "content" {
                a.stops.push(s, &mut content);
            } else if !a.stops.matched {
                send(Part::Text(key, s.to_owned()));
            }
        };
        match event {
            Event::Ready { .. } => unreachable!(),
            Event::InputTokens { input_tokens } => send(Part::InputTokens(input_tokens)),
            Event::Length { prompt_tokens, .. } => send(Part::Length(prompt_tokens)),
            Event::Error { error } => send(Part::Invalid(error)),
            Event::Prefill { reused, .. } => {
                a.files = None;
                a.cached = reused;
                send(Part::Started);
            }
            Event::Delta { delta } => a.parser.push(delta, &mut text),
            Event::PrefillProgress => {
                // Heartbeats are expendable. Never stall the GPU for a slow reader.
                if a.streaming {
                    let _ = a.tx.try_send(Part::PrefillProgress);
                }
            }
            Event::Progress { .. } | Event::Cancelled { .. } => {}
            Event::Finish {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            } => {
                let mut calls = a.parser.finish(a.id, &mut text);
                a.stops.finish(content);
                if calls.is_empty() && finish_reason != "length" && a.required {
                    return send(Part::Failed("invalid_tool_call"));
                }
                if calls.is_empty()
                    && let Some(f) = a.format.take()
                {
                    if f.valid() {
                        send(Part::Text("content", f.text));
                    } else if finish_reason != "length" || a.stops.matched {
                        return send(Part::Failed("invalid_structured_output"));
                    }
                }
                if !a.parallel {
                    calls.truncate(1);
                }
                let finish_reason = if a.stops.matched {
                    calls.clear();
                    "stop"
                } else {
                    finish_reason
                };
                let reason = if calls.is_empty() {
                    finish_reason
                } else {
                    "tool_calls"
                };
                let counts = json!({"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,"total_tokens":prompt_tokens+completion_tokens,"prompt_tokens_details":{"cached_tokens":a.cached}});
                send(Part::Done {
                    reason,
                    calls,
                    counts,
                });
            }
        }
    }
}

fn bias(value: &Value) -> Result<Vec<(u32, f32)>, &'static str> {
    if value.is_null() {
        return Ok(vec![]);
    }
    let obj = value.as_object().ok_or("Expected logit_bias object")?;
    obj.iter()
        .map(|(id, v)| {
            let token = id.parse::<u32>().map_err(|_| "Invalid logit_bias token")?;
            let amount = v
                .as_f64()
                .filter(|x| (-100.0..=100.0).contains(x))
                .ok_or("Invalid logit_bias value")?;
            Ok((token, amount as f32))
        })
        .collect()
}
