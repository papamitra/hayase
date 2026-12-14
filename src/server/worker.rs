use super::*;
use hayase::models::{
    chat::{Parser, Template},
    session::{Event, Request, Session},
};
use std::time::Duration;
use tokio::runtime::Handle;

pub(super) struct Job {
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
    Invalid(&'static str),
    Text(&'static str, String),
    Done {
        reason: &'static str,
        calls: Vec<Value>,
        counts: Value,
    },
}

struct Active {
    _permit: tokio::sync::OwnedSemaphorePermit,
    id: u64,
    parser: Parser,
    tx: mpsc::Sender<Part>,
    cancel: Arc<AtomicBool>,
    cached: usize,
    // Keep embeddings alive until the model has consumed them.
    files: Option<tempfile::TempDir>,
}
pub(super) struct Worker {
    jobs: mpsc::Receiver<Job>,
    ready: Option<oneshot::Sender<usize>>,
    template: Template,
    active: Option<Active>,
    runtime: Handle,
    vision: Option<hayase::models::chat::Vision>,
}
impl Worker {
    pub fn new(jobs: mpsc::Receiver<Job>, ready: oneshot::Sender<usize>) -> Result<Self, Error> {
        let template = Template::new(std::fs::read_to_string(
            env::var_os("HAYASE_CHAT_TEMPLATE").ok_or("set HAYASE_CHAT_TEMPLATE")?,
        )?)?;
        Ok(Self {
            jobs,
            ready: Some(ready),
            template,
            active: None,
            runtime: Handle::current(),
            vision: None,
        })
    }
}
fn deliver(runtime: &Handle, tx: &mpsc::Sender<Part>, cancel: &AtomicBool, part: Part) {
    if cancel.load(Ordering::Relaxed) {
        return;
    }
    let failed = match tx.try_send(part) {
        Ok(()) => false,
        Err(mpsc::error::TrySendError::Closed(_)) => true,
        Err(mpsc::error::TrySendError::Full(p)) => runtime.block_on(async {
            !matches!(
                tokio::time::timeout(Duration::from_secs(10), tx.send(p)).await,
                Ok(Ok(()))
            )
        }),
    };
    if failed {
        cancel.store(true, Ordering::Release);
    }
}
impl Session for Worker {
    fn receive(&mut self) -> Option<(Request, Arc<AtomicBool>)> {
        self.active = None;
        while let Some(Job {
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
            let mut prompt = match self.template.render(data) {
                Ok(p) => p,
                Err(msg) => {
                    let _ = tx.try_send(Part::Invalid(msg));
                    continue;
                }
            };
            let result = self.runtime.block_on(async {
                tokio::select! {
                _=tx.closed()=>None,
                result=prompt.encode_images(&mut self.vision)=>Some(result),
                }
            });
            let Some(Ok((files, image_files))) = result else {
                self.vision = None;
                let _ = tx.try_send(Part::Invalid("Invalid image or unavailable vision encoder"));
                continue;
            };
            if cancel.load(Ordering::Acquire) {
                continue;
            }
            self.active = Some(Active {
                _permit: permit,
                id,
                parser: prompt.parser,
                tx,
                cancel: cancel.clone(),
                cached: 0,
                files,
            });
            return Some((
                Request {
                    request_id: Some(id),
                    prompt: prompt.text,
                    max_tokens: limit,
                    image_files,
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
        let send = |part| deliver(&self.runtime, &a.tx, &a.cancel, part);
        let mut text = |key, s: &str| send(Part::Text(key, s.to_owned()));
        match event {
            Event::Ready { .. } => unreachable!(),
            Event::Error { error } | Event::Length { error, .. } => send(Part::Invalid(error)),
            Event::Prefill { reused, .. } => {
                a.files = None;
                a.cached = reused;
                send(Part::Started);
            }
            Event::Delta { delta } => a.parser.push(delta, &mut text),
            Event::Cancelled { .. } => {}
            Event::Finish {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            } => {
                let calls = a.parser.finish(a.id, &mut text);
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
