//! Shared HTTP transport and admission for servers with one inference worker.
pub const MAX_REQUEST_BYTES: usize = 256 << 20;

use axum::{
    Json, Router,
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::MethodRouter,
};
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};
use std::{convert::Infallible, sync::Arc, time::Duration};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc};

/// The worker owns this until inference stops, even if the client disconnects.
pub struct Permit {
    _slot: OwnedSemaphorePermit,
    pub progress: Progress,
}

#[derive(Clone, Default)]
pub struct Progress(Arc<Notify>);
impl Progress {
    // Coalesce updates instead of blocking a GPU thread behind a slow reader.
    pub fn prefill(&self) {
        self.0.notify_one();
    }
}

pub fn authorized(headers: &HeaderMap, expected: &str) -> bool {
    let Some(token) = headers.get("authorization").map(|v| v.as_bytes()) else {
        return false;
    };
    token.len() == expected.len()
        && token
            .iter()
            .zip(expected.bytes())
            .fold(0u8, |d, (a, b)| d | (a ^ b))
            == 0
}

pub fn routes<S: Clone + Send + Sync + 'static>(
    models: MethodRouter<S>,
    chat: MethodRouter<S>,
) -> Router<S> {
    Router::new()
        .route("/v1/models", models)
        .route("/v1/chat/completions", chat.clone())
        .route(
            "/v1/responses",
            chat.route_layer(axum::middleware::from_fn(crate::responses::serve)),
        )
}

/// Model adapters yield OpenAI payloads. Only transport code emits SSE frames.
/// An error payload terminates the stream without a success marker.
pub fn sse(events: impl Stream<Item = Value> + Send + 'static, progress: Progress) -> Response {
    let stream = async_stream::stream! {
        tokio::pin!(events);
        loop {
            tokio::select! {
                biased;
                _ = progress.0.notified() => {
                    yield Ok::<_, Infallible>(Event::default().comment("prefill"));
                }
                item = events.next() => {
                    let Some(payload) = item else { break };
                    let failed = payload.get("error").is_some();
                    yield Ok(Event::default().data(payload.to_string()));
                    if failed { return; }
                }
            }
        }
        yield Ok(Event::default().data("[DONE]"));
    };
    keep_alive(stream)
}

pub(crate) fn keep_alive(
    events: impl Stream<Item = Result<Event, Infallible>> + Send + 'static,
) -> Response {
    Sse::new(events)
        .keep_alive(
            KeepAlive::default()
                .interval(Duration::from_secs(10))
                .text("keep-alive"),
        )
        .into_response()
}

const WAITING: usize = 2;

#[derive(Clone)]
pub struct RequestQueue {
    slot: Arc<Semaphore>,
    waiting: Arc<Semaphore>,
}

impl Default for RequestQueue {
    fn default() -> Self {
        Self::new()
    }
}
impl RequestQueue {
    pub fn new() -> Self {
        Self {
            slot: Arc::new(Semaphore::new(1)),
            waiting: Arc::new(Semaphore::new(WAITING)),
        }
    }

    pub fn health(&self, mut fields: serde_json::Value) -> Json<serde_json::Value> {
        fields["status"] = json!("ok");
        fields["busy"] = json!(self.busy());
        fields["queued"] = json!(self.queued());
        Json(fields)
    }
    pub fn queued(&self) -> usize {
        WAITING - self.waiting.available_permits()
    }

    pub fn busy(&self) -> bool {
        self.slot.available_permits() == 0 || self.queued() != 0
    }

    pub async fn acquire(&self) -> Result<Permit, Response> {
        // Dropping a disconnected request releases its place in the FIFO.
        // Only the inference permit moves into the job and outlives the HTTP handler.
        let _waiting = self
            .waiting
            .try_acquire()
            .map_err(|_| limited("Inference queue full"))?;
        let slot = self
            .slot
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE.into_response())?;
        Ok(Permit {
            _slot: slot,
            progress: Progress::default(),
        })
    }

    pub async fn submit<J>(
        &self,
        worker: &mpsc::Sender<J>,
        job: impl FnOnce(Permit) -> J,
    ) -> Result<Progress, Response> {
        let permit = self.acquire().await?;
        let progress = permit.progress.clone();
        worker
            .send(job(permit))
            .await
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE.into_response())?;
        Ok(progress)
    }
}

fn limited(message: &str) -> Response {
    (
        StatusCode::TOO_MANY_REQUESTS,
        [("retry-after", "2")],
        Json(json!({"error":{"type":"rate_limit_error","message":message}})),
    )
        .into_response()
}

#[tokio::test]
async fn fifo_releases_disconnected_waiters() {
    let q = RequestQueue::new();
    let running = q.acquire().await.unwrap();
    let mut a = Box::pin(q.acquire());
    let mut b = Box::pin(q.acquire());
    for request in [&mut a, &mut b] {
        tokio::select! {
            biased;
            _ = request => panic!("request bypassed running job"),
            _ = std::future::ready(()) => {}
        }
    }
    assert_eq!(q.queued(), 2);
    let full = q.acquire().await.err().unwrap();
    assert_eq!(full.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(full.headers()["retry-after"], "2");
    drop(a);
    assert_eq!(q.queued(), 1);
    drop(running);
    drop(b.await.unwrap());
    assert!(!q.busy());
}

#[tokio::test]
async fn progress_is_coalesced_and_errors_terminate_the_stream() {
    let p = Progress::default();
    p.prefill();
    p.prefill();
    let events = async_stream::stream! {
        yield json!({"error":{"message":"failure"}});
        yield json!({"unexpected":true});
    };
    let body = axum::body::to_bytes(sse(events, p).into_body(), 1024)
        .await
        .unwrap();
    let text = std::str::from_utf8(&body).unwrap();
    assert_eq!(text.matches(": prefill").count(), 1);
    assert!(text.contains("failure"));
    assert!(!text.contains("unexpected") && !text.contains("[DONE]"));
}
