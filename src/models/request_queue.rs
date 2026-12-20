//! Admission for servers with a single resident inference worker.
use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::json;
use std::{sync::Arc, time::Duration};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const WAITING: usize = 2;

#[derive(Clone)]
pub(super) struct RequestQueue {
    slot: Arc<Semaphore>,
    waiting: Arc<Semaphore>,
}

impl RequestQueue {
    pub(super) fn new() -> Self {
        Self {
            slot: Arc::new(Semaphore::new(1)),
            waiting: Arc::new(Semaphore::new(WAITING)),
        }
    }

    pub(super) fn queued(&self) -> usize {
        WAITING - self.waiting.available_permits()
    }

    pub(super) fn busy(&self) -> bool {
        self.slot.available_permits() == 0 || self.queued() != 0
    }

    pub(super) async fn acquire(&self) -> Result<OwnedSemaphorePermit, Response> {
        self.wait(Duration::from_secs(60)).await
    }

    async fn wait(&self, timeout: Duration) -> Result<OwnedSemaphorePermit, Response> {
        // Dropping a disconnected request releases its place in the FIFO.
        // Only the inference permit moves into the job and outlives the HTTP handler.
        let _waiting = self
            .waiting
            .try_acquire()
            .map_err(|_| limited("Inference queue full"))?;
        tokio::time::timeout(timeout, self.slot.clone().acquire_owned())
            .await
            .map_err(|_| limited("Inference queue timeout"))?
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE.into_response())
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
async fn timeout_releases_waiting_place_only() {
    let queue = RequestQueue::new();
    let running = queue.acquire().await.unwrap();
    let response = queue.wait(Duration::ZERO).await.unwrap_err();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()["retry-after"], "2");
    let body = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["error"]["message"], "Inference queue timeout");
    assert_eq!(queue.queued(), 0);
    assert!(queue.busy());
    drop(running);
    assert!(!queue.busy());
}
