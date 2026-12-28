// Only aggregate numbers are exported. No request IDs, text or tool names.
use super::*;
use std::fmt::Write;
use std::sync::Mutex;

#[derive(Default)]
pub(super) struct Metrics {
    last: Mutex<Stats>,
    pub(super) failed: AtomicU64,
    pub(super) retries: AtomicU64,
}
#[derive(Default)]
pub(super) struct Stats {
    pub(super) input: usize,
    pub(super) cached: usize,
    pub(super) generated: usize,
    pub(super) reasoning: usize,
    pub(super) proposed: usize,
    pub(super) accepted: usize,
    pub(super) queue: f64,
    pub(super) prefill: f64,
    pub(super) ttft: f64,
    pub(super) decode: f64,
    pub(super) elapsed: f64,
    pub(super) completed: u64,
}
impl Metrics {
    pub(super) fn record(&self, next: Stats) {
        let mut last = self.last.lock().unwrap();
        *last = Stats {
            completed: last.completed + 1,
            ..next
        };
    }
    fn render(&self) -> String {
        let s = self.last.lock().unwrap();
        let mut out = String::new();
        macro_rules! emit {
            ($name:literal,$value:expr) => {
                writeln!(out, concat!("hayase_", $name, " {}"), $value).unwrap()
            };
        }
        let rate = |n: usize, seconds: f64| if seconds > 0. { n as f64 / seconds } else { 0. };
        emit!("completed_total", s.completed);
        emit!(
            "failed_or_cancelled_total",
            self.failed.load(Ordering::Relaxed)
        );
        emit!("tool_retries_total", self.retries.load(Ordering::Relaxed));
        emit!("last_prompt_tokens", s.input);
        emit!("last_cached_tokens", s.cached);
        emit!("last_generated_tokens", s.generated);
        emit!("last_reasoning_tokens", s.reasoning);
        emit!("last_draft_proposed", s.proposed);
        emit!("last_draft_accepted", s.accepted);
        emit!("last_queue_seconds", s.queue);
        emit!("last_ttft_seconds", s.ttft);
        emit!("last_elapsed_seconds", s.elapsed);
        emit!("last_prefill_seconds", s.prefill);
        emit!("last_decode_seconds", s.decode);
        emit!(
            "last_prefill_tokens_per_second",
            rate(s.input.saturating_sub(s.cached), s.prefill)
        );
        emit!(
            "last_decode_tokens_per_second",
            rate(s.generated.saturating_sub(1), s.decode)
        );
        out
    }
}
pub(super) async fn get_metrics(State(api): State<Arc<Api>>, headers: HeaderMap) -> Response {
    if !authorized(&api, &headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let mut out = api.metrics.render();
    writeln!(out, "hayase_busy {}", u8::from(api.queue.busy())).unwrap();
    writeln!(out, "hayase_queued {}", api.queue.queued()).unwrap();
    (
        [
            (
                axum::http::header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            ),
            (axum::http::header::CACHE_CONTROL, "no-store"),
        ],
        out,
    )
        .into_response()
}
#[test]
fn rates_exclude_cached_and_first_tokens() {
    let m = Metrics::default();
    assert!(!m.render().contains("NaN"));
    m.record(Stats {
        input: 1024,
        cached: 512,
        generated: 101,
        decode: 2.,
        prefill: 0.5,
        ..Default::default()
    });
    let out = m.render();
    assert!(out.contains("hayase_last_prefill_tokens_per_second 1024\n"));
    assert!(out.contains("hayase_last_decode_tokens_per_second 50\n"));
}
