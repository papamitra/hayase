//! Opt-in request diagnostics. Never accept request text, errors or model output.
use serde_json::json;
use std::{
    fs::OpenOptions,
    io::Write,
    os::unix::fs::OpenOptionsExt,
    sync::{Arc, Mutex, OnceLock},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Default)]
pub(super) struct Trace(Option<Arc<Mutex<Record>>>);
pub(super) struct Record {
    id: u64,
    stream: bool,
    start: Instant,
    epoch_ms: u128,
    pub status: Option<u16>,
    pub result: Option<&'static str>,
    pub prompt: Option<usize>,
    pub cached: Option<usize>,
    pub output: Option<usize>,
    pub admitted: Option<u128>,
    pub prefill: Option<u128>,
    first: Option<u128>,
    pub end: Option<u128>,
}
impl Trace {
    pub fn new(id: u64, stream: bool) -> Self {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !*ENABLED.get_or_init(|| {
            std::env::var_os("HAYASE_REQUEST_METRICS").is_some_and(|p| !p.is_empty())
        }) {
            return Self::default();
        }
        Self(Some(Arc::new(Mutex::new(Record {
            id,
            stream,
            start: Instant::now(),
            epoch_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis(),
            status: None,
            result: None,
            prompt: None,
            cached: None,
            output: None,
            admitted: None,
            prefill: None,
            first: None,
            end: None,
        }))))
    }
    pub fn update(&self, f: impl FnOnce(&mut Record, u128)) {
        if let Some(inner) = &self.0 {
            if let Ok(mut r) = inner.lock() {
                let ms = r.start.elapsed().as_millis();
                f(&mut r, ms)
            }
        }
    }
    pub fn progress(&self, n: Option<usize>) {
        self.update(|r, t| {
            r.first.get_or_insert(t);
            if n.is_some() {
                r.output = n;
            }
        });
    }
    pub fn outcome(&self, s: &'static str) {
        self.update(|r, _| {
            r.result.get_or_insert(s);
        });
    }
}
impl Record {
    fn report(&self, total: u128) -> serde_json::Value {
        let end = self.end.unwrap_or(total);
        let phase = if self.end.is_some() {
            "finished"
        } else if self.first.is_some() {
            "decode"
        } else if self.prefill.is_some() {
            "prefill"
        } else if self.admitted.is_some() {
            "prepare"
        } else {
            "queue"
        };
        json!({"started_unix_ms":self.epoch_ms,"id":self.id,"stream":self.stream,"http":self.status,
 "result":self.result.unwrap_or(match self.status {Some(400..=599)=>"error",_=>"cancelled"}),"phase":phase,
 "prompt_tokens":self.prompt,"cached_tokens":self.cached,"completion_tokens":self.output,
 "queue_ms":self.admitted.unwrap_or(end),"prepare_ms":self.admitted.map(|t|self.prefill.unwrap_or(end).saturating_sub(t)),
 "prefill_ms":self.prefill.map(|t|self.first.unwrap_or(end).saturating_sub(t)),
 "decode_ms":self.first.map(|t|end.saturating_sub(t)),"total_ms":total})
    }
}
impl Drop for Record {
    fn drop(&mut self) {
        let Some(path) = std::env::var_os("HAYASE_REQUEST_METRICS") else {
            return;
        };
        let mut line = self.report(self.start.elapsed().as_millis()).to_string();
        line.push('\n');
        if OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)
            .and_then(|mut f| f.write_all(line.as_bytes()))
            .is_err()
        {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| eprintln!("Cannot append Hayase request metrics"));
        }
    }
}
