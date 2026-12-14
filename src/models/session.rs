//! In-process boundary shared by the batch CLI and the HTTP worker.
use std::{
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};

#[derive(serde::Deserialize)]
pub struct Request {
    #[serde(skip)]
    pub sampling: crate::sampling::Sampling,
    pub request_id: Option<u64>,
    pub prompt: String,
    // Only the in-process renderer can mark control tokens.
    #[serde(skip)]
    pub special_ranges: Option<Vec<std::ops::Range<usize>>>,
    pub max_tokens: usize,
    #[serde(default)]
    pub image_files: Vec<PathBuf>,
}

#[derive(serde::Serialize)]
#[serde(untagged)]
pub enum Event<'a> {
    Ready {
        ready: bool,
        context: usize,
    },
    Error {
        error: &'static str,
    },
    Length {
        error: &'static str,
        prompt_tokens: usize,
    },
    Prefill {
        prefill: usize,
        reused: usize,
    },
    Delta {
        delta: &'a str,
    },
    Finish {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Cancelled {
        finish_reason: &'static str,
    },
}

pub trait Session {
    fn receive(&mut self) -> Option<(Request, Arc<AtomicBool>)>;
    fn send(&mut self, event: Event<'_>);
}
