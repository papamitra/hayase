//! Model boundary for the Chat Completions worker.
use serde_json::Value;
use std::{future::Future, ops::Range, path::PathBuf, pin::Pin};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Emit<'a> = dyn FnMut(&'static str, &str) + 'a;

pub trait OutputParser: Send {
    fn push(&mut self, piece: &str, emit: &mut Emit<'_>);
    fn finish(&mut self, id: u64, emit: &mut Emit<'_>) -> Vec<Value>;
}

pub struct Prepared {
    pub sampling: crate::sampling::Sampling,
    pub text: String,
    pub special_ranges: Option<Vec<Range<usize>>>,
    pub image_files: Vec<PathBuf>,
    pub files: Option<Vec<std::sync::Arc<std::fs::File>>>,
    pub parser: Box<dyn OutputParser>,
}

pub type Preparation<'a> = Pin<Box<dyn Future<Output = Result<Prepared, &'static str>> + 'a>>;
pub trait ChatAdapter: Send {
    fn default_model_id(&self) -> &'static str;
    fn prepare(&mut self, data: Value) -> Preparation<'_>;
}

pub fn load() -> Result<Box<dyn ChatAdapter>, Error> {
    #[cfg(feature = "model-deepseek41")]
    {
        super::ds41_chat::load()
    }
    #[cfg(not(feature = "model-deepseek41"))]
    {
        Err("no chat model enabled in this build".into())
    }
}

#[cfg(all(test, not(feature = "model-deepseek41")))]
#[test]
fn missing_model_is_reported() {
    assert!(load().is_err());
}
