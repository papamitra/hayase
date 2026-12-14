//! Resolved token selection policy. Batch commands default to greedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub seed: Option<u64>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            seed: None,
            temperature: 0.,
            top_p: 1.,
            top_k: 0,
            min_p: 0.,
            repetition_penalty: 1.,
            frequency_penalty: 0.,
            presence_penalty: 0.,
        }
    }
}

impl Sampling {
    pub fn is_greedy(self) -> bool {
        (self.temperature == 0. || self.top_k == 1)
            && self.repetition_penalty == 1.
            && self.frequency_penalty == 0.
            && self.presence_penalty == 0.
    }
}
