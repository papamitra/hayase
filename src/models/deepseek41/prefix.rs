//! One checkpoint from the preceding stream request. Only the local rings wrap.
//! Compressed keys and values stay at their original absolute positions.
use super::{DeepSeek41, SLIDING_WINDOW};
use std::io;

pub(super) struct Prefix {
    len: usize,
    local: Vec<u8>,
    features: Vec<f32>,
}

fn checkpoint(prompt: usize, capacity: usize) -> usize {
    // Leave a variable tail for the next user message. Complete compression
    // groups and prefill chunks avoid having to restore pending half-groups.
    let stride = if capacity.is_multiple_of(2) {
        capacity
    } else {
        capacity * 2
    };
    prompt.saturating_sub(SLIDING_WINDOW) / stride * stride
}

impl Prefix {
    pub(super) fn reserve(engine: &DeepSeek41<'_>) -> Option<Self> {
        let mut local = Vec::new();
        let mut features = Vec::new();
        let size = engine.gpu.local_attention_bytes();
        let count = engine
            .dspark_capture
            .as_ref()
            .map_or(0, |c| c.features.len());
        local.try_reserve_exact(size).ok()?;
        features.try_reserve_exact(count).ok()?;
        local.resize(size, 0);
        features.resize(count, 0.);
        Some(Self {
            len: 0,
            local,
            features,
        })
    }

    pub(super) fn restore(
        &mut self,
        engine: &mut DeepSeek41<'_>,
        prompt: &[u32],
    ) -> io::Result<()> {
        // Never reuse an image-bearing sequence by text ID alone.
        if self.len == 0
            || self.len >= prompt.len()
            || !engine.images.is_empty()
            || !prompt.starts_with(&engine.history[..self.len])
        {
            self.len = 0;
            engine.reset_sequence();
            return Ok(());
        }
        engine.gpu.restore_local_attention(&self.local)?;
        if let Some(capture) = &mut engine.dspark_capture {
            capture.features.copy_from_slice(&self.features);
        }
        engine.history.truncate(self.len);
        engine.verification_output_pairs = 0;
        for (layer, state) in engine.attention.iter_mut().enumerate() {
            state.pending = None;
            if let Some(count) = self.len.checked_div(engine.ratios[layer] as usize) {
                state.compressed.truncate(count);
            }
        }
        Ok(())
    }

    pub(super) fn save(
        &mut self,
        engine: &mut DeepSeek41<'_>,
        prompt: usize,
        capacity: usize,
    ) -> io::Result<()> {
        let len = engine.history.len();
        if len <= self.len || len != checkpoint(prompt, capacity) || !engine.images.is_empty() {
            return Ok(());
        }
        engine.gpu.save_local_attention(&mut self.local)?;
        if let Some(capture) = &engine.dspark_capture {
            self.features.copy_from_slice(&capture.features);
        }
        self.len = len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoints_never_split_chunks_or_compression_groups() {
        for capacity in 1..=128 {
            for length in [1, 129, 512, 1031, 262144] {
                let n = checkpoint(length, capacity);
                assert!(n.is_multiple_of(2) && n.is_multiple_of(capacity));
                assert!(n == 0 || n + SLIDING_WINDOW <= length);
            }
        }
    }
}
