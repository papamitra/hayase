use super::{Buffer, PackedMatvec, check, ds_gpu_upload};
use crate::sampling::Sampling;
use std::{
    ffi::c_void,
    io::{self, Read},
};

// Matches sampling::Options in gpu/sampling.h.
#[repr(C)]
#[derive(Clone, Copy)]
struct Options {
    seed: u64,
    position: u64,
    top_k: u32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    repetition: f32,
    frequency: f32,
    presence: f32,
}

unsafe extern "C" {
    fn ds_gpu_gumbel(
        logits: *const c_void,
        bias: *const c_void,
        scratch: *mut c_void,
        n: u32,
        seed: u64,
        position: u64,
    ) -> i32;
    fn ds_gpu_sample_workspace(n: u32, bytes: *mut usize) -> i32;
    fn ds_gpu_sample_biased(
        logits: *const c_void,
        scratch: *mut c_void,
        bytes: usize,
        n: u32,
        opts: *const Options,
        bias: *const c_void,
    ) -> i32;
}

pub(crate) struct Sampler {
    workspace: Buffer,
    bias: Buffer,
    biased: bool,
    vocab: u32,
    options: Option<Options>,
    pub(crate) shared_gumbel: bool,
}

impl Sampler {
    pub(crate) fn reserve(vocab: usize) -> io::Result<Self> {
        if vocab == 0 || vocab > i32::MAX as usize {
            return Err(io::Error::other("invalid sampling vocabulary"));
        }
        let mut bytes = 0;
        check("size GPU sampler", unsafe {
            ds_gpu_sample_workspace(vocab as u32, &mut bytes)
        })?;
        Ok(Self {
            workspace: Buffer::new(bytes)?,
            bias: Buffer::new(vocab * size_of::<f32>())?,
            biased: false,
            vocab: vocab as u32,
            options: None,
            shared_gumbel: false,
        })
    }

    pub(crate) fn set_bias(&mut self, entries: &[(u32, f32)]) -> io::Result<()> {
        self.biased = !entries.is_empty();
        if !self.biased {
            return Ok(());
        }
        let mut values = vec![0f32; self.vocab as usize];
        for &(id, bias) in entries {
            *values
                .get_mut(id as usize)
                .ok_or_else(|| io::Error::other("invalid bias token"))? = bias;
        }
        check("upload logit bias", unsafe {
            ds_gpu_upload(
                self.bias.address,
                values.as_ptr().cast(),
                size_of_val(&values[..]),
            )
        })
    }
    fn reset(&mut self, policy: Sampling, prompt: &[u32]) -> io::Result<()> {
        self.options = None;
        if policy.is_greedy() && !self.biased {
            return Ok(());
        }
        // High bit marks prompt membership for repetition penalty. Low bits
        // count only generated occurrences for frequency and presence.
        let mut counts = vec![0u32; self.vocab as usize];
        if policy.repetition_penalty != 1. {
            for &id in prompt {
                *counts
                    .get_mut(id as usize)
                    .ok_or_else(|| io::Error::other("invalid prompt token"))? = 1 << 31;
            }
        }
        check("reset sampling counts", unsafe {
            ds_gpu_upload(
                self.workspace.address,
                counts.as_ptr().cast(),
                size_of_val(&counts[..]),
            )
        })?;
        let seed = if let Some(seed) = policy.seed {
            seed
        } else {
            let mut bytes = [0; 8];
            std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
            u64::from_ne_bytes(bytes)
        };
        self.options = Some(Options {
            seed,
            position: 0,
            top_k: policy.top_k,
            temperature: policy.temperature,
            top_p: policy.top_p,
            min_p: policy.min_p,
            repetition: policy.repetition_penalty,
            frequency: policy.frequency_penalty,
            presence: policy.presence_penalty,
        });
        Ok(())
    }
}

impl PackedMatvec {
    pub(crate) fn start_sampling(&mut self, policy: Sampling, prompt: &[u32]) -> io::Result<()> {
        match self.sampler.as_mut() {
            Some(sampler) => sampler.reset(policy, prompt),
            None if policy.is_greedy() => Ok(()),
            None => Err(io::Error::other("sampling workspace not reserved")),
        }
    }

    pub(crate) fn sampling(&self) -> bool {
        self.sampler.as_ref().is_some_and(|s| s.options.is_some())
    }

    fn unfiltered_options(&self) -> Option<Options> {
        let sampler = self.sampler.as_ref()?;
        if sampler.biased {
            return None;
        }
        let o = sampler.options?;
        if o.temperature != 1.
            || o.top_p != 1.
            || o.top_k != 0
            || o.min_p != 0.
            || o.repetition != 1.
            || o.frequency != 0.
            || o.presence != 0.
        {
            return None;
        }
        Some(o)
    }

    pub(crate) fn shared_gumbel(&self) -> bool {
        self.sampler.as_ref().is_some_and(|s| s.shared_gumbel)
            && self.unfiltered_options().is_some()
    }

    /// A biased row is a draft preview. Only the target commits a position.
    pub(crate) fn gumbel_pick(
        &mut self,
        row: usize,
        vocab: usize,
        draft: Option<(&Self, usize)>,
    ) -> io::Result<u32> {
        let sampler = self
            .sampler
            .as_ref()
            .ok_or_else(|| io::Error::other("missing GPU sampler"))?;
        let options = self
            .unfiltered_options()
            .ok_or_else(|| io::Error::other("invalid Gumbel policy"))?;
        if vocab != sampler.vocab as usize || row >= super::MAX_OUTPUT_WINDOW || vocab > 262144 {
            return Err(io::Error::other("invalid Gumbel shape"));
        }
        let stride = vocab * size_of::<f32>();
        self.output.require("sample logits", (row + 1) * stride)?;
        let (bias, ahead) = if let Some((gpu, index)) = draft {
            gpu.output.require("draft bias", stride)?;
            (gpu.output.address, index)
        } else {
            (std::ptr::null_mut(), 0)
        };
        let scratch = sampler.workspace.address;
        let result = sampler.workspace.at(stride);
        let logits = self.output.at(row * stride);
        self.launch("Gumbel sample", |_| unsafe {
            ds_gpu_gumbel(
                logits,
                bias,
                scratch,
                vocab as u32,
                options.seed,
                options.position + ahead as u64,
            )
        })?;
        let mut id = 0u32;
        self.download_bytes(result, (&mut id as *mut u32).cast(), size_of::<u32>())?;
        if id as usize >= vocab {
            return Err(io::Error::other("non-finite sampling scores"));
        }
        if draft.is_none() {
            self.sampler
                .as_mut()
                .unwrap()
                .options
                .as_mut()
                .unwrap()
                .position += 1;
        }
        Ok(id)
    }

    /// Preview the sorted CDF draw without advancing the target or its penalties.
    /// Keep SplitMix64 in sync with sampling::uniform in gpu/sampling.h.
    #[cfg(feature = "cuda")]
    pub(crate) fn unfiltered_draw(&self, ahead: usize) -> Option<f64> {
        if self.shared_gumbel() {
            return None;
        }
        let o = self.unfiltered_options()?;
        let counter = o.position.wrapping_add(ahead as u64).wrapping_add(1);
        let mut z = o
            .seed
            .wrapping_add(counter.wrapping_mul(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        Some(((z ^ (z >> 31)) >> 12) as f64 / 4503599627370496.)
    }

    pub(crate) fn select_output(&mut self, vocab: usize, row: usize) -> io::Result<u32> {
        if !self.sampling() {
            debug_assert_eq!(row, 0);
            return self.greedy_output(None, vocab);
        }
        if self.shared_gumbel() {
            return self.gumbel_pick(row, vocab, None);
        }
        let sampler = self.sampler.as_mut().unwrap();
        if vocab != sampler.vocab as usize || row >= super::MAX_OUTPUT_WINDOW {
            return Err(io::Error::other("invalid sampling shape"));
        }
        let stride = vocab * size_of::<f32>();
        self.output.require("sample logits", (row + 1) * stride)?;
        let logits = self.output.at(row * stride);
        let result = sampler.workspace.at(stride);
        let state = sampler.options.as_mut().unwrap();
        let options = *state;
        state.position += 1;
        let scratch = sampler.workspace.address;
        let bytes = sampler.workspace.bytes;
        let bias = if sampler.biased {
            sampler.bias.address as *const c_void
        } else {
            std::ptr::null()
        };
        self.launch("sample output", |_| unsafe {
            ds_gpu_sample_biased(logits, scratch, bytes, vocab as u32, &options, bias)
        })?;
        let mut id = 0u32;
        self.download_bytes(result, (&mut id as *mut u32).cast(), size_of::<u32>())?;
        if id as usize >= vocab {
            return Err(io::Error::other("non-finite sampling scores"));
        }
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_sampling_gumbel_previews_and_fallback() -> io::Result<()> {
        // More than one final reduction pass, and an incomplete final tile.
        const N: usize = 129280;
        let mut gpu = PackedMatvec::new(4, 4096, 2 * N)?;
        let mut bias = PackedMatvec::new(4, 4096, N)?;
        gpu.sampler = Some(Sampler::reserve(N)?);
        gpu.sampler.as_mut().unwrap().shared_gumbel = true;
        let mut scores = vec![0.; 2 * N];
        gpu.upload_activation(gpu.output.address, &scores)?;
        bias.upload_activation(bias.output.address, &scores[..N])?;
        gpu.sampler.as_mut().unwrap().set_bias(&[(543, 100.)])?;
        gpu.start_sampling(Default::default(), &[])?;
        assert_eq!(gpu.select_output(N, 0)?, 543);
        gpu.sampler.as_mut().unwrap().set_bias(&[])?;
        gpu.start_sampling(Default::default(), &[])?;
        assert!(!gpu.sampling());
        let policy = Sampling {
            temperature: 1.,
            seed: Some(1214),
            ..Default::default()
        };
        gpu.start_sampling(policy, &[])?;
        #[cfg(feature = "cuda")]
        assert!(gpu.unfiltered_draw(0).is_none());
        let previews = (0..5)
            .map(|i| gpu.gumbel_pick(i % 2, N, Some((&bias, i))))
            .collect::<io::Result<Vec<_>>>()?;
        for (i, &preview) in previews.iter().enumerate() {
            // For uniform logits the maximum is at the largest uniform draw.
            let expected = (0..N)
                .max_by_key(|&id| {
                    let counter = (i * 262144 + id + 1) as u64;
                    let z = 1214u64.wrapping_add(counter.wrapping_mul(0x9e3779b97f4a7c15));
                    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    (z ^ (z >> 31)) >> 12
                })
                .unwrap();
            assert_eq!(preview as usize, expected);
            assert_eq!(gpu.select_output(N, 0)?, preview);
        }
        gpu.start_sampling(policy, &[])?;
        scores[N - 1] = 1000.;
        bias.upload_activation(bias.output.address, &scores[..N])?;
        assert_eq!(gpu.gumbel_pick(0, N, Some((&bias, 0)))?, (N - 1) as u32);
        assert_eq!(gpu.select_output(N, 1)?, previews[0]);
        scores[1] = f32::NAN;
        scores[N + 13] = 1000.;
        gpu.upload_activation(gpu.output.address, &scores)?;
        assert!(gpu.select_output(N, 0).is_err());
        gpu.start_sampling(Sampling { top_k: 2, ..policy }, &[])?;
        assert!(!gpu.shared_gumbel());
        assert_eq!(gpu.select_output(N, 1)?, 13);
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_sampling_filters_penalties_and_request_reset() -> io::Result<()> {
        const N: usize = 129280;
        let mut gpu = PackedMatvec::new(4, 4096, 2 * N)?;
        gpu.sampler = Some(Sampler::reserve(N)?);
        let mut scores = vec![-1000.; 2 * N];
        scores[7] = 3.;
        scores[N - 1] = 2.;
        scores[N + 15] = 2.;
        scores[N + 19] = 1.;
        gpu.upload_activation(gpu.output.address, &scores)?;
        let policy = Sampling {
            temperature: 1.,
            seed: Some(0),
            ..Default::default()
        };
        // SplitMix64(0) gives 0.8833, between softmax(1) and softmax(1/0.4).
        for (params, expected) in [
            (policy, N - 1),
            (
                Sampling {
                    temperature: 0.4,
                    ..policy
                },
                7,
            ),
            (Sampling { top_k: 1, ..policy }, 7),
            (
                Sampling {
                    top_p: 0.7,
                    ..policy
                },
                7,
            ),
            (
                Sampling {
                    min_p: 0.4,
                    ..policy
                },
                7,
            ),
            (
                Sampling {
                    temperature: 0.,
                    repetition_penalty: 2.,
                    ..policy
                },
                N - 1,
            ),
        ] {
            gpu.start_sampling(params, &[7])?;
            assert_eq!(gpu.select_output(N, 0)?, expected as u32);
        }
        let penalties = Sampling {
            temperature: 0.,
            presence_penalty: 0.6,
            frequency_penalty: 0.6,
            ..policy
        };
        for _ in 0..2 {
            gpu.start_sampling(penalties, &[15])?;
            assert_eq!(gpu.select_output(N, 1)?, 15);
            assert_eq!(gpu.select_output(N, 1)?, 19);
        }
        gpu.start_sampling(Default::default(), &[])?;
        assert!(!gpu.sampling());
        assert_eq!(gpu.select_output(N, 0)?, 7);
        // Ties, a partial final tile, and a nucleus spanning multiple tiles.
        scores.fill(0.);
        gpu.upload_activation(gpu.output.address, &scores)?;
        gpu.start_sampling(
            Sampling {
                top_k: 1025,
                top_p: 0.5,
                ..policy
            },
            &[],
        )?;
        assert_eq!(gpu.select_output(N, 0)?, 453);
        gpu.start_sampling(policy, &[])?;
        #[cfg(feature = "cuda")]
        {
            let draws: Vec<_> = (0..6).map(|i| gpu.unfiltered_draw(i).unwrap()).collect();
            for draw in draws {
                assert_eq!(gpu.unfiltered_draw(0), Some(draw));
                assert_eq!(gpu.select_output(N, 0)?, (draw * N as f64) as u32);
            }
            gpu.start_sampling(policy, &[])?;
        }
        assert_eq!(
            gpu.select_output(N, 1)?,
            (0.8833108082136426 * N as f64) as u32
        );
        // Identical logits must replay the same RNG stream regardless of
        // the number of projected rows, including after a request reset.
        let mut replay = |seed, batched| -> io::Result<Vec<u32>> {
            gpu.start_sampling(
                Sampling {
                    seed: Some(seed),
                    ..policy
                },
                &[],
            )?;
            (0..24)
                .map(|i| gpu.select_output(N, if batched { i % 2 } else { 0 }))
                .collect()
        };
        let baseline = replay(1234, false)?;
        assert_ne!(baseline, replay(1235, false)?);
        assert_eq!(baseline, replay(1234, true)?);
        scores[N - 2] = f32::NAN;
        gpu.upload_activation(gpu.output.address, &scores)?;
        assert!(gpu.select_output(N, 0).is_err());
        Ok(())
    }
}
