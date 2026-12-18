use super::{Buffer, Ptr, Result, Session, Value, ok};
use crate::sampling::Sampling;
use std::io::Read;

const VOCAB: usize = 262144;
#[derive(Default)]
#[repr(C)]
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
    fn nc_sample_workspace(n: u32, bytes: *mut usize) -> i32;
    fn nc_draw(s: Ptr, ids: Ptr, row: u32, data: Ptr, bytes: usize, opt: &Options) -> i32;
}

pub(super) fn parse(req: &Value) -> std::result::Result<Sampling, &'static str> {
    let number = |key: &'static str, lo: f32, hi: f32, default: f32| {
        if req[key].is_null() {
            return Ok(default);
        }
        req[key]
            .as_f64()
            .map(|v| v as f32)
            .filter(|x| (lo..=hi).contains(x))
            .ok_or(key)
    };
    let top_k = match &req["top_k"] {
        Value::Null => 0,
        x if x.as_i64() == Some(-1) => 0,
        x => x.as_u64().filter(|&n| n <= VOCAB as u64).ok_or("top_k")? as u32,
    };
    let seed = match &req["seed"] {
        Value::Null => None,
        x if x.as_i64() == Some(-1) => None,
        x => Some(x.as_u64().ok_or("seed")?),
    };
    let top_p = number("top_p", f32::MIN_POSITIVE, 1., 1.)?;
    let min_p = number("min_p", 0., 1., 0.)?;
    // Keep an unconfigured client greedy. A truncation filter on its own
    // requests sampling at unit temperature unless explicitly overridden.
    let default = if top_k > 1 || top_p < 1. || min_p > 0. {
        1.
    } else {
        0.
    };
    Ok(Sampling {
        temperature: number("temperature", 0., 2., default)?,
        top_p,
        top_k,
        min_p,
        seed,
        repetition_penalty: number("repetition_penalty", 0.01, 100., 1.)?,
        frequency_penalty: number("frequency_penalty", -2., 2., 0.)?,
        presence_penalty: number("presence_penalty", -2., 2., 0.)?,
    })
}
pub(super) struct Sampler {
    workspace: Buffer,
    counts: Vec<u32>,
    opts: Options,
}
impl Sampler {
    pub(super) fn new() -> Result<Self> {
        let mut bytes = 0;
        ok(unsafe { nc_sample_workspace(VOCAB as u32, &mut bytes) })?;
        Ok(Self {
            workspace: Buffer::new(bytes)?,
            counts: vec![0; VOCAB],
            opts: Options::default(),
        })
    }
    pub(super) fn start(&mut self, s: Sampling, prompt: &[u32]) -> Result<()> {
        let seed = if let Some(seed) = s.seed {
            seed
        } else {
            let mut bytes = [0u8; 8];
            std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
            u64::from_ne_bytes(bytes)
        };
        self.opts = Options {
            seed,
            position: 0,
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
            repetition: s.repetition_penalty,
            frequency: s.frequency_penalty,
            presence: s.presence_penalty,
        };
        self.counts.fill(0);
        // The high bit marks prompt membership for repetition_penalty.
        // Frequency and presence use generated tokens only.
        if s.repetition_penalty != 1. {
            for &id in prompt {
                self.counts[id as usize] = 1 << 31;
            }
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.counts.as_ptr().cast::<u8>(),
                std::mem::size_of_val(self.counts.as_slice()),
            )
        };
        self.workspace.put(0, bytes)
    }
    pub(super) fn draw(&mut self, session: &Session, row: usize, pos: usize) -> Result<()> {
        self.opts.position = pos as u64;
        ok(unsafe {
            nc_draw(
                session.scratch.0,
                session.token.0,
                row as u32,
                self.workspace.0,
                self.workspace.1,
                &self.opts,
            )
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn request_policy() {
        assert!(parse(&json!({})).unwrap().is_greedy());
        assert!(
            parse(&json!({"temperature":0,"top_p":0.8}))
                .unwrap()
                .is_greedy()
        );
        assert!(
            parse(&json!({"temperature":1,"top_k":1}))
                .unwrap()
                .is_greedy()
        );
        assert!(
            !parse(&json!({"temperature":0,"frequency_penalty":1}))
                .unwrap()
                .is_greedy()
        );
        assert_eq!(parse(&json!({"top_k":42,"seed":7,"top_p":0.95,"min_p":0.1,"repetition_penalty":1.1,"frequency_penalty":0.2,"presence_penalty":0.3})).unwrap(),Sampling{temperature:1.,top_k:42,seed:Some(7),top_p:0.95,min_p:0.1,repetition_penalty:1.1,frequency_penalty:0.2,presence_penalty:0.3});
        for bad in [
            json!({"temperature":-0.1}),
            json!({"seed":1.5}),
            json!({"top_p":0}),
            json!({"top_k":-2}),
            json!({"min_p":1.1}),
            json!({"repetition_penalty":0}),
            json!({"presence_penalty":3}),
        ] {
            assert!(parse(&bad).is_err());
        }
    }
}
