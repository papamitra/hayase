//! A single cold routed expert can run independently while GPU work is queued.
use crate::gguf::{TensorType, decode_f16};
use TensorType::*;
use rayon::prelude::*;
include!(concat!(env!("OUT_DIR"), "/codebooks.rs"));

pub(super) fn supported(k: TensorType) -> bool {
    matches!(k, Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq1S | Iq1M)
}
pub(super) fn dot(k: TensorType, bytes: &[u8], x: &[f32]) -> f32 {
    let mut result = 0.;
    for (b, x) in bytes
        .chunks_exact(k.block().1 as usize)
        .zip(x.chunks_exact(256))
    {
        let d = if k == Iq1M {
            decode_f16((0..4).fold(0, |bits, j| bits | u16::from(b[49 + 2 * j] >> 4) << (4 * j)))
        } else {
            decode_f16(u16::from_le_bytes([b[0], b[1]]))
        };
        let word = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as usize;
        let mut sum = 0.;
        for (i, part) in x.chunks_exact(8).enumerate() {
            let g = i / 4;
            let s = i % 4;
            let (grid, signs, scale, shift) = match k {
                Iq2Xxs | Iq3Xxs => {
                    let p = if k == Iq2Xxs { 6 + 8 * g } else { 66 + 4 * g };
                    let code = word(p) | (word(p + 2) << 16);
                    let signs = KSIGNS_IQ2XS[(code >> (7 * s)) & 127];
                    let scale = (0.5 + (code >> 28) as f32) * 0.25;
                    if k == Iq2Xxs {
                        (IQ2XXS_GRID[b[p - 4 + s] as usize], signs, scale, 0.)
                    } else {
                        (
                            IQ3XXS_GRID[b[2 + 2 * i] as usize] as u64
                                | ((IQ3XXS_GRID[b[3 + 2 * i] as usize] as u64) << 32),
                            signs,
                            2. * scale,
                            0.,
                        )
                    }
                }
                Iq2Xs => {
                    let code = word(2 + 2 * i);
                    (
                        IQ2XS_GRID[code & 511],
                        KSIGNS_IQ2XS[code >> 9],
                        (0.5 + ((b[66 + g] >> (4 * (s / 2))) & 15) as f32) * 0.25,
                        0.,
                    )
                }
                Iq2S => {
                    let code = b[2 + i] as usize | ((((b[66 + g] >> (2 * s)) & 3) as usize) << 8);
                    (
                        IQ2S_GRID[code],
                        b[34 + i],
                        (0.5 + ((b[74 + g] >> (4 * (s / 2))) & 15) as f32) * 0.25,
                        0.,
                    )
                }
                Iq1M => {
                    let hi = usize::from(b[32 + i / 2] >> (4 * (i % 2)));
                    let code = usize::from(b[i]) | ((hi & 7) << 8);
                    let scale = word(48 + 2 * (i / 8)) >> (3 * ((i / 2) % 4));
                    (
                        IQ1S_GRID[code],
                        0,
                        (2 * (scale & 7) + 1) as f32,
                        if hi & 8 == 0 { 0.125 } else { -0.125 },
                    )
                }
                Iq1S => {
                    let high = word(34 + 2 * g);
                    let code = b[2 + i] as usize | (((high >> (3 * s)) & 7) << 8);
                    (
                        IQ1S_GRID[code],
                        0,
                        (2 * ((high >> 12) & 7) + 1) as f32,
                        if high & 32768 == 0 { 0.125 } else { -0.125 },
                    )
                }
                _ => unreachable!(),
            };
            let mut sub = 0.;
            for (j, &v) in part.iter().enumerate() {
                let weight = (grid >> (8 * j)) as i8 as f32 + shift;
                sub += v * if signs & (1 << j) == 0 {
                    weight
                } else {
                    -weight
                };
            }
            sum += sub * scale;
        }
        result += d * sum;
    }
    result
}

pub(super) fn compute(
    kinds: [TensorType; 3],
    matrices: [Vec<u8>; 3],
    x: Vec<f32>,
    scale: f32,
) -> Vec<f32> {
    let [gate, up, down] = matrices;
    let row = |i: usize| x.len() / 256 * kinds[i].block().1 as usize;
    let hidden: Vec<_> = gate
        .par_chunks_exact(row(0))
        .zip(up.par_chunks_exact(row(1)))
        .map(|(g, u)| {
            let a = dot(kinds[0], g, &x).min(10.);
            let b = dot(kinds[1], u, &x).clamp(-10., 10.);
            a / (1. + (-a).exp()) * b * scale
        })
        .collect();
    down.par_chunks_exact(hidden.len() / 256 * kinds[2].block().1 as usize)
        .map(|d| dot(kinds[2], d, &hidden))
        .collect()
}

#[test]
fn signed_iq2_blocks() {
    let mut b = [0u8; 66];
    b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    assert_eq!(dot(Iq2Xxs, &b, &[1.; 256]), 256.);
    b[6] = 1;
    assert_eq!(dot(Iq2Xxs, &b, &[1.; 256]), 252.);
}
