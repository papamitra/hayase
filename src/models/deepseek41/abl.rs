//! Abyss ABL1: a shared basis and per-layer strengths for the two output projections.
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

const MAX_RANK: usize = 4;

#[derive(Clone, Copy)]
pub(crate) enum Output {
    Attention = 0,
    SharedExpert = 1,
}

pub(crate) struct Abl1 {
    rank: usize,
    basis: Vec<f32>,
    strengths: Vec<[f32; 2]>,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl Abl1 {
    pub(crate) fn open(path: &Path, width: usize, layers: usize) -> io::Result<Self> {
        Self::read(BufReader::new(File::open(path)?), width, layers)
    }

    fn read(mut input: impl Read, width: usize, layers: usize) -> io::Result<Self> {
        let mut header = [0; 16];
        input.read_exact(&mut header)?;
        if &header[..4] != b"ABL1" {
            return Err(invalid("expected an Abyss ABL1 vector"));
        }
        let dimension =
            |offset| u32::from_le_bytes(header[offset..offset + 4].try_into().unwrap()) as usize;
        let rank = dimension(8);
        if dimension(4) != width || dimension(12) != layers || !(1..=MAX_RANK).contains(&rank) {
            return Err(invalid(
                "ABL1 vector dimensions do not match the DS checkpoint",
            ));
        }

        let mut coefficient = || {
            let mut bytes = [0; 4];
            input.read_exact(&mut bytes)?;
            let value = f32::from_le_bytes(bytes);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(invalid("non-finite ABL1 coefficient"))
            }
        };
        let basis = (0..width * rank)
            .map(|_| coefficient())
            .collect::<io::Result<_>>()?;
        let strengths = (0..layers)
            .map(|_| Ok([coefficient()?, coefficient()?]))
            .collect::<io::Result<_>>()?;
        if input.read(&mut [0; 1])? != 0 {
            return Err(invalid("unexpected bytes after the ABL1 coefficients"));
        }
        Ok(Self {
            rank,
            basis,
            strengths,
        })
    }

    pub(super) fn directions(&self) -> (&[f32], usize) {
        (&self.basis, self.rank)
    }

    pub(super) fn strength(&self, layer: usize, target: Output) -> f32 {
        self.strengths[layer][target as usize]
    }

    pub(crate) fn project(&self, layer: usize, target: Output, values: &mut [f32]) {
        let strength = self.strength(layer, target);
        if strength == 0.0 {
            return;
        }
        debug_assert_eq!(values.len() * self.rank, self.basis.len());
        // x <- x - strength * Q * (Qᵀ x). Q is stored row-major.
        let mut coefficients = [0.0; MAX_RANK];
        for (&value, row) in values.iter().zip(self.basis.chunks_exact(self.rank)) {
            for (coefficient, &direction) in coefficients.iter_mut().zip(row) {
                *coefficient += direction * value;
            }
        }
        for (value, row) in values.iter_mut().zip(self.basis.chunks_exact(self.rank)) {
            let component = row
                .iter()
                .zip(coefficients)
                .map(|(&q, c)| q * c)
                .sum::<f32>();
            *value -= strength * component;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        let mut file = b"ABL1".to_vec();
        file.extend([3u32, 2, 1].into_iter().flat_map(u32::to_le_bytes));
        file.extend(
            [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.25, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        file
    }

    #[test]
    fn applies_two_directions_with_the_strength_for_each_site() {
        let file = fixture();
        let edit = Abl1::read(file.as_slice(), 3, 1).unwrap();
        let mut attn = [8.0, -4.0, 7.0];
        let mut shared = attn;
        edit.project(0, Output::Attention, &mut attn);
        edit.project(0, Output::SharedExpert, &mut shared);
        assert_eq!(attn, [6.0, -3.0, 7.0]);
        assert_eq!(shared, [0.0, 0.0, 7.0]);
    }

    #[test]
    fn rejects_wrong_dimensions_and_malformed_coefficients() {
        let mut file = fixture();
        assert!(Abl1::read(file.as_slice(), 2, 1).is_err());
        assert!(Abl1::read(&file[..file.len() - 1], 3, 1).is_err());
        file.push(0);
        assert!(Abl1::read(file.as_slice(), 3, 1).is_err());
        file.pop();
        file[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Abl1::read(file.as_slice(), 3, 1).is_err());
    }
}
