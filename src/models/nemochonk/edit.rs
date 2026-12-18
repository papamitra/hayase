use super::{Result, Shard};
use std::path::Path;

pub(super) struct Edit {
    pub basis: Vec<f32>,
    pub strength: Vec<f32>,
}
impl Edit {
    pub fn load(path: &Path) -> Result<Vec<Self>> {
        let file = Shard::open(path)?;
        let read = |name: String, shape: &[usize]| -> Result<Vec<f32>> {
            let mut bytes = vec![0; 4 * shape.iter().product::<usize>()];
            file.read(&name, "F32", shape, &mut bytes)?;
            let values: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err("nonfinite NC edit".into());
            }
            Ok(values)
        };
        (8..=35)
            .map(|i| {
                Ok(Self {
                    basis: read(format!("B.{i}"), &[3072, 3])?,
                    strength: read(format!("s.{i}"), &[3])?,
                })
            })
            .collect()
    }
    pub fn apply(&self, x: &mut [f64]) {
        let mut dots = [0.; 3];
        for (v, row) in x.iter().zip(self.basis.chunks_exact(3)) {
            for j in 0..3 {
                dots[j] += v * f64::from(row[j]);
            }
        }
        for (v, row) in x.iter_mut().zip(self.basis.chunks_exact(3)) {
            for j in 0..3 {
                *v -= dots[j] * f64::from(self.strength[j]) * f64::from(row[j]);
            }
        }
    }
}
