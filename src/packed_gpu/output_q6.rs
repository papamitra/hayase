//! Lossless CUDA output matrix packing, after any draft copy has been made.
use super::{MAX_OUTPUT_WINDOW, PackedMatvec, check};
use crate::gguf::{Gguf, TensorType};
use std::{ffi::c_void, io};

unsafe extern "C" {
    fn ds_cuda_split6(w: *mut c_void, scratch: *mut c_void, blocks: u32) -> i32;
    fn ds_cuda_project_split6(
        w: *const c_void,
        x: *const c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        n: u32,
    ) -> i32;
}

pub(super) struct OutputQ6 {
    name: String,
    weights: *const c_void,
    rows: usize,
    columns: usize,
}

impl PackedMatvec {
    pub(crate) fn prepare_output_q6(
        &mut self,
        model: &Gguf,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> io::Result<()> {
        let Some(m) = self.resident_q8_output_projection(model, name, columns, rows)? else {
            return Ok(());
        };
        if m.kind != TensorType::Q6K
            || columns == 0
            || rows % 4 != 0
            || columns % 256 != 0
            || m.bytes > u32::MAX as usize
            || m.bytes > self.weights.bytes
            || model.tensor(name)?.bytes != m.bytes as u64
            || m.bytes != rows * (columns / 256) * 210
        {
            return Ok(());
        }
        // The cache still owns the memory. Remove its GGUF mapping before
        // changing the layout so unrelated readers go back to the file.
        let weights = self.resident.as_mut().unwrap().take_matrix(name, m.bytes)?;
        check("repack resident Q6_K output", unsafe {
            ds_cuda_split6(weights, self.weights.address, (m.bytes / 210) as u32)
        })?;
        self.output_q6 = Some(OutputQ6 {
            name: name.to_owned(),
            weights,
            rows,
            columns,
        });
        Ok(())
    }

    pub(crate) fn trim_output_scratch(&mut self, bytes: usize) -> io::Result<()> {
        if self.output_q6.is_some() && bytes < self.weights.bytes {
            self.weights = super::Buffer::new(bytes)?;
        }
        Ok(())
    }

    pub(super) fn project_output_q6(
        &mut self,
        name: &str,
        input: &[f32],
        columns: usize,
        rows: usize,
    ) -> io::Result<bool> {
        let Some(head) = &self.output_q6 else {
            return Ok(false);
        };
        if head.name != name || head.rows != rows || head.columns != columns {
            return Ok(false);
        }
        let count = input.len() / columns;
        if !(1..=MAX_OUTPUT_WINDOW).contains(&count) || input.len() != columns * count {
            return Ok(false);
        }
        let weights = head.weights;
        self.output
            .require("Q6_K output", rows * count * size_of::<f32>())?;
        self.pack_dense_q8_rows(input)?;
        let packed = self.dense_q8_input.as_ref().expect("packed input").address;
        self.launch("project split Q6_K output", |gpu| unsafe {
            ds_cuda_project_split6(
                weights,
                packed,
                gpu.output.address,
                rows as u32,
                columns as u32,
                count as u32,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 1;
            profile.stats.resident_weight_bytes += rows * (columns / 256) * 210;
            profile.stats.dense_q8_projections += count as u64;
        }
        Ok(true)
    }
}

#[test]
#[ignore = "requires CUDA"]
fn split6_preserves_output_windows() -> io::Result<()> {
    use std::io::Write;
    const ROWS: usize = 128;
    const COLS: usize = 5120;
    const BLOCKS: usize = ROWS * (COLS / 256);
    let mut data = Vec::from(*b"GGUF");
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    data.extend(0u64.to_le_bytes());
    data.extend(4u64.to_le_bytes());
    data.extend(b"head");
    data.extend(2u32.to_le_bytes());
    data.extend((COLS as u64).to_le_bytes());
    data.extend((ROWS as u64).to_le_bytes());
    data.extend(14u32.to_le_bytes());
    data.extend(0u64.to_le_bytes());
    data.resize(data.len().next_multiple_of(32), 0);
    for i in 0..BLOCKS {
        data.extend((0..208).map(|j| (i * 71 + j * 37 + j / 5) as u8));
        data.extend([i as u8, if i % 2 == 0 { 18 } else { 146 }]);
    }
    let path = std::env::temp_dir().join(format!("hayase-output-{}.gguf", std::process::id()));
    std::fs::File::create_new(&path)?.write_all(&data)?;
    let model = Gguf::open(&path);
    std::fs::remove_file(path)?;
    let model = model?;
    // The row fallback also needs enough output space for one uncompressed row.
    let mut gpu = PackedMatvec::new(BLOCKS * 210, 6 * COLS, COLS.max(6 * ROWS))?;
    gpu.resident = super::ResidentWeights::load(&model, vec!["head"], 1 << 20, |_| false)?;
    gpu.reserve_dense_q8_input(COLS)?;
    assert_eq!(
        gpu.reserve_resident_output_window(&model, "head", COLS, ROWS)?,
        6
    );
    let input: Vec<_> = (0..6 * COLS)
        .map(|i| ((i * 173 % 255) as f32 - 127.) / 19.)
        .collect();
    let run = |gpu: &mut PackedMatvec, n: usize| -> io::Result<Vec<u32>> {
        if n == 1 {
            assert!(gpu.enqueue_rows_q8(&model, "head", &input[..COLS], ROWS)?);
        } else {
            gpu.enqueue_resident_output_window(&model, "head", &input[..n * COLS], COLS, ROWS)?;
        }
        let mut out = vec![0f32; n * ROWS];
        gpu.download(&mut out)?;
        assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|&v| v != 0.));
        Ok(out.into_iter().map(f32::to_bits).collect())
    };
    let reference = run(&mut gpu, 6)?;
    let mut row = vec![0f32; COLS];
    gpu.unpack_row(&model, "head", 7, &mut row)?;
    let row_bytes = COLS / 256 * 210;
    gpu.trim_output_scratch(row_bytes)?;
    assert_eq!(gpu.weights.bytes, BLOCKS * 210);
    gpu.prepare_output_q6(&model, "head", COLS, ROWS)?;
    assert!(gpu.output_q6.is_some());
    gpu.trim_output_scratch(row_bytes)?;
    assert_eq!(gpu.weights.bytes, row_bytes);
    for n in 1..=6 {
        assert_eq!(run(&mut gpu, n)?, reference[..n * ROWS]);
    }
    let mut fallback = vec![0f32; COLS];
    gpu.unpack_row(&model, "head", 7, &mut fallback)?;
    assert_eq!(fallback, row);
    Ok(())
}
