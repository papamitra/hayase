//! Batched attention projections. Only independent matrix work is batched.
//! Each query sees only its causal window, including when KV writes are grouped.
use super::*;

enum BatchMode {
    Full,
    Residual,
    KvOnly,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QueryWindow {
    forward: *const f32,
    inverse: *const f32,
    selected: *const u32,
    device: *const u32,
    start: u32,
    rows: u32,
    compressed: u32,
}

unsafe extern "C" {
    fn ds_gpu_attention_queries(
        output: *mut c_void,
        queries: *const c_void,
        values: *const c_void,
        extra: *const c_void,
        sinks: *const c_void,
        scratch: *mut c_void,
        bytes: usize,
        heads: u32,
        windows: *const QueryWindow,
        count: u32,
        root_width: f32,
        matrix_scores: bool,
        #[cfg(feature = "hip")] pair: crate::packed_gpu::AqlPair,
    ) -> i32;

    #[cfg(feature = "cuda")]
    fn ds_gpu_window_q5_float(
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
        tokens: u32,
        tensor: bool,
    ) -> i32;
    #[cfg(feature = "cuda")]
    fn ds_gpu_index_rms(
        values: *mut c_void,
        weights: *const c_void,
        width: u32,
        epsilon: f32,
        tokens: u32,
    ) -> i32;
    fn ds_gpu_rms_pack_batch(
        values: *mut c_void,
        weights: *const c_void,
        width: u32,
        epsilon: f32,
        packed: *mut c_void,
        tokens: u32,
    ) -> i32;
    fn ds_gpu_query_kv(
        input: *const c_void,
        query_kind: u32,
        kv_kind: u32,
        query_weights: *const c_void,
        kv_weights: *const c_void,
        query: *mut c_void,
        kv: *mut c_void,
        query_rows: u32,
        kv_rows: u32,
        columns: u32,
        tokens: u32,
    ) -> i32;
    #[cfg(feature = "hip")]
    fn ds_gpu_hip_normalize_query_kv(
        low: *const c_void,
        norm: *const c_void,
        rank: u32,
        packed: *mut c_void,
        keys: *mut c_void,
        values: *mut c_void,
        kv: *const c_void,
        capacity: u32,
        start: u32,
        n: u32,
        phases: *const f32,
        weights: *const c_void,
        epsilon: f32,
    ) -> i32;
    #[cfg(feature = "hip")]
    fn ds_gpu_hip_project_pack_q8(
        kind: u32,
        weights: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
        tokens: u32,
    ) -> i32;
    #[cfg(feature = "hip")]
    fn ds_gpu_hip_batch_q8(
        kind: u32,
        weights: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
        tokens: u32,
        wmma: bool,
    ) -> i32;
    #[cfg(feature = "cuda")]
    fn ds_cuda_prefill_projection(
        kind: u32,
        w: *const c_void,
        x: *const c_void,
        y: *mut c_void,
        rows: u32,
        cols: u32,
        groups: u32,
        n: u32,
        split: bool,
        scratch: *mut c_void,
        bytes: usize,
    ) -> i32;
    #[cfg(feature = "cuda")]
    fn ds_gpu_window_q8(
        kind: u32,
        weights: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
        tokens: u32,
    ) -> i32;
    #[cfg(feature = "cuda")]
    fn ds_gpu_tensor_q8(
        weights: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
        tokens: u32,
    ) -> i32;
}

#[cfg(feature = "cuda")]
impl PairScratch {
    // Reserve the larger batches for Tensor Core prefill only when requested.
    // Verification can still reuse the ordinary six-position projection.
    fn exact_capacity(&self) -> usize {
        self.capacity.min(if self.tensor_prefill { 6 } else { 32 })
    }

    // MoE runs after attention on the same stream. For larger windows put
    // the two FP32 query-sized arrays at the end of the idle MoE buffer.
    // The front remains available for matrix expansion and score tiles.
    fn projection_space(&self, bytes: usize, rows: usize) -> Option<usize> {
        if rows <= self.capacity {
            return Some(bytes);
        }
        if rows > 1024 || self.tensor_prefill {
            return None;
        }
        let cols = self.query.max(self.input).max(self.rank);
        let compact = (self.input + self.rank + WIDTH) * size_of::<f32>() + cols.div_ceil(32) * 36;
        if self.buffer.bytes / rows < compact {
            return None;
        }
        bytes.checked_sub(2 * rows * self.query * size_of::<f32>())
    }
}

impl PackedMatvec {
    #[cfg(feature = "cuda")]
    // Tensor Core prefill uses a different reduction. Never select it for
    // verification or for host inputs that use the ordinary Q8_1 dot product.
    pub(crate) fn projection_window(
        &self,
        layer: usize,
        tokens: usize,
        allow_tensor: bool,
    ) -> Option<usize> {
        let pair = self.attention.as_ref()?.pair.as_ref()?;
        if pair.tensor_prefill
            && allow_tensor
            && tokens >= 8
            && self.supports_projection_batch(layer, tokens)
        {
            return Some(tokens);
        }
        let n = tokens.min(pair.exact_capacity());
        (n >= 3 && self.supports_projection_batch(layer, n)).then_some(n)
    }

    pub(crate) fn supports_projection_batch(&self, layer: usize, tokens: usize) -> bool {
        let Some(state) = &self.attention else {
            return false;
        };
        let Some(pair) = &state.pair else {
            return false;
        };
        let Some(layer) = state.layers.get(layer) else {
            return false;
        };
        let q = layer.query;
        let o = layer.output;
        let shape = state.options;
        let matrices = [q.q_a, q.kv, q.q_b, o.grouped, o.dense];
        #[cfg(feature = "hip")]
        let supported = tokens > 0
            && tokens <= pair.capacity
            && matrices.iter().all(|m| {
                matches!(m.kind, TensorType::Q8_0 | TensorType::Q6K | TensorType::Q5K)
                    && m.rows.is_multiple_of(64)
            })
            && o.grouped.rows.is_multiple_of(64 * o.groups);
        #[cfg(feature = "cuda")]
        let supported = if (1..=pair.exact_capacity()).contains(&tokens) {
            matrices
                .iter()
                .all(|m| matches!(m.kind, TensorType::Q8_0 | TensorType::Q6K))
                || (matrices
                    .iter()
                    .all(|m| m.kind == TensorType::Q5K && m.rows.is_multiple_of(4))
                    && o.grouped.rows.is_multiple_of(4 * o.groups))
        } else if self.k_tensor_prefill
            && tokens > 32
            && tokens.is_multiple_of(32)
            && matches!(q.q_a.kind, TensorType::Q5K | TensorType::Q6K)
            && matrices.iter().all(|m| m.kind == q.q_a.kind)
        {
            self.prefill.as_ref().is_some_and(|b| {
                let block_size = if q.q_a.kind == TensorType::Q6K {
                    210
                } else {
                    176
                };
                let max_weights = matrices
                    .iter()
                    .map(|m| m.bytes / block_size * 256)
                    .max()
                    .unwrap();
                pair.projection_space(b.contributions.bytes, tokens)
                    .is_some_and(|bytes| {
                        let width = pair.query.max(pair.input).max(pair.rank);
                        bytes >= (max_weights + tokens * width) * 2
                    })
            })
        } else {
            pair.tensor_prefill
                && tokens <= pair.capacity
                && tokens >= 8
                && matrices
                    .iter()
                    .all(|m| m.kind == TensorType::Q8_0 && m.rows.is_multiple_of(64))
                && o.grouped.rows.is_multiple_of(64 * o.groups)
        };
        supported
            && q.rank == pair.rank
            && self.query_q8_input.is_some()
            && self.q8_attention_output
            && [shape.input, q.rank, o.columns, o.grouped.rows]
                .iter()
                .all(|n| n.is_multiple_of(32))
    }

    #[cfg(feature = "cuda")]
    fn projection_workspace(&self, rows: usize) -> io::Result<(&Buffer, usize)> {
        let temp = &self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("missing attention workspace"))?
            .contributions;
        let space = self
            .attention_pair_scratch()?
            .projection_space(temp.bytes, rows)
            .ok_or_else(|| io::Error::other("insufficient attention workspace"))?;
        Ok((temp, space))
    }

    pub(crate) fn supports_engram_batch(kind: TensorType) -> bool {
        matches!(kind, TensorType::Q8_0 | TensorType::Q6K)
            || (cfg!(feature = "hip") && kind == TensorType::Q5K)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn can_project_engram(
        &self,
        kind: TensorType,
        rows: usize,
        columns: usize,
        n: usize,
    ) -> bool {
        self.k_tensor_prefill
            && kind == TensorType::Q6K
            && self.attention_pair_scratch().is_ok_and(|s| s.capacity >= n)
            && self
                .prefill
                .as_ref()
                .is_some_and(|s| s.contributions.bytes >= 2 * (rows + n) * columns)
    }

    // Before the attention projections start, reuse their scratch to
    // unpack groups of table rows and apply one shared projection.
    pub(crate) fn project_gathered_batch<const N: usize>(
        &mut self,
        model: &Gguf,
        table: &str,
        indices: &[[u64; N]],
        projection: &str,
        output: &mut [f32],
    ) -> io::Result<()> {
        let dst = self.gathered_projection(model, table, indices, projection, output.len())?;
        self.download_bytes(dst, output.as_mut_ptr().cast(), size_of_val(output))
    }

    // The result lives in the attention pair workspace until its next use.
    pub(in crate::packed_gpu) fn gathered_projection<const N: usize>(
        &mut self,
        model: &Gguf,
        table: &str,
        indices: &[[u64; N]],
        projection: &str,
        output_len: usize,
    ) -> io::Result<*mut c_void> {
        use crate::packed_gpu::matrix_bytes;
        let n = indices.len();
        let tensor = model.tensor(table)?;
        let matrix = model.tensor(projection)?;
        let width = usize::try_from(tensor.dimensions[0]).map_err(io::Error::other)?;
        let columns = width
            .checked_mul(N)
            .ok_or_else(|| io::Error::other("gather width overflow"))?;
        let scratch = self.attention_pair_scratch()?;
        // Short CUDA verification windows use the same warp reduction as
        // individual projections. Larger tiles still require eight rows.
        let short = cfg!(feature = "cuda") && n <= crate::packed_gpu::MAX_OUTPUT_WINDOW;
        if n == 0
            || n > scratch.capacity
            || (!short && !n.is_multiple_of(8))
            || !output_len.is_multiple_of(n)
            || !columns.is_multiple_of(256)
            || !Self::supports_engram_batch(matrix.kind)
            || self.dense_q8_input_for(matrix.kind).is_none()
        {
            return Err(io::Error::other("invalid gathered batch"));
        }
        let rows = output_len / n;
        let bytes = matrix_bytes(matrix, columns, rows)?;
        let packed_bytes = matrix_bytes(tensor, width, indices.as_flattened().len())?;
        let elements = u32::try_from(
            columns
                .checked_mul(n)
                .ok_or_else(|| io::Error::other("batch size overflow"))?,
        )
        .map_err(io::Error::other)?;
        let input_bytes = elements as usize * size_of::<f32>();
        scratch.buffer.require(
            "gathered projection",
            input_bytes + (output_len * size_of::<f32>()).max(packed_bytes),
        )?;
        scratch
            .q8
            .require("gathered Q8 inputs", elements as usize / 32 * 36)?;
        let input = scratch.buffer.address;
        let dst = scratch.buffer.at(input_bytes);
        let packed = scratch.q8.address;
        let weights = self.weight_address(model, projection, 0, bytes, matrix.row_bytes, false)?;
        self.gather_input(model, table, indices.as_flattened(), dst, input)?;
        self.launch("pack gathered Q8 batch", |_| unsafe {
            ds_gpu_pack_dense_q8(input, packed, elements)
        })?;
        self.tensor_project(
            ResidentProjection {
                kind: matrix.kind,
                weights,
                bytes,
                rows,
            },
            packed,
            dst,
            columns,
            1,
            n,
        )?;
        Ok(dst)
    }

    pub(in crate::packed_gpu) fn tensor_project(
        &mut self,
        matrix: ResidentProjection,
        packed: *const c_void,
        output: *mut c_void,
        columns: usize,
        groups: usize,
        tokens: usize,
    ) -> io::Result<()> {
        #[cfg(feature = "hip")]
        self.launch("HIP batched projection", |gpu| unsafe {
            ds_gpu_hip_batch_q8(
                matrix.kind as u32,
                matrix.weights,
                packed,
                output,
                (matrix.rows / groups) as u32,
                columns as u32,
                groups as u32,
                tokens as u32,
                gpu.wmma_dense,
            )
        })?;
        #[cfg(feature = "cuda")]
        // DSpark can project output rows even without paired attention scratch.
        let window = tokens <= crate::packed_gpu::MAX_OUTPUT_WINDOW
            || tokens <= self.attention_pair_scratch()?.exact_capacity();
        #[cfg(feature = "cuda")]
        if tokens > 32 && matrix.kind == TensorType::Q6K && self.k_tensor_prefill {
            let split = self.split_in_place(matrix);
            let (temp, bytes) = self.projection_workspace(tokens)?;
            let ptr = temp.address;
            self.launch("wide Q6_K attention", |_| unsafe {
                ds_cuda_prefill_projection(
                    TensorType::Q6K as u32,
                    matrix.weights,
                    packed,
                    output,
                    (matrix.rows / groups) as u32,
                    columns as u32,
                    groups as u32,
                    tokens as u32,
                    split,
                    ptr,
                    bytes,
                )
            })?;
        } else if window {
            if !self.compact_attention(
                matrix,
                packed,
                [output, std::ptr::null_mut()],
                columns,
                groups,
                tokens,
            )? {
                self.launch("project attention window with shared weights", |_| unsafe {
                    ds_gpu_window_q8(
                        matrix.kind as u32,
                        matrix.weights,
                        packed,
                        output,
                        (matrix.rows / groups) as u32,
                        columns as u32,
                        groups as u32,
                        tokens as u32,
                    )
                })?;
            }
        } else {
            self.launch("Q8 Tensor Core projection", |_| unsafe {
                ds_gpu_tensor_q8(
                    matrix.weights,
                    packed,
                    output,
                    (matrix.rows / groups) as u32,
                    columns as u32,
                    groups as u32,
                    tokens as u32,
                )
            })?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 1;
            profile.stats.resident_weight_bytes += matrix.bytes;
            profile.stats.dense_q8_projections += tokens as u64;
            #[cfg(feature = "cuda")]
            {
                profile.stats.tensor_q8_calls += u64::from(!window);
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    pub(crate) fn attend_host_batch(
        &mut self,
        steps: &[AttentionStep<'_>],
        inputs: &[f32],
        outputs: &mut [f32],
        epsilon: f32,
    ) -> io::Result<()> {
        let scratch = self.attention_pair_scratch()?;
        if inputs.len() != steps.len() * scratch.input
            || outputs.len() != inputs.len()
            || steps.len() > scratch.capacity
        {
            return Err(io::Error::other("invalid host attention batch"));
        }
        let src = scratch.buffer.address;
        self.upload_activation(src, inputs)?;
        let output = self.attention_batch(steps, src, epsilon)?;
        self.download_bytes(output, outputs.as_mut_ptr().cast(), size_of_val(outputs))
    }

    pub(crate) fn attend_ordered_batch(
        &mut self,
        first: usize,
        steps: &[AttentionStep<'_>],
        part: usize,
        epsilon: f32,
        strength: f32,
    ) -> io::Result<()> {
        if steps.len() > self.residual_rows().saturating_sub(first) {
            return Err(io::Error::other("invalid ordered batch"));
        }
        let output = self.attention_batch(steps, self.residual_hidden(first), epsilon)?;
        self.remove_residual_directions(output, steps.len(), self.residual_width(), strength)?;
        self.expand_residual_rows(first, steps.len(), part, output, true)
    }

    pub(crate) fn attend_residual_batch(
        &mut self,
        steps: &[AttentionStep<'_>],
        first: usize,
        part: usize,
        epsilon: f32,
        strength: f32,
    ) -> io::Result<()> {
        let n = steps.len();
        if n > self.residual_rows().saturating_sub(first)
            || self.residual_width() != self.attention_pair_scratch()?.input
        {
            return Err(io::Error::other("invalid attention residual batch"));
        }
        let output = self.run_attention_batch(
            steps,
            self.residual_hidden(first),
            epsilon,
            BatchMode::Residual,
        )?;
        self.remove_residual_directions(output, n, self.residual_width(), strength)?;
        self.expand_residual(first, n, part, output)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn attend_host_window(
        &mut self,
        steps: &[AttentionStep<'_>],
        inputs: &mut [f32],
        epsilon: f32,
    ) -> io::Result<()> {
        if !(3..=self.attention_pair_scratch()?.exact_capacity()).contains(&steps.len())
            || inputs.len() != steps.len() * self.attention_pair_scratch()?.input
        {
            return Err(io::Error::other("invalid attention input window"));
        }
        let src = self.attention_pair_scratch()?.buffer.address;
        self.upload_activation(src, inputs)?;
        let output = self.attention_batch(steps, src, epsilon)?;
        self.download_bytes(output, inputs.as_mut_ptr().cast(), size_of_val(inputs))
    }

    fn score_query_batch(
        &mut self,
        work: AttentionRun,
        steps: &[AttentionStep<'_>],
        _projection_rows: usize,
        queries: *const c_void,
        output: *mut c_void,
    ) -> io::Result<bool> {
        let shape = work.shape;
        if steps.len() < 2
            || steps.len() > MAX_KV_STORE_ROWS
            || shape.input < WIDTH
            || shape.rows <= MAX_DIRECT
            || shape.local_window > LOCAL_ROWS - RING
            || !shape.heads.is_multiple_of(16)
            || work.tile_partials.is_null()
        {
            return Ok(false);
        }
        // The expert phase starts after attention on the same stream. Reuse
        // its idle scratch for independent partials without increasing VRAM.
        let Some(_batch) = self.prefill.as_ref() else {
            return Ok(false);
        };
        let required =
            unsafe { ds_gpu_tiled_attention_bytes(shape.heads as u32, LOCAL_ROWS as u32) };
        #[cfg(feature = "hip")]
        let (scratch, bytes) = (_batch.up.address, _batch.up.bytes);
        #[cfg(feature = "cuda")]
        let (scratch, bytes) = {
            // A score tile only sees a subset of the projection's queries.
            let (temp, space) = self.projection_workspace(_projection_rows)?;
            (temp.address, space)
        };
        if required == 0 || bytes / steps.len() < required {
            return Ok(false);
        }
        let mut windows = [QueryWindow::default(); MAX_KV_STORE_ROWS];
        for (window, step) in windows.iter_mut().zip(steps) {
            let end = step.position + 1;
            let rows = end.min(shape.local_window);
            *window = QueryWindow {
                forward: step.forward.as_ptr().cast(),
                inverse: step.inverse.as_ptr().cast(),
                device: if step.device_selected {
                    self.index_row(step.position)?.cast()
                } else {
                    std::ptr::null()
                },
                selected: if step.device_selected || step.compressed_rows == 0 {
                    std::ptr::null()
                } else {
                    step.selection()?
                },
                start: ((end - rows) % RING) as u32,
                rows: rows as u32,
                compressed: step.compressed_rows.min(TOP) as u32,
            };
        }
        let sinks = work.norm.cast::<f32>().wrapping_add(WIDTH);
        self.launch("compute and merge batched attention tiles", |gpu| unsafe {
            ds_gpu_attention_queries(
                output,
                queries,
                work.local[1],
                work.compressed[1],
                sinks.cast(),
                scratch,
                bytes,
                shape.heads as u32,
                windows.as_ptr(),
                steps.len() as u32,
                (WIDTH as f32).sqrt(),
                gpu.wmma_scores || (cfg!(feature = "cuda") && gpu.k_tensor_prefill),
                #[cfg(feature = "hip")]
                gpu.aql_pair(),
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.device_attention_calls += steps.len() as u64;
            profile.stats.tiled_attention_calls += steps.len() as u64;
            profile.stats.kernel_calls += 1;
        }
        Ok(true)
    }

    fn project_query_kv(
        &mut self,
        q: QueryProjection,
        packed: *const c_void,
        [low, kv]: [*mut c_void; 2],
        input: usize,
        n: usize,
    ) -> io::Result<()> {
        // CUDA's separate 3- and 4-row kernels run faster on GB10.
        let joint = if cfg!(feature = "hip") {
            // The joint kernel only handles Q8_0 and Q6_K. Project Q5_K
            // matrices separately using the same packed activations.
            (2..=6).contains(&n) && q.q_a.kind != TensorType::Q5K && q.kv.kind != TensorType::Q5K
        } else {
            matches!(n, 2 | 5 | 6)
        };
        if joint && (input, q.q_a.rows, q.kv.rows) == (5120, 1280, 512) {
            self.launch("project query and KV window", |_| unsafe {
                ds_gpu_query_kv(
                    packed,
                    q.q_a.kind as u32,
                    q.kv.kind as u32,
                    q.q_a.weights,
                    q.kv.weights,
                    low,
                    kv,
                    q.q_a.rows as u32,
                    q.kv.rows as u32,
                    input as u32,
                    n as u32,
                )
            })?;
            if let Some(profile) = &mut self.profile {
                profile.stats.resident_weight_calls += 2;
                profile.stats.resident_weight_bytes += q.q_a.bytes + q.kv.bytes;
                profile.stats.dense_q8_projections += 2 * n as u64;
            }
            return Ok(());
        }
        self.tensor_project(q.q_a, packed, low, input, 1, n)?;
        self.tensor_project(q.kv, packed, kv, input, 1, n)
    }

    fn attention_batch(
        &mut self,
        steps: &[AttentionStep<'_>],
        src: *const c_void,
        epsilon: f32,
    ) -> io::Result<*mut c_void> {
        self.run_attention_batch(steps, src, epsilon, BatchMode::Full)
    }

    /// Populate both KV banks without materializing unused attention outputs.
    pub(crate) fn store_ordered_kv(
        &mut self,
        first: usize,
        steps: &[AttentionStep<'_>],
        epsilon: f32,
    ) -> io::Result<()> {
        if steps.len() > self.residual_rows().saturating_sub(first) {
            return Err(io::Error::other("invalid ordered KV batch"));
        }
        self.run_attention_batch(
            steps,
            self.residual_hidden(first),
            epsilon,
            BatchMode::KvOnly,
        )?;
        Ok(())
    }

    fn run_attention_batch(
        &mut self,
        steps: &[AttentionStep<'_>],
        src: *const c_void,
        epsilon: f32,
        mode: BatchMode,
    ) -> io::Result<*mut c_void> {
        let kv_only = matches!(mode, BatchMode::KvOnly);
        let residual_window = matches!(mode, BatchMode::Residual);
        let n = steps.len();
        let first = steps
            .first()
            .ok_or_else(|| io::Error::other("empty attention batch"))?;
        let work = self.attention_run(first)?;
        if !self.supports_projection_batch(first.layer, n) {
            return Err(io::Error::other("unsupported attention batch"));
        }
        for (i, step) in steps.iter().enumerate().skip(1) {
            if step.layer != first.layer || step.position != first.position + i {
                return Err(io::Error::other("invalid attention batch order"));
            }
            self.attention_run(step)?;
        }
        let q = work.layer.query;
        let o = work.layer.output;
        let scratch = self.attention_pair_scratch()?;
        let mut offset = 0;
        let mut take = |width| {
            let ptr = scratch.buffer.at(offset * size_of::<f32>());
            offset += n * width;
            ptr
        };
        let input = work.shape.input;
        let query = work.shape.heads * WIDTH;
        let output = take(input);
        let low = take(q.rank);
        let kv = take(WIDTH);
        let mut standard = || (take(query), take(query), scratch.q8.address);
        #[cfg(feature = "hip")]
        let (queries, attended, packed) = standard();
        #[cfg(feature = "cuda")]
        let (queries, attended, packed) = if n > scratch.capacity {
            let (temp, space) = self.projection_workspace(n)?;
            let packed = scratch
                .buffer
                .at(n * (input + q.rank + WIDTH) * size_of::<f32>());
            (
                temp.at(space),
                temp.at(space + n * query * size_of::<f32>()),
                packed,
            )
        } else {
            standard()
        };
        let row = |ptr: *mut c_void, i: usize, width: usize| {
            ptr.wrapping_add(i * width * size_of::<f32>())
        };
        let pack = |gpu: &mut Self, src: *const c_void, width: usize| {
            gpu.launch("pack Q8 projection batch", |_| unsafe {
                ds_gpu_pack_dense_q8(src, packed, (n * width) as u32)
            })
        };
        #[cfg(feature = "cuda")]
        let float_q5 = q.q_a.kind == TensorType::Q5K;
        #[cfg(feature = "hip")]
        let float_q5 = false;
        #[cfg(feature = "cuda")]
        let use_tensor = self.k_tensor_prefill;
        #[cfg(feature = "cuda")]
        let project = |gpu: &mut Self, m: ResidentProjection, x, y, cols: usize, groups: usize| {
            if n > 32 && use_tensor {
                let (temp, bytes) = gpu.projection_workspace(n)?;
                let ptr = temp.address;
                gpu.launch("wide Q5_K attention", |_| unsafe {
                    ds_cuda_prefill_projection(
                        TensorType::Q5K as u32,
                        m.weights,
                        x,
                        y,
                        (m.rows / groups) as u32,
                        cols as u32,
                        groups as u32,
                        n as u32,
                        false,
                        ptr,
                        bytes,
                    )
                })?;
            } else {
                gpu.launch("project attention window with Q5_K weights", |_| unsafe {
                    ds_gpu_window_q5_float(
                        m.weights,
                        x,
                        y,
                        (m.rows / groups) as u32,
                        cols as u32,
                        groups as u32,
                        n as u32,
                        use_tensor,
                    )
                })?;
            }
            if let Some(profile) = &mut gpu.profile {
                profile.stats.resident_weight_calls += 1;
                profile.stats.resident_weight_bytes += m.bytes;
            }
            Ok::<_, io::Error>(())
        };
        if !float_q5 {
            pack(self, src, input)?;
        }
        if kv_only && input < WIDTH {
            return Err(io::Error::other("KV batch scratch too small"));
        }
        // Small windows may share a query/KV kernel. Keep the same KV rounding.
        if float_q5 {
            #[cfg(feature = "cuda")]
            {
                if !kv_only {
                    project(self, q.q_a, src, low, input, 1)?;
                }
                project(self, q.kv, src, kv, input, 1)?;
            }
        } else if kv_only && n > 6 {
            self.tensor_project(q.kv, packed, kv, input, 1, n)?;
        } else {
            self.project_query_kv(q, packed, [low, kv], input, n)?;
        }
        // Prewriting local rows is safe if even the earliest visible row
        // for the first query survives through the last write in a group.
        let group = if work.shape.rows > MAX_DIRECT {
            RING.saturating_sub(work.shape.local_window)
                .saturating_add(1)
                .min(MAX_KV_STORE_ROWS)
        } else {
            MAX_KV_STORE_ROWS
        };
        let short = cfg!(feature = "hip") && residual_window && (2..=5).contains(&n);
        let stored = short && work.shape.half_kv && n <= group;
        if !kv_only {
            #[cfg(feature = "hip")]
            if stored {
                let mut phases = [[[0.; 2]; ROTARY_PAIRS]; MAX_KV_STORE_ROWS];
                for (phase, step) in phases.iter_mut().zip(steps) {
                    *phase = *step.forward;
                }
                self.launch("normalize Q and store KV", |_| unsafe {
                    ds_gpu_hip_normalize_query_kv(
                        low,
                        q.norm,
                        q.rank as u32,
                        packed,
                        work.local[0],
                        work.local[1],
                        kv,
                        work.shape.rows as u32,
                        first.position as u32,
                        n as u32,
                        phases.as_ptr().cast(),
                        work.norm,
                        epsilon,
                    )
                })?;
                if let Some(profile) = &mut self.profile {
                    profile.stats.attention_rounding.local_kv_fp16_rows += n as u64;
                }
            }
            if float_q5 {
                #[cfg(feature = "cuda")]
                {
                    self.launch("normalize FP32 query batch", |_| unsafe {
                        ds_gpu_index_rms(low, q.norm, q.rank as u32, epsilon, n as u32)
                    })?;
                    project(self, q.q_b, low, queries, q.rank, 1)?;
                }
            } else if !stored {
                self.launch("normalize and pack Q8 query batch", |_| unsafe {
                    ds_gpu_rms_pack_batch(low, q.norm, q.rank as u32, epsilon, packed, n as u32)
                })?;
            }
            if !float_q5 {
                self.tensor_project(q.q_b, packed, queries, q.rank, 1, n)?;
            }
        }
        // Compressed rows never wrap. Each query still sees only the prefix
        // bounded by its own compressed_rows and selected indices.
        if input >= WIDTH {
            let mut rows = Vec::new();
            let mut start = None;
            for step in steps {
                if let Some(extra) = step.new_compressed {
                    if extra.len() != WIDTH
                        || step.compressed_rows == 0
                        || work.compressed[1].is_null()
                    {
                        return Err(io::Error::other("invalid compressed GPU attention row"));
                    }
                    let index = step.compressed_rows - 1;
                    if *start.get_or_insert(index) + rows.len() / WIDTH != index {
                        return Err(io::Error::other("nonconsecutive compressed rows"));
                    }
                    rows.extend_from_slice(extra);
                }
            }
            if let Some(first) = start {
                self.write_compressed(work, first, &rows, output)?;
            }
        }
        // Smaller prefill buffers can fit the original eight queries but
        // not sixteen. Keep tiled scoring instead of falling back to serial.
        #[cfg(feature = "hip")]
        let group = if group > 8
            && self.prefill.as_ref().is_some_and(|batch| {
                let bytes = unsafe {
                    ds_gpu_tiled_attention_bytes(work.shape.heads as u32, LOCAL_ROWS as u32)
                };
                batch.up.bytes / group < bytes
            }) {
            8
        } else {
            group
        };
        for (batch, chunk) in steps.chunks(group).enumerate() {
            let base = batch * group;
            if !stored {
                let mut phases = [[[0.; 2]; ROTARY_PAIRS]; MAX_KV_STORE_ROWS];
                for (phase, step) in phases.iter_mut().zip(chunk) {
                    *phase = *step.forward;
                }
                self.store_local_batch(
                    work,
                    chunk[0].position,
                    &phases[..chunk.len()],
                    row(kv, base, WIDTH),
                    epsilon,
                )?;
            }
            if kv_only {
                continue;
            }
            if self.score_query_batch(
                work,
                chunk,
                n,
                row(queries, base, query),
                row(attended, base, query),
            )? {
                continue;
            }
            for (j, step) in chunk.iter().enumerate() {
                if input < WIDTH {
                    self.store_compressed(work, step, output)?;
                }
                let end = step.position + 1;
                self.score_attention(
                    work,
                    step,
                    row(queries, base + j, query),
                    row(attended, base + j, query),
                    end.saturating_sub(work.shape.local_window)..end,
                )?;
            }
        }
        if kv_only {
            return Ok(output);
        }
        // Queries are dead. Use that allocation for the narrower output of projection A.
        #[cfg(feature = "cuda")]
        if float_q5 {
            project(self, o.grouped, attended, queries, o.columns, o.groups)?;
            project(self, o.dense, queries, output, o.grouped.rows, 1)?;
            return Ok(output);
        }
        pack(self, attended, query)?;
        // O_A still reads packed for every group. Keep the new Q8 blocks
        // in the dead query buffer until O_B consumes them.
        let direct = short
            && (o.grouped.rows / o.groups).is_multiple_of(32)
            && o.columns.is_multiple_of(256)
            && o.grouped.rows <= query;
        #[cfg(feature = "hip")]
        if direct {
            self.launch("project O_A directly to Q8", |_| unsafe {
                ds_gpu_hip_project_pack_q8(
                    o.grouped.kind as u32,
                    o.grouped.weights,
                    packed,
                    queries,
                    (o.grouped.rows / o.groups) as u32,
                    o.columns as u32,
                    o.groups as u32,
                    n as u32,
                )
            })?;
        }
        let dense_input = if direct {
            queries
        } else {
            self.tensor_project(o.grouped, packed, queries, o.columns, o.groups, n)?;
            pack(self, queries, o.grouped.rows)?;
            packed
        };
        self.tensor_project(o.dense, dense_input, output, o.grouped.rows, 1, n)?;
        if let Some(profile) = &mut self.profile {
            let rounded = &mut profile.stats.attention_rounding;
            rounded.q_a_kv_q8_1_pairs += n as u64;
            rounded.q_b_q8_1 += n as u64;
            rounded.output_a_q8_1 += n as u64;
            rounded.output_b_q8_1 += n as u64;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed_gpu::{check, ds_gpu_download, ds_gpu_upload};

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GB10"]
    fn wide_grouped_projection_reuses_weights_without_changing_gemm_windows() -> io::Result<()> {
        const COLS: usize = 256;
        const ROWS: usize = 64;
        const GROUPS: usize = 3;
        let stride = COLS * GROUPS;
        let out = ROWS * GROUPS;
        let mut data = (0..out * 176)
            .map(|i| (i * 29 + i / 7) as u8)
            .collect::<Vec<_>>();
        for block in data.chunks_exact_mut(176) {
            block[..4].copy_from_slice(&[11, 0x2b, 37, 0x24]);
        }
        let w = upload(&data)?;
        let input = (0..1024 * stride)
            .flat_map(|i| ((i % 997) as f32 * 0.002 - 1.).to_le_bytes())
            .collect::<Vec<_>>();
        let x = upload(&input)?;
        let scratch = Buffer::new(2 * (out * COLS + 1024 * stride))?;
        let project = |n: usize, window: usize| -> io::Result<Vec<u32>> {
            let y = Buffer::new(4 * n * out)?;
            for first in (0..n).step_by(window) {
                check("grouped Q5_K prefill", unsafe {
                    ds_cuda_prefill_projection(
                        TensorType::Q5K as u32,
                        w.address,
                        x.at(first * stride * 4),
                        y.at(first * out * 4),
                        ROWS as u32,
                        COLS as u32,
                        GROUPS as u32,
                        window.min(n - first) as u32,
                        false,
                        scratch.address,
                        scratch.bytes,
                    )
                })?;
            }
            let mut bits = vec![0u32; n * out];
            check("download grouped windows", unsafe {
                ds_gpu_download(bits.as_mut_ptr().cast(), y.address, bits.len() * 4)
            })?;
            Ok(bits)
        };
        for n in [544, 992, 1024] {
            assert!(
                project(n, n)? == project(n, 512)?,
                "different projection at {n}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn extended_projection_reserves_both_query_arrays_before_using_moe_scratch() {
        let buffer = |bytes| Buffer {
            address: std::ptr::null_mut(),
            bytes,
        };
        let mut pair = PairScratch {
            tensor_prefill: false,
            capacity: 512,
            buffer: buffer(512 * (5120 + 1280 + WIDTH + 65536) * 4),
            q8: buffer(512 * 1024 * 36),
            rank: 1280,
            query: 32768,
            input: 5120,
        };
        let bytes = 560 << 20;
        assert_eq!(pair.projection_space(bytes, 512), Some(bytes));
        assert_eq!(pair.projection_space(bytes, 544), Some(bytes - (136 << 20)));
        assert_eq!(
            pair.projection_space(bytes, 1024),
            Some(bytes - (256 << 20))
        );
        assert_eq!(pair.projection_space((256 << 20) - 1, 1024), None);
        assert_eq!(pair.projection_space(bytes, 1056), None);
        pair.tensor_prefill = true;
        assert_eq!(pair.projection_space(bytes, 1024), None);
        pair.tensor_prefill = false;
        pair.buffer.bytes = 1024 * (4 * (5120 + 1280 + WIDTH) + 1024 * 36) - 1;
        assert_eq!(pair.projection_space(bytes, 1024), None);
    }

    #[test]
    #[ignore = "requires GPU"]
    fn batched_tiles_match_each_causal_window() -> io::Result<()> {
        #[cfg(feature = "cuda")]
        for heads in [4, 8, 12, 20] {
            check_batched_tiles(heads)?;
        }
        #[cfg(feature = "cuda")]
        check_tile_windows(64, [0, 1, 31, 32, 33, 63, 96, 128])?;
        #[cfg(feature = "hip")]
        check_tile_windows(64, [512; MAX_KV_STORE_ROWS])?;
        check_batched_tiles(64)?;
        check_batched_tiles(16)
    }

    fn check_batched_tiles(heads: usize) -> io::Result<()> {
        let sizes = [0, 15, 16, 17, 223, 224, 511, 512];
        check_tile_windows(heads, std::array::from_fn(|i| sizes[i % sizes.len()]))
    }

    fn check_tile_windows(heads: usize, compressed: [u32; MAX_KV_STORE_ROWS]) -> io::Result<()> {
        compare_tile_windows(heads, compressed, false)
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires gfx1201"]
    fn matrix_scores_match_each_causal_window() -> io::Result<()> {
        compare_tile_windows(64, [512; MAX_KV_STORE_ROWS], true)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GB10"]
    fn tensor_scores_match_causal_and_padded_windows() -> io::Result<()> {
        compare_tile_windows(64, [512; MAX_KV_STORE_ROWS], true)?;
        compare_tile_windows(64, [0, 1, 31, 32, 33, 63, 96, 129], true)
    }

    fn compare_tile_windows(
        heads: usize,
        compressed: [u32; MAX_KV_STORE_ROWS],
        matrix_scores: bool,
    ) -> io::Result<()> {
        const B: usize = MAX_KV_STORE_ROWS;
        let n = heads * WIDTH;
        let mut gpu = PackedMatvec::new(4, B * n, B * n)?;
        let kv = KvBanks::reserve(LOCAL_ROWS, 2, true, false)?;
        let values = kv.bank(0)[1];
        let extra = kv.bank(1)[1];
        let mut data: Vec<u16> = (0..LOCAL_ROWS * WIDTH)
            .map(|i| 0x2400 + ((i * 107 + i / WIDTH * 93) % 5001) as u16)
            .collect();
        check("upload KV test", unsafe {
            ds_gpu_upload(values, data.as_ptr().cast(), size_of_val(data.as_slice()))
        })?;
        // Distinguish the compressed bank from the local ring when values
        // are read a second time after the score pass.
        for (i, v) in data.iter_mut().enumerate() {
            if i % 3 != 0 {
                *v ^= 0x8000;
            }
        }
        check("upload compressed KV test", unsafe {
            ds_gpu_upload(extra, data.as_ptr().cast(), size_of_val(data.as_slice()))
        })?;
        let query: Vec<f32> = (0..B * n).map(|i| (i % 157) as f32 * 0.007 - 0.5).collect();
        gpu.upload_activation(gpu.input.address, &query)?;
        let scratch = Buffer::new(
            B * unsafe { ds_gpu_tiled_attention_bytes(heads as u32, LOCAL_ROWS as u32) },
        )?;
        let phases = std::array::from_fn::<_, B, _>(|i| [[i as f32 * 0.05, 1.0]; ROTARY_PAIRS]);
        let ids: Vec<u32> = (0..TOP + B).map(|i| ((i * 307 + 7) % TOP) as u32).collect();
        let mut windows = [QueryWindow::default(); B];
        let root = (WIDTH as f32).sqrt();
        for (i, w) in windows.iter_mut().enumerate() {
            *w = QueryWindow {
                forward: phases[i].as_ptr().cast(),
                inverse: phases[B - 1 - i].as_ptr().cast(),
                device: std::ptr::null(),
                selected: if i < 4 {
                    std::ptr::null()
                } else {
                    ids[i..].as_ptr()
                },
                start: ((RING - 3 + i) % RING) as u32,
                rows: 128,
                compressed: compressed[i],
            };
            check("score single window", unsafe {
                ds_gpu_attention_tiled(
                    gpu.output.at(i * n * 4),
                    gpu.input.at(i * n * 4),
                    values.wrapping_add(w.start as usize * WIDTH * 2),
                    extra,
                    gpu.input.address,
                    scratch.address,
                    heads as u32,
                    w.rows,
                    w.compressed,
                    w.forward,
                    w.inverse,
                    root,
                    w.selected,
                    false,
                    false,
                )
            })?;
        }
        let mut expected = vec![0u32; B * n];
        gpu.download_bytes(gpu.output.address, expected.as_mut_ptr().cast(), B * n * 4)?;
        #[cfg(feature = "hip")]
        gpu.enable_aql_pairs()?;
        for count in [2, 5, B / 2, B] {
            gpu.upload_activation(gpu.output.address, &query)?;
            check("score query windows", unsafe {
                ds_gpu_attention_queries(
                    gpu.output.address,
                    gpu.input.address,
                    values,
                    extra,
                    gpu.input.address,
                    scratch.address,
                    scratch.bytes,
                    heads as u32,
                    windows.as_ptr(),
                    count as u32,
                    root,
                    matrix_scores,
                    #[cfg(feature = "hip")]
                    gpu.aql_pair(),
                )
            })?;
            let mut got = vec![0u32; count * n];
            gpu.download_bytes(gpu.output.address, got.as_mut_ptr().cast(), count * n * 4)?;
            if matrix_scores && matches!(count, 8 | 16) {
                for (&a, &b) in got.iter().zip(&expected) {
                    let error = (f32::from_bits(a) - f32::from_bits(b)).abs();
                    let tolerance = if cfg!(feature = "cuda") { 1e-4 } else { 1e-5 };
                    assert!(error < tolerance, "{count} positions: {error}");
                }
                continue;
            }
            assert!(
                got == expected[..count * n],
                "different batch of {count} queries"
            );
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires GPU"]
    fn q5_q6_short_windows_keep_scalar_reduction_order() -> io::Result<()> {
        for (rows, columns, kind, bytes) in [
            (32768usize, 1280usize, TensorType::Q5K, 176),
            (5120, 8192, TensorType::Q5K, 176),
            (32768, 1280, TensorType::Q6K, 210),
            (5120, 8192, TensorType::Q6K, 210),
        ] {
            let mut data = vec![0u8; rows * (columns / 256) * bytes];
            for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
                for (j, v) in b.iter_mut().enumerate() {
                    *v = (i * 47 + j * 113) as u8;
                }
                if kind == TensorType::Q5K {
                    b[..4].copy_from_slice(&[11, 0x2b, 37, 0x24]);
                } else {
                    b[208..].copy_from_slice(&[11, 0x2b]);
                }
            }
            let weights = upload(&data)?;
            let stride = columns / 32 * 36;
            let mut packed = vec![0u8; 6 * stride];
            for (i, b) in packed.chunks_exact_mut(36).enumerate() {
                b[..2].copy_from_slice(&(0x2900u16 + (i % 512) as u16).to_le_bytes());
                for (j, v) in b[4..].iter_mut().enumerate() {
                    *v = (i * 19 + j * 59) as u8;
                }
            }
            let input = upload(&packed)?;
            let out = Buffer::new(rows * 6 * 4)?;
            let project = |first: usize, n: usize| -> io::Result<Vec<u32>> {
                check("short projection", unsafe {
                    ds_gpu_hip_batch_q8(
                        kind as u32,
                        weights.address,
                        input.at(first * stride),
                        out.address,
                        rows as u32,
                        columns as u32,
                        1,
                        n as u32,
                        true,
                    )
                })?;
                let mut bits = vec![0u32; rows * n];
                check("read short projection", unsafe {
                    ds_gpu_download(bits.as_mut_ptr().cast(), out.address, bits.len() * 4)
                })?;
                Ok(bits)
            };
            let mut reference = Vec::new();
            for first in 0..6 {
                reference.extend(project(first, 1)?);
            }
            for n in 2..=6 {
                assert!(
                    project(0, n)? == reference[..n * rows],
                    "{kind:?}, {rows} rows, {n} positions"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires GPU"]
    fn q5_projection_matches_scalar_weights() -> io::Result<()> {
        const N: usize = 256;
        const ROWS: usize = 32;
        const GROUPS: usize = 2;
        let mut data: Vec<u8> = (0..176 * ROWS * GROUPS)
            .map(|i| (i * 71 + i / 13) as u8)
            .collect();
        for b in data.chunks_exact_mut(176) {
            b[..4].copy_from_slice(&[0, 0x38, 0, 0x34]);
        }
        let weights = upload(&data)?;
        let mut x = vec![0u8; N * GROUPS * 8 * 36];
        for i in 0..N {
            for group in 0..GROUPS {
                let pos = ((i * GROUPS + group) * 8 + i / 32) * 36;
                x[pos..pos + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                let code = if group == 0 { 1i8 } else { -3 };
                x[pos + 2..pos + 4].copy_from_slice(&i16::from(code).to_le_bytes());
                x[pos + 4 + i % 32] = code as u8;
            }
        }
        let input = upload(&x)?;
        let out = Buffer::new(ROWS * GROUPS * N * 4)?;
        for n in [2, 5, 16, 32, 64, 128, N] {
            check("Q5_K test projection", unsafe {
                ds_gpu_hip_batch_q8(
                    TensorType::Q5K as u32,
                    weights.address,
                    input.address,
                    out.address,
                    ROWS as u32,
                    N as u32,
                    GROUPS as u32,
                    n as u32,
                    true,
                )
            })?;
            let mut result = vec![0f32; n * GROUPS * ROWS];
            check("download Q5_K projection", unsafe {
                ds_gpu_download(result.as_mut_ptr().cast(), out.address, result.len() * 4)
            })?;
            for (row, b) in data.chunks_exact(176).enumerate() {
                for i in 0..n {
                    let g = i / 32;
                    let q = (b[48 + g / 2 * 32 + i % 32] >> (4 * (g % 2))) & 15;
                    let level = q | (((b[16 + i % 32] >> g) & 1) << 4);
                    let (s, m) = if g < 4 {
                        (b[4 + g] & 63, b[8 + g] & 63)
                    } else {
                        (
                            (b[8 + g] & 15) | ((b[g] >> 6) << 4),
                            (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4),
                        )
                    };
                    assert_eq!(
                        result[i * GROUPS * ROWS + row],
                        (f32::from(s) * f32::from(level) * 0.5 - f32::from(m) * 0.25)
                            * if row < ROWS { 1. } else { -3. }
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires the configured GPU"]
    fn q5_minimum_uses_sum_of_stored_codes() -> io::Result<()> {
        let values: Vec<_> = (0..256)
            .flat_map(|i| {
                let sign = if i / 32 % 2 == 0 { 1.0f32 } else { -1.0 };
                (sign * (i % 13 + 1) as f32).to_ne_bytes()
            })
            .collect();
        let input = upload(&values)?;
        let packed = Buffer::new(8 * 36)?;
        let mut bytes = [0u8; 8 * 36];
        check("pack dense input", unsafe {
            ds_gpu_pack_dense_q8(input.address, packed.address, 256)
        })?;
        check("read dense input", unsafe {
            ds_gpu_download(bytes.as_mut_ptr().cast(), packed.address, bytes.len())
        })?;
        for block in bytes.chunks_exact(36) {
            let total = i16::from_le_bytes([block[2], block[3]]);
            assert!(total.abs() > 255);
            assert_eq!(
                total,
                block[4..].iter().map(|&x| i16::from(x as i8)).sum::<i16>()
            );
        }
        Ok(())
    }

    fn upload(bytes: &[u8]) -> io::Result<Buffer> {
        let device = Buffer::new(bytes.len())?;
        check("upload tensor test", unsafe {
            ds_gpu_upload(device.address, bytes.as_ptr().cast(), bytes.len())
        })?;
        Ok(device)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GB10"]
    fn q5_windows_match_float_pairs_bitwise() -> io::Result<()> {
        check_q5_windows::<12, 1280>(false)?;
        check_q5_windows::<12, 8192>(false)?;
        check_q5_windows::<12, 4096>(false)?;
        check_q5_windows::<64, 1280>(true)
    }

    #[cfg(feature = "cuda")]
    fn check_q5_windows<const ROWS: usize, const COLS: usize>(tensor: bool) -> io::Result<()> {
        const GROUPS: usize = 3;
        let stride = COLS * GROUPS;
        let out = ROWS * GROUPS;
        let mut data: Vec<_> = (0..out * (COLS / 256) * 176)
            .map(|i| (i * 23 + i / 29) as u8)
            .collect();
        for (i, b) in data.chunks_exact_mut(176).enumerate() {
            b[..2].copy_from_slice(&(0x2890u16 + (i % 31) as u16).to_le_bytes());
            b[2..4].copy_from_slice(&0x2812u16.to_le_bytes());
        }
        let w = upload(&data)?;
        let input: Vec<_> = (0..32 * stride)
            .flat_map(|i| ((i % 127) as f32 * 0.012 - 0.7).to_le_bytes())
            .collect();
        let x = upload(&input)?;
        let y = Buffer::new(32 * out * 4)?;
        let read = || -> io::Result<Vec<u32>> {
            let mut bits = vec![0u32; 32 * out];
            check("download FP32 projection", unsafe {
                ds_gpu_download(bits.as_mut_ptr().cast(), y.address, bits.len() * 4)
            })?;
            Ok(bits)
        };
        for i in (0..32).step_by(2) {
            check("Q5 pair", unsafe {
                ds_gpu_projection_pair(
                    TensorType::Q5K as u32,
                    w.address,
                    x.at(i * stride * 4),
                    x.at((i + 1) * stride * 4),
                    y.at(i * out * 4),
                    y.at((i + 1) * out * 4),
                    ROWS as u32,
                    COLS as u32,
                    GROUPS as u32,
                )
            })?;
        }
        let expected = read()?;
        if tensor {
            let workspace = Buffer::new((out * COLS + 32 * stride) * 2)?;
            check("wide Q5_K projection", unsafe {
                ds_cuda_prefill_projection(
                    TensorType::Q5K as u32,
                    w.address,
                    x.address,
                    y.address,
                    ROWS as u32,
                    COLS as u32,
                    GROUPS as u32,
                    32,
                    false,
                    workspace.address,
                    workspace.bytes,
                )
            })?;
            let diff = read()?
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| (f32::from_bits(a) - f32::from_bits(b)).powi(2))
                .sum::<f32>();
            let norm = expected
                .iter()
                .map(|&x| f32::from_bits(x).powi(2))
                .sum::<f32>();
            assert!(
                diff < norm * 1e-6,
                "relative Q5_K error {}",
                (diff / norm).sqrt()
            );
        }
        for n in 1..=32 {
            let actual = upload(&vec![0; 32 * out * 4])?;
            check("Q5 window", unsafe {
                ds_gpu_window_q5_float(
                    w.address,
                    x.address,
                    actual.address,
                    ROWS as u32,
                    COLS as u32,
                    GROUPS as u32,
                    n as u32,
                    tensor,
                )
            })?;
            let mut bits = vec![0u32; 32 * out];
            check("download window", unsafe {
                ds_gpu_download(bits.as_mut_ptr().cast(), actual.address, bits.len() * 4)
            })?;
            if tensor && n == 32 {
                let mut diff = 0.;
                let mut norm = 0.;
                for (&got, &want) in bits.iter().zip(&expected) {
                    let want = f32::from_bits(want);
                    diff += (f32::from_bits(got) - want).powi(2);
                    norm += want * want;
                }
                assert!(diff < norm * 1e-6, "relative RMS {}", (diff / norm).sqrt());
            } else {
                assert_eq!(&bits[..n * out], &expected[..n * out]);
            }
            assert!(bits[n * out..].iter().all(|&x| x == 0));
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GB10"]
    fn attention_windows_match_single_projections_bitwise() -> io::Result<()> {
        check_projection_window::<17, 3, 1280>()?;
        check_projection_window::<16, 1, 1280>()?;
        check_projection_window::<16, 1, 5120>()?;
        check_projection_window::<16, 1, 8192>()?;
        check_projection_window::<16, 8, 4096>()?;
        check_projection_window::<16, 1, 2304>()
    }

    #[cfg(feature = "cuda")]
    fn check_projection_window<const ROWS: usize, const GROUPS: usize, const COLUMNS: usize>()
    -> io::Result<()> {
        use crate::packed_gpu::ds_gpu_grouped_dense_q8;
        let input_len = COLUMNS * GROUPS;
        let output_len = ROWS * GROUPS;
        let inputs: Vec<_> = (0..32 * input_len)
            .map(|i| ((i * 29 % 127) as f32 - 63.0) * 0.012)
            .collect();
        let mut gpu = PackedMatvec::new(4, inputs.len(), 32 * output_len)?;
        gpu.reserve_dense_q8_input(inputs.len())?;
        gpu.pack_dense_q8_rows(&inputs)?;
        let packed = gpu.dense_q8_input.as_ref().unwrap();
        let out = gpu.output.address;
        for (kind, elements, bytes, scale) in [
            (TensorType::Q8_0, 32, 34, 0),
            (TensorType::Q6K, 256, 210, 208),
        ] {
            let mut data: Vec<_> = (0..output_len * (COLUMNS / elements) * bytes)
                .map(|i| (i * 23 + i / 29) as u8)
                .collect();
            for (i, block) in data.chunks_exact_mut(bytes).enumerate() {
                let bits = 0x2890u16 + (i % 31) as u16;
                block[scale..scale + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let weights = upload(&data)?;
            for i in 0..32 {
                check("project one position", unsafe {
                    ds_gpu_grouped_dense_q8(
                        kind as u32,
                        weights.address,
                        packed.at(i * (input_len / 32) * 36),
                        gpu.output.at(i * output_len * 4),
                        ROWS as u32,
                        COLUMNS as u32,
                        GROUPS as u32,
                    )
                })?;
            }
            let mut expected = vec![0u32; output_len * 32];
            check("read reference projections", unsafe {
                ds_gpu_download(
                    expected.as_mut_ptr().cast(),
                    out,
                    size_of_val(expected.as_slice()),
                )
            })?;
            if kind == TensorType::Q6K {
                // Exercise the same grouped strides as the output projection,
                // including the in-place split layout used by resident experts.
                let temp = Buffer::new((data.len() / 210 * 256 + inputs.len()) * 2)?;
                let mut got = vec![0.0f32; expected.len()];
                for split in [false, true] {
                    if split {
                        unsafe extern "C" {
                            fn ds_cuda_split6(
                                w: *mut c_void,
                                temp: *mut c_void,
                                blocks: u32,
                            ) -> i32;
                        }
                        check("transform Q6_K", unsafe {
                            ds_cuda_split6(weights.address, temp.address, (data.len() / 210) as u32)
                        })?;
                    }
                    check("Q6_K prefill", unsafe {
                        ds_cuda_prefill_projection(
                            TensorType::Q6K as u32,
                            weights.address,
                            packed.address,
                            out,
                            ROWS as u32,
                            COLUMNS as u32,
                            GROUPS as u32,
                            32,
                            split,
                            temp.address,
                            temp.bytes,
                        )
                    })?;
                    check("read Q6_K prefill", unsafe {
                        ds_gpu_download(got.as_mut_ptr().cast(), out, size_of_val(got.as_slice()))
                    })?;
                    let diff = got
                        .iter()
                        .zip(&expected)
                        .map(|(&a, &b)| (a - f32::from_bits(b)).powi(2))
                        .sum::<f32>();
                    let norm = expected
                        .iter()
                        .map(|&b| f32::from_bits(b).powi(2))
                        .sum::<f32>();
                    assert!(
                        diff < norm * 1e-6,
                        "relative Q6_K error {}",
                        (diff / norm).sqrt()
                    );
                }
                // Restore the original GGUF input for the scalar-path tests.
                check("restore Q6_K", unsafe {
                    ds_gpu_upload(weights.address, data.as_ptr().cast(), data.len())
                })?;
            }
            for n in 1..=32 {
                let actual = upload(&vec![0; size_of_val(expected.as_slice())])?;
                check("project window", unsafe {
                    ds_gpu_window_q8(
                        kind as u32,
                        weights.address,
                        packed.address,
                        actual.address,
                        ROWS as u32,
                        COLUMNS as u32,
                        GROUPS as u32,
                        n as u32,
                    )
                })?;
                let mut bits = vec![0u32; output_len * 32];
                check("read projection window", unsafe {
                    ds_gpu_download(
                        bits.as_mut_ptr().cast(),
                        actual.address,
                        size_of_val(bits.as_slice()),
                    )
                })?;
                let len = n * output_len;
                assert_eq!(&bits[..len], &expected[..len], "{kind:?}, {n} rows");
                assert!(bits[len..].iter().all(|&x| x == 0));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU"]
    fn grouped_q8_batch_respects_token_and_group_boundaries() -> io::Result<()> {
        const ROWS: usize = 128;
        const GROUPS: usize = 3;
        const BLOCKS: usize = if cfg!(feature = "hip") { 8 } else { 5 };
        const TOKENS: usize = 128;
        const WIDTH: usize = GROUPS * ROWS;
        // Powers of two keep the CPU sum exact and exercise signed Q8_0 scales.
        let mut weights = vec![0u8; WIDTH * BLOCKS * 34];
        for (i, b) in weights.chunks_exact_mut(34).enumerate() {
            b[1] = if i % 3 == 0 { 0xb8 } else { 0x3c };
            for (j, x) in b[2..].iter_mut().enumerate() {
                *x = ((i * 19 + j * 7) % 251) as u8;
            }
        }
        let mut inputs = vec![0u8; TOKENS * GROUPS * BLOCKS * 36];
        for (i, b) in inputs.chunks_exact_mut(36).enumerate() {
            b[1] = if i % 5 == 0 { 0x34 } else { 0x3c };
            for (j, x) in b[4..].iter_mut().enumerate() {
                *x = ((i * 17 + j * 23) % 253) as u8;
            }
        }
        let expected = (0..TOKENS * WIDTH)
            .map(|i| {
                let mut sum = 0.0;
                for k in 0..BLOCKS {
                    let w = &weights[((i % WIDTH) * BLOCKS + k) * 34..];
                    let x = &inputs[((i / ROWS) * BLOCKS + k) * 36..];
                    let dot: i32 = (0..32)
                        .map(|j| i32::from(w[2 + j] as i8) * i32::from(x[4 + j] as i8))
                        .sum();
                    let scale = if w[1] == 0xb8 { -0.5 } else { 1.0 };
                    sum += dot as f32 * scale * if x[1] == 0x34 { 0.25 } else { 1.0 };
                }
                sum
            })
            .collect::<Vec<_>>();
        let (w, x) = (upload(&weights)?, upload(&inputs)?);
        for n in [8, 9, 16, 27, 32, 63, 64, 65, 127, 128] {
            #[cfg(feature = "hip")]
            if n % 8 != 0 {
                continue;
            }
            let bytes = (n + 1) * WIDTH * size_of::<f32>();
            let out = upload(&vec![0; bytes])?;
            check("launch grouped Tensor Core test", unsafe {
                #[cfg(feature = "hip")]
                let result = ds_gpu_hip_batch_q8(
                    8,
                    w.address,
                    x.address,
                    out.address,
                    ROWS as u32,
                    (BLOCKS * 32) as u32,
                    GROUPS as u32,
                    n as u32,
                    true,
                );
                #[cfg(feature = "cuda")]
                let result = ds_gpu_tensor_q8(
                    w.address,
                    x.address,
                    out.address,
                    ROWS as u32,
                    (BLOCKS * 32) as u32,
                    GROUPS as u32,
                    n as u32,
                );
                result
            })?;
            let mut actual = vec![0f32; (n + 1) * WIDTH];
            check("read tensor test", unsafe {
                ds_gpu_download(actual.as_mut_ptr().cast(), out.address, bytes)
            })?;
            for (i, &value) in actual[..n * WIDTH].iter().enumerate() {
                assert_eq!(value, expected[i], "token count {n}, output {i}");
            }
            assert!(actual[n * WIDTH..].iter().all(|&x| x == 0.0));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gathered_projection_matches_individual_q6k_rows() -> io::Result<()> {
        use std::io::Write;
        const N: usize = 24;
        const K: usize = N * 256;
        const OUTPUT: usize = 1024;
        const TABLE: usize = 166;
        let mut data = Vec::from(*b"GGUF");
        data.extend(3u32.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        for (name, width, rows, kind, offset) in [
            ("table", 256, TABLE, 13u32, 0),
            ("matrix", K, OUTPUT, 14, TABLE * 176),
        ] {
            data.extend((name.len() as u64).to_le_bytes());
            data.extend(name.as_bytes());
            data.extend(2u32.to_le_bytes());
            data.extend((width as u64).to_le_bytes());
            data.extend((rows as u64).to_le_bytes());
            data.extend(kind.to_le_bytes());
            data.extend((offset as u64).to_le_bytes());
        }
        data.resize(data.len().next_multiple_of(32), 0);
        for i in 0..TABLE {
            data.extend([1, 14, 17, 16]);
            data.extend((0..172).map(|j| (i * 17 + j * 31) as u8));
        }
        for i in 0..N * OUTPUT {
            data.extend((0..208).map(|j| (i * 37 + j * 23) as u8));
            data.extend([1, 18]);
        }
        let path = std::env::temp_dir().join(format!("hayase-gather-{}.gguf", std::process::id()));
        std::fs::File::create_new(&path)?.write_all(&data)?;
        let model = Gguf::open(&path);
        std::fs::remove_file(path)?;
        let model = model?;
        let mut gpu = PackedMatvec::new(N * OUTPUT * 210, K, K)?;
        gpu.reserve_dense_q8_input(K)?;
        gpu.set_cpu_workers(3)?;
        gpu.parallel_weight_reads = true;
        let options = AttentionGeometry {
            input: 512,
            heads: 16,
            width: WIDTH,
            rows: 32,
            local_window: 32,
            grouped_output: (1, 512),
            half_kv: true,
        };
        gpu.attention = Some(DeviceAttention {
            layers: vec![],
            raw: KvBanks::reserve(32, 1, true, false)?,
            compressed: None,
            gathered: None,
            aux: Buffer::new(4)?,
            options,
            pair: Some(PairScratch::reserve(options, 512, 128, false)?),
            block_queries: None,
            tile_partials: None,
        });
        let keys: Vec<[u64; N]> = (0..128)
            .map(|i| std::array::from_fn(|j| ((i * 29 + j * 3) % TABLE) as u64))
            .collect();
        let mut expected = vec![0.; 32 * OUTPUT];
        for (key, dst) in keys.iter().zip(expected.chunks_exact_mut(OUTPUT)) {
            assert!(gpu.project_gathered_rows(&model, ("table", key), "matrix", dst, true)?);
        }
        assert!(expected.iter().any(|&x| x != 0.));
        #[cfg(feature = "cuda")]
        let counts = [1, 2, 3, 4, 5, 6, 8, 16, 24, 32];
        #[cfg(feature = "hip")]
        let counts = [8, 16, 24, 32];
        for count in counts {
            let mut actual = vec![0.; count * OUTPUT];
            gpu.project_gathered_batch(&model, "table", &keys[..count], "matrix", &mut actual)?;
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
        #[cfg(feature = "hip")]
        {
            gpu.wmma_dense = true;
            let mut reference = vec![0.; 128 * OUTPUT];
            for (rows, dst) in keys.chunks(32).zip(reference.chunks_mut(32 * OUTPUT)) {
                gpu.project_gathered_batch(&model, "table", rows, "matrix", dst)?;
            }
            for count in [16, 48, 64, 80, 96, 112, 128] {
                let mut actual = vec![0.; count * OUTPUT];
                gpu.project_gathered_batch(&model, "table", &keys[..count], "matrix", &mut actual)?;
                assert!(
                    actual
                        .iter()
                        .zip(&reference)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn query_kv_windows_match_separate_projections() -> io::Result<()> {
        const K: usize = 5120;
        const Q: usize = 1280;
        const KV: usize = 512;
        const N: usize = 6;
        let blocks = |count: usize, bytes: usize, scale: usize| {
            let mut data: Vec<u8> = (0..count * bytes)
                .map(|i| (i * 17 + i / 53) as u8)
                .collect();
            for (i, block) in data.chunks_exact_mut(bytes).enumerate() {
                block[scale..scale + 2]
                    .copy_from_slice(&(0x2780 + (i % 1024) as u16).to_le_bytes());
            }
            upload(&data)
        };
        let x = blocks(N * K / 32, 36, 0)?;
        let weights = |kind, rows| {
            if kind == 8 {
                blocks(rows * K / 32, 34, 0)
            } else {
                blocks(rows * K / 256, 210, 208)
            }
        };
        let sentinel = vec![0xff; N * (Q + KV) * 4];
        let reference = Buffer::new(sentinel.len())?;
        for a in [8, 14] {
            let query = weights(a, Q)?;
            for b in [8, 14] {
                let kv = weights(b, KV)?;
                for n in 2..=N {
                    let actual = upload(&sentinel)?;
                    let mut expected = sentinel.clone();
                    let mut result = vec![0; sentinel.len()];
                    for (kind, w, rows, offset) in [(a, &query, Q, 0), (b, &kv, KV, N * Q * 4)] {
                        check("separate projection", unsafe {
                            #[cfg(feature = "cuda")]
                            let status = ds_gpu_window_q8(
                                kind,
                                w.address,
                                x.address,
                                reference.address,
                                rows as u32,
                                K as u32,
                                1,
                                n as u32,
                            );
                            #[cfg(feature = "hip")]
                            let status = ds_gpu_hip_batch_q8(
                                kind,
                                w.address,
                                x.address,
                                reference.address,
                                rows as u32,
                                K as u32,
                                1,
                                n as u32,
                                true,
                            );
                            status
                        })?;
                        check("read separate projection", unsafe {
                            ds_gpu_download(
                                expected[offset..].as_mut_ptr().cast(),
                                reference.address,
                                rows * n * 4,
                            )
                        })?;
                    }
                    check("joint projection", unsafe {
                        ds_gpu_query_kv(
                            x.address,
                            a,
                            b,
                            query.address,
                            kv.address,
                            actual.address,
                            actual.at(N * Q * 4),
                            Q as u32,
                            KV as u32,
                            K as u32,
                            n as u32,
                        )
                    })?;
                    check("read joint projection", unsafe {
                        ds_gpu_download(result.as_mut_ptr().cast(), actual.address, result.len())
                    })?;
                    assert!(result == expected, "query={a} kv={b} tokens={n}");
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires R9700"]
    fn hip_attention_batch_matches_paired_projections_bitwise() -> io::Result<()> {
        check_hip_projection::<32, 1280>(16)?;
        check_hip_projection::<32, 1280>(17)?;
        check_hip_projection::<32, 1280>(5120)?;
        check_hip_projection::<64, 1280>(1024)?;
        check_hip_projection::<128, 1280>(1024)?;
        check_hip_projection::<512, 5120>(512)?;
        check_hip_projection::<512, 1280>(1024)
    }

    #[cfg(feature = "hip")]
    fn check_hip_projection<const N: usize, const K: usize>(rows: usize) -> io::Result<()> {
        const GROUPS: usize = 3;
        let stride = GROUPS * rows * size_of::<f32>();
        let mut packed = vec![0u8; N * GROUPS * (K / 32) * 36];
        for (i, b) in packed.chunks_exact_mut(36).enumerate() {
            b[0..2].copy_from_slice(&(0x3000 + (i % 500) as u16).to_le_bytes());
            for (j, x) in b[4..].iter_mut().enumerate() {
                *x = (i * 13 + j * 37) as u8;
            }
        }
        let x = upload(&packed)?;
        let y = Buffer::new(N * stride)?;
        for (kind, block, count, scale) in [(8, 34, K / 32, 0), (14, 210, K / 256, 208)] {
            let mut data = (0..GROUPS * rows * count * block)
                .map(|i| (i * 19 + i / 37) as u8)
                .collect::<Vec<_>>();
            for b in data.chunks_exact_mut(block) {
                b[scale..scale + 2].copy_from_slice(&0x2487u16.to_le_bytes());
            }
            let weights = upload(&data)?;
            let mut paired = vec![0u8; N * stride];
            let mut wide = vec![0u8; N * stride];
            unsafe {
                for i in (0..N).step_by(2) {
                    check(
                        "reference projection",
                        ds_gpu_two_input_dense_q8(
                            kind,
                            weights.address,
                            x.at(i * packed.len() / N),
                            y.at(i * stride),
                            y.at((i + 1) * stride),
                            rows as u32,
                            K as u32,
                            GROUPS as u32,
                        ),
                    )?;
                }
                check(
                    "read pairs",
                    ds_gpu_download(paired.as_mut_ptr().cast(), y.address, paired.len()),
                )?;
                if matches!(rows, 16 | 512 | 1024) {
                    check(
                        "matrix projection",
                        ds_gpu_hip_batch_q8(
                            kind,
                            weights.address,
                            x.address,
                            y.address,
                            rows as u32,
                            K as u32,
                            GROUPS as u32,
                            N as u32,
                            true,
                        ),
                    )?;
                    check(
                        "read matrix",
                        ds_gpu_download(wide.as_mut_ptr().cast(), y.address, wide.len()),
                    )?;
                    // Sharing a weight across tiles must preserve every FP32 bit.
                    for first in (0..N).step_by(16) {
                        check(
                            "single WMMA tile",
                            ds_gpu_hip_batch_q8(
                                kind,
                                weights.address,
                                x.address.byte_add(first * GROUPS * (K / 32) * 36),
                                y.address,
                                rows as u32,
                                K as u32,
                                GROUPS as u32,
                                16,
                                true,
                            ),
                        )?;
                        let mut tile = vec![0u8; 16 * stride];
                        check(
                            "read single tile",
                            ds_gpu_download(tile.as_mut_ptr().cast(), y.address, tile.len()),
                        )?;
                        assert_eq!(tile, wide[first * stride..(first + 16) * stride]);
                    }
                    let mut delta = 0f64;
                    let mut norm = 0f64;
                    for (a, b) in paired.chunks_exact(4).zip(wide.chunks_exact(4)) {
                        let value = f32::from_ne_bytes(a.try_into().unwrap()) as f64;
                        let wmma = f32::from_ne_bytes(b.try_into().unwrap()) as f64;
                        delta += (value - wmma).powi(2);
                        norm += value * value;
                    }
                    assert!(
                        delta < 1e-10 * norm,
                        "kind={kind}, relative L2={}",
                        (delta / norm).sqrt()
                    );
                }
                for n in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 24, 31, N] {
                    let batch = Buffer::new(n * stride)?;
                    check(
                        "wide projection",
                        ds_gpu_hip_batch_q8(
                            kind,
                            weights.address,
                            x.address,
                            batch.address,
                            rows as u32,
                            K as u32,
                            GROUPS as u32,
                            n as u32,
                            false,
                        ),
                    )?;
                    if (2..=5).contains(&n) && rows.is_multiple_of(32) {
                        let count = n * rows * GROUPS;
                        let bytes = count / 32 * 36;
                        let packed = Buffer::new(bytes)?;
                        let mut a = vec![0u8; bytes];
                        let mut b = vec![0u8; bytes];
                        check(
                            "pack reference",
                            ds_gpu_pack_dense_q8(batch.address, packed.address, count as u32),
                        )?;
                        check(
                            "read reference",
                            ds_gpu_download(a.as_mut_ptr().cast(), packed.address, bytes),
                        )?;
                        check(
                            "project to Q8",
                            ds_gpu_hip_project_pack_q8(
                                kind,
                                weights.address,
                                x.address,
                                y.address,
                                rows as u32,
                                K as u32,
                                GROUPS as u32,
                                n as u32,
                            ),
                        )?;
                        check(
                            "read packed",
                            ds_gpu_download(b.as_mut_ptr().cast(), y.address, bytes),
                        )?;
                        assert_eq!(a, b, "Q8 output kind={kind} n={n} rows={rows}");
                    }
                    check(
                        "read wide",
                        ds_gpu_download(wide.as_mut_ptr().cast(), batch.address, n * stride),
                    )?;
                    assert_eq!(
                        &paired[..n * stride],
                        &wide[..n * stride],
                        "kind={kind}, n={n}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP"]
    fn normalized_query_and_kv_match_separate_operations() -> io::Result<()> {
        const RANK: usize = 1280;
        let bytes = (0..5 * RANK)
            .flat_map(|i| (((i * 97 % 413) as f32 - 200.) / 51.).to_le_bytes())
            .collect::<Vec<_>>();
        let low = upload(&bytes)?;
        let kv = upload(&bytes[WIDTH * 4..])?;
        let norm = upload(&bytes[..RANK * 4])?;
        let phases = (0..5 * ROTARY_PAIRS)
            .flat_map(|i| {
                let x = i as f32 * 0.03;
                [x.cos(), x.sin()]
            })
            .collect::<Vec<_>>();
        for n in 2..=5 {
            let qbytes = n * RANK / 32 * 36;
            let bank = LOCAL_ROWS * WIDTH * 2;
            let blank = vec![0u8; qbytes + bank * 2];
            let a = upload(&blank)?;
            let b = upload(&blank)?;
            let mut expected = blank.clone();
            let mut actual = blank;
            unsafe {
                check(
                    "pack Q",
                    ds_gpu_rms_pack_batch(
                        low.address,
                        norm.address,
                        RANK as u32,
                        1e-20,
                        a.address,
                        n as u32,
                    ),
                )?;
                check(
                    "store KV",
                    ds_gpu_store_normalized_attention_rows(
                        a.at(qbytes),
                        a.at(qbytes + bank),
                        kv.address,
                        262144,
                        (RING - 1) as u32,
                        n as u32,
                        phases.as_ptr(),
                        norm.address,
                        1e-20,
                        true,
                    ),
                )?;
                check(
                    "Q and KV",
                    ds_gpu_hip_normalize_query_kv(
                        low.address,
                        norm.address,
                        RANK as u32,
                        b.address,
                        b.at(qbytes),
                        b.at(qbytes + bank),
                        kv.address,
                        262144,
                        (RING - 1) as u32,
                        n as u32,
                        phases.as_ptr(),
                        norm.address,
                        1e-20,
                    ),
                )?;
                check(
                    "read separate",
                    ds_gpu_download(expected.as_mut_ptr().cast(), a.address, expected.len()),
                )?;
                check(
                    "read fused",
                    ds_gpu_download(actual.as_mut_ptr().cast(), b.address, actual.len()),
                )?;
            }
            assert!(expected == actual, "normalized Q and KV mismatch for n={n}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU"]
    fn batch_rms_q8_is_bitwise_equal_to_single_queries() -> io::Result<()> {
        const DIM: usize = 1280;
        const N: usize = 65;
        let src = (0..DIM * N)
            .flat_map(|i| (((i * 137 % 431) as f32 - 215.0) / 64.0).to_le_bytes())
            .collect::<Vec<_>>();
        let weights = (0..DIM)
            .flat_map(|i| (0.5 + (i % 43) as f32 / 32.0).to_le_bytes())
            .collect::<Vec<_>>();
        let input = upload(&src)?;
        let norm = upload(&weights)?;
        let stride = DIM / 32 * 36;
        let output = Buffer::new(N * stride)?;
        let mut expected = vec![0u8; N * stride];
        let mut actual = vec![0u8; N * stride];
        unsafe {
            for i in 0..N {
                check(
                    "single Q8 RMS",
                    ds_gpu_rms_pack_dense_q8(
                        input.at(i * DIM * 4),
                        norm.address,
                        DIM as u32,
                        1e-6,
                        output.at(i * stride),
                    ),
                )?;
            }
            check(
                "read reference",
                ds_gpu_download(expected.as_mut_ptr().cast(), output.address, expected.len()),
            )?;
            let batch = Buffer::new(N * stride)?;
            check(
                "batched Q8 RMS",
                ds_gpu_rms_pack_batch(
                    input.address,
                    norm.address,
                    DIM as u32,
                    1e-6,
                    batch.address,
                    N as u32,
                ),
            )?;
            check(
                "read batch",
                ds_gpu_download(actual.as_mut_ptr().cast(), batch.address, actual.len()),
            )?;
        }
        assert!(expected == actual);
        Ok(())
    }
}
