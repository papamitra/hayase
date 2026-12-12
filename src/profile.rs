use serde::Serialize;
use std::time::Instant;

#[derive(Default, Serialize)]
pub struct GpuProfile {
    pub weight_read_calls: u64,
    pub parallel_weight_read_calls: u64,
    pub weight_read_bytes: usize,
    pub weight_read_ns: u64,
    pub weight_upload_ns: u64,
    pub activation_upload_bytes: usize,
    pub activation_upload_ns: u64,
    pub kernel_calls: u64,
    pub kernel_device_ms: f64,
    pub kernel_ms_by_operation: std::collections::BTreeMap<&'static str, f64>,
    pub download_bytes: usize,
    pub launch_and_download_ns: u64,
    pub staging_buffer_bytes: usize,
    pub resident_weight_calls: u64,
    pub resident_weight_bytes: usize,
    pub routed_cache_hits: u64,
    pub routed_cache_hit_bytes: usize,
    pub routed_cache_misses: u64,
    pub routed_expert_cache_hits: u64,
    pub routed_expert_cache_misses: u64,
    /// Misses in both caches since profiling began. The OS may still cache the file.
    pub first_cold_experts: u64,
    pub first_cold_expert_bytes: usize,
    pub repeat_cold_experts: u64,
    pub repeat_cold_expert_bytes: usize,
    pub host_expert_cache_hits: u64,
    pub host_expert_cache_hit_bytes: usize,
    pub async_weight_upload_bytes: usize,
    pub separate_weight_upload_bytes: usize,
    pub async_weight_enqueue_ns: u64,
    pub pinned_buffer_wait_ns: u64,
    pub gpu_router_calls: u64,
    pub gpu_router_fallbacks: u64,
    pub wave32_matvec_calls: u64,
    pub expert_read_ahead_bytes: usize,
    pub expert_read_ahead_hits: u64,
    pub expert_read_ahead_wait_ns: u64,
    pub resident_first_groups: u64,
    pub resident_first_experts: u64,
    pub fused_expert_gate_up_calls: u64,
    pub resident_expert_batches: u64,
    pub resident_experts_batched: u64,
    pub uploaded_experts_batched: u64,
    pub grouped_projection_calls: u64,
    pub dense_q8_projections: u64,
    pub tensor_q8_calls: u64,
    pub bf16_weight_projections: u64,
    pub attention_rounding: AttentionRounding,
    pub paired_projection_calls: u64,
    pub fused_paired_projection_calls: u64,
    pub normalized_query_projection_calls: u64,
    pub device_attention_calls: u64,
    pub tiled_attention_calls: u64,
    pub device_attention_pairs: u64,
    pub prefill_expert_groups: u64,
    pub prefill_expert_uses: u64,
    /// Routed groups using 1, 2, 3, 4, 5, or 6+ rows. Excludes the shared expert.
    pub routed_groups_by_rows: [u64; 6],
    pub prefill_wave32_pairs: u64,
    pub q8_expert_products: u64,
    pub expert_q8_1_blocks: u64,
    pub prefill_resident_first_groups: u64,
}

#[derive(Default, Serialize)]
pub struct AttentionRounding {
    pub q_a_kv_q8_1_pairs: u64,
    pub q_b_q8_1: u64,
    pub output_a_q8_1: u64,
    pub output_b_q8_1: u64,
    pub local_kv_fp16_rows: u64,
    pub compressed_kv_fp16_rows: u64,
}

pub(crate) fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos() as u64
}
