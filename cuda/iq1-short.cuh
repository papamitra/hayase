#pragma once

namespace {
// For single-position batches, reuse the input across two rows instead.
__global__ void iq1_single_gate(const __grid_constant__ Q8ExpertBatch batch,
                                const ExpertQ8Block* input, float* output) {
    const auto& p = batch.pairs[blockIdx.y];
    PrefillExpertUse use[] = {p.uses[0]};
    use[0].slot = p.hidden_slot;
    const unsigned row = 2 * (blockIdx.x * Q8Waves + threadIdx.x / Q8Width);
    iq_outputs<19, 50, true, 1, 2, false, false>(p.gate, p.up, input, output, use,
        2304, 5120, row, threadIdx.x % Q8Width, 1, nullptr, 0, false);
}

// One warp per gate/up row. Reuse each IQ1_S decode for both positions
// without changing the order of the per-lane FMAs or the warp reduction.
__global__ void iq1_short_gate(const __grid_constant__ Q8ExpertBatch batch,
                               const ExpertQ8Block* input, float* output) {
    constexpr unsigned Rows = 2304, Columns = 5120;
    const auto& p = batch.pairs[blockIdx.y];
    const unsigned row = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    const unsigned lane = threadIdx.x % Q8Width;
    auto a = p.uses[0];
    a.slot = p.hidden_slot;
    if (p.count == 1) {
        apply_expert_q8_pair<19, 256, 50, true>(p.gate, p.up, input, output,
            Rows, Columns, row, lane, false, a, a);
        return;
    }
    PrefillExpertUse uses[] = {a, p.uses[1]};
    uses[1].slot = p.hidden_slot + 1;
    iq_outputs<19, 50, true, 2, 1, false, false>(p.gate, p.up, input, output, uses,
        Rows, Columns, row, lane, 2, nullptr, 0, false);
}
inline bool launch_iq1_short_gate(const Q8ExpertBatch& batch, unsigned count,
                                  const ExpertQ8Block* input, float* output) {
    unsigned paired = 0;
    for (unsigned i = 0; i < count; ++i) paired += batch.pairs[i].count == 2;
    if (paired == 0 && count <= 4) {
        iq1_single_gate<<<dim3(2304 / (2 * Q8Waves), count), Threads>>>(batch, input, output);
    } else if (2 * paired > count) {
        iq1_short_gate<<<dim3(2304 / Q8Waves, count), Threads>>>(batch, input, output);
    } else {
        return false;
    }
    return true;
}
} // namespace
