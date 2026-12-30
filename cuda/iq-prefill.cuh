#pragma once

namespace {
// IQ1_S and IQ2_XXS share one scale per 32 codes. Give each lane
// eight consecutive codes, applying the same K permutation to both
// MMA operands. The integer dot is exact; FP32 sums use a new order.
template <unsigned Kind, unsigned Bytes, bool Gate, unsigned Tiles, unsigned Groups = 1>
__global__ void route_mma(const uint8_t *weights, const uint8_t *up, const ExpertQ8Block *input,
                          float *output, const PrefillExpertUse *uses, unsigned rows,
                          unsigned columns, unsigned tokens, bool) {
    constexpr unsigned Step = Gate ? 8 : 16;
    const unsigned lane = threadIdx.x % 32, t = lane % 4, g = lane / 4;
    const unsigned row = (blockIdx.x * Q8Waves + threadIdx.x / 32) * Step * Groups + g;
    const unsigned base = blockIdx.y * Tiles * 8;
    const unsigned blocks = columns / 32;
    const unsigned pitch = columns / (Kind == 8 ? 32 : 256) * Bytes;
    const uint8_t *first = weights + row * pitch;
    const uint8_t *second = (Gate ? up : weights + 8 * pitch) + row * pitch;
    const ExpertQ8Block *x[Tiles];
    // Larger expert batches have enough warps to reuse an activation
    // fragment across two sets of output rows without changing K order.
    float sums[Groups][Tiles][4]{};
#pragma unroll
    for (unsigned j = 0; j < Tiles; ++j) {
        const unsigned i = min(base + 8 * j + g, tokens - 1);
        x[j] = input + (Gate ? uses[i].token : i) * blocks;
    }
#pragma unroll 2
    for (unsigned k = 0; k < blocks; ++k) {
        const unsigned off = (Kind == 8 ? k : k / 8) * Bytes;
        const unsigned idx = (Kind == 8 ? 0 : (k % 8) * 4) + t;
#pragma unroll
        for (unsigned u = 0; u < Groups; ++u) {
            const auto a = expert_weight_group<Kind, false, true, true>(first + u * Step * pitch + off, idx);
            const auto b = expert_weight_group<Kind, false, true, true>(second + u * Step * pitch + off, idx);
#pragma unroll
            for (unsigned j = 0; j < Tiles; ++j) {
                const auto &v = x[j][k];
                int dot[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                    : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                    : "r"(a.low), "r"(b.low), "r"(a.high), "r"(b.high), "r"(v.values[2 * t]),
                      "r"(v.values[2 * t + 1]));
#pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    float scale = __shfl_sync(0xffffffff, v.scale, (2 * t + i) * 4);
                    sums[u][j][i] = fmaf(float(dot[i]), a.scale * scale, sums[u][j][i]);
                    sums[u][j][i + 2] = fmaf(float(dot[i + 2]), b.scale * scale, sums[u][j][i + 2]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned u = 0; u < Groups; ++u) {
#pragma unroll
        for (unsigned j = 0; j < Tiles; ++j) {
            for (unsigned i = 0; i < 2; ++i) {
                unsigned pos = base + 8 * j + 2 * t + i;
                if (pos >= tokens)
                    continue;
                const auto use = uses[pos];
                if constexpr (Gate) {
                    output[pos * rows + row + u * Step] = expert_activation(sums[u][j][i], sums[u][j][i + 2], use.scale);
                } else {
                    auto *dst = output + uint64_t(use.slot) * rows + row + u * Step;
                    dst[0] = sums[u][j][i];
                    dst[8] = sums[u][j][i + 2];
                }
            }
        }
    }
}
} // namespace
