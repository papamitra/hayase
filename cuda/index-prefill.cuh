#pragma once
namespace {
// Keep 16 keys in each warp and score them against all 32 heads.
// Preserve the caller's compact block map and causal padding.
template <class T>
__global__ void prefill_index(const T *keys, const float *q, const float *weights, float *out,
                              unsigned rows, const unsigned *map, unsigned visible) {
    const unsigned t = threadIdx.x % 4, g = threadIdx.x % 32 / 4;
    const unsigned row = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + g;
    const unsigned query = blockIdx.y;
    if (row - g >= rows)
        return;
    auto key = [&](unsigned i) {
        unsigned idx = index_key(min(i, rows - 1), rows, map, visible);
        return keys + idx * 128 + t * 2;
    };
    const T *a = key(row);
    const T *b = key(row + 8);
    const float *x = q + query * 4096 + g * 128 + t * 2;
    float dot[4][4]{};
#pragma unroll
    for (int j = 0; j < 128; j += 16) {
        auto pair = [&](const T *k) { return pack_half_pair(float(k[j]), float(k[j + 1])); };
        unsigned a0 = pair(a), b0 = pair(b), a1 = pair(a + 8), b1 = pair(b + 8);
#pragma unroll
        for (unsigned h = 0; h < 4; h++)
            mma_step(dot[h], a0, b0, a1, b1, x + j + h * 1024);
    }
    float sums[2]{};
#pragma unroll
    for (unsigned h = 0; h < 4; h++) {
#pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            float w = weights[query * 32 + h * 8 + t * 2 + i];
            sums[0] = fmaf(fmaxf(dot[h][i], 0.f), w, sums[0]);
            sums[1] = fmaf(fmaxf(dot[h][i + 2], 0.f), w, sums[1]);
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 2; i++) {
        float s = sums[i];
        s += q8_xor(s, 1);
        s += q8_xor(s, 2);
        unsigned dst = row + i * 8;
        if (!t && dst < rows)
            out[size_t(query) * rows + dst] = s;
    }
}
} // namespace
