// Short-window Q4 projections. Each warp fits a signed scale to 32 Q6_K
// weights, then stores paired nibbles in DP4A operand order.
namespace {
__device__ float q4sum(float a) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        a += __shfl_xor_sync(~0u, a, d);
    return a;
}
__device__ int compact_nearest(float v) { return max(-8, min(7, __float2int_rn(v))); }
__global__ void compact4(const uint8_t *src, uint8_t *dst) {
    unsigned t = threadIdx.x, j = blockIdx.x, l = t % 32, g = t / 32;
    const auto *b = src + j * 210;
    float x =
        int8_t(q6_four(b, t & ~3u) >> ((t % 4) * 8)) * half_value(b + 208) * int8_t(b[192 + t / 16]);
    float peak = x;
    for (int d = 16; d; d >>= 1) {
        float v = __shfl_xor_sync(~0u, peak, d);
        if (fabsf(v) > fabsf(peak) || (fabsf(v) == fabsf(peak) && v > peak))
            peak = v;
    }
    // Search seven clipping thresholds and fit the scale by least squares.
    float best = INFINITY, step = 0;
    if (peak != 0) {
        for (int k = 0; k < 7; k++) {
            float q = compact_nearest(x * ((-6.f - .5f * k) / peak));
            float den = q4sum(q * q);
            float scale = q4sum(x * q) / den;
            float diff = x - q * scale;
            float e = q4sum(diff * diff);
            if (e < best) {
                best = e;
                step = scale;
            }
        }
    }
    auto *base = dst + j * 144;
    if (!l)
        reinterpret_cast<__half *>(base + 128)[g] = __float2half(step);
    int val = step == 0 ? 0 : compact_nearest(x / step) & 15;
    int high = __shfl_xor_sync(~0u, val, 4);
    if (!(l & 4))
        base[(t / 8) * 4 + (l % 4)] = val | (high << 4);
}
template <unsigned T>
__global__ void qpack(const uint8_t *w, const DenseQ8Block *x, float *out, unsigned rows, unsigned cols,
                      float *second) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    unsigned idx = blockIdx.y * rows + row;
    w += uint64_t(idx) * (cols / 256) * 144;
    x += blockIdx.y * (cols / 32);
    float sums[T]{};
    constexpr int U = T == 1 ? 4 : 1;
#pragma unroll U
    for (unsigned j = 0; j < cols / 256; j++) {
        const auto *b = w + j * 144;
        unsigned code = reinterpret_cast<const unsigned *>(b)[lane];
        float scale = __half2float(reinterpret_cast<const __half *>(b + 128)[lane / 4]);
        auto expand = [](unsigned v) { return (v & 0x07070707u) | ((v & 0x08080808u) * 31u); };
        DenseQ8WeightChunk chunk = {expand(code), expand(code >> 4), scale};
#pragma unroll
        for (int t = 0; t < T; t++) {
            const auto &a = x[t * gridDim.y * (cols / 32) + j * 8 + lane / 4];
            sums[t] = chunk.accumulate(a, lane % 4 * 2, sums[t]);
        }
    }
#pragma unroll
    for (unsigned d = 16; d; d >>= 1)
        for (int t = 0; t < T; t++)
            sums[t] += q8_xor(sums[t], d);
    if (!lane)
        for (int t = 0; t < T; t++) {
            if (t == 1 && second)
                second[idx] = sums[t];
            else
                out[t * gridDim.y * rows + idx] = sums[t];
        }
}

} // namespace
extern "C" int ds_gpu_compact_q6(const uint8_t *src, uint8_t *dst, unsigned blocks) {
    if (!blocks)
        return cudaErrorInvalidValue;
    compact4<<<blocks, 256>>>(src, dst);
    return cudaGetLastError();
}

extern "C" int ds_gpu_project_q4(const uint8_t *w, const void *packed, float *y, float *second,
                                 unsigned rows, unsigned cols, unsigned groups, unsigned n) {
    if (rows % 4 || cols % 256 || !groups || !rows || !cols || (second && n != 2))
        return cudaErrorInvalidValue;
    const auto* x = static_cast<const DenseQ8Block*>(packed);
    dim3 grid(rows / 4, groups);
#define GO(T)                                                                                           \
    case T:                                                                                             \
        qpack<T><<<grid, 128>>>(w, x, y, rows, cols, second);                                           \
        break
    switch (n) {
        GO(1);
        GO(2);
        GO(3);
        GO(4);
        GO(5);
        GO(6);
    default:
        return cudaErrorInvalidValue;
    }
#undef GO
    return cudaGetLastError();
}
