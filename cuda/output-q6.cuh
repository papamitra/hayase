#pragma once

// Lossless Q6_K output layout. Store the upper four bits of each signed
// code in a 128-byte strip, then the lower two in a 64-byte strip.
// Keep both original scales. Adjacent lanes load adjacent words.
namespace {
__global__ void split6(const uint8_t *src, uint8_t *dst, unsigned blocks) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * 32)
        return;
    unsigned j = i / 32, l = i % 32;
    auto *b = src + j * 210;
    unsigned a = q6_four(b, l * 8), c = q6_four(b, l * 8 + 4);
    reinterpret_cast<unsigned *>(dst)[i] = ((a << 2) & 0xf0f0f0f0u) | ((c >> 2) & 0x0f0f0f0fu);
    unsigned low = (a & 0x03030303u) | ((c << 2) & 0x0c0c0c0cu);
    reinterpret_cast<unsigned short *>(dst + blocks * 128)[i] =
        ((low | (low >> 4)) & 255) | (((low >> 16) | (low >> 20)) & 255) << 8;
    if (l < 16)
        dst[blocks * 192 + j * 16 + l] = b[192 + l];
    if (l == 16)
        reinterpret_cast<unsigned short *>(dst + blocks * 208)[j] =
            *reinterpret_cast<const unsigned short *>(b + 208);
}
template <int T>
__global__ void project_split6(const uint8_t *w, const DenseQ8Block *x, float *out, unsigned rows,
                               unsigned cols) {
    unsigned r = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
    const unsigned group = blockIdx.y;
    rows *= gridDim.y;
    r += group * gridDim.x * 4;
    unsigned blocks = rows * (cols / 256);
    float s[T]{};
    constexpr int U = T <= 2 ? 2 : 1;
#pragma unroll U
    for (unsigned j = 0; j < cols / 256; j++) {
        unsigned k = r * (cols / 256) + j, i = k * 32 + l;
        // Reconstruct signed bytes scaled by four. Compensate in FP32 before DP4A accumulation.
        unsigned hi = reinterpret_cast<const unsigned *>(w)[i];
        unsigned low = reinterpret_cast<const unsigned short *>(w + blocks * 128)[i];
        low = __byte_perm(low, 0, 0x1100);
        low = (low & 0x000f000fu) | ((low >> 4) & 0x0f000f00u);
        float scale = __half2float(reinterpret_cast<const __half *>(w + blocks * 208)[k]) *
                      int8_t(w[blocks * 192 + i / 2]);
        DenseQ8WeightChunk chunk = {(hi & 0xf0f0f0f0u) | ((low << 2) & 0x0c0c0c0cu),
                                    ((hi << 4) & 0xf0f0f0f0u) | (low & 0x0c0c0c0cu), scale * 0.25f};
#pragma unroll
        for (int t = 0; t < T; t++)
            s[t] = chunk.accumulate(x[(t * gridDim.y + group) * (cols / 32) + j * 8 + l / 4], l % 4 * 2, s[t]);
    }
    for (int d = 16; d; d >>= 1) {
#pragma unroll
        for (int t = 0; t < T; t++)
            s[t] += q8_xor(s[t], d);
    }
    if (!l)
        for (int t = 0; t < T; t++)
            out[t * rows + r] = s[t];
}
} // namespace
extern "C" int ds_cuda_split6(uint8_t *w, uint8_t *scratch, unsigned blocks) {
    if (!blocks || blocks > 0xffffffffu / 210u)
        return cudaErrorInvalidValue;
    split6<<<(blocks + 3) / 4, 128>>>(w, scratch, blocks);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    return cudaMemcpy(w, scratch, blocks * 210, cudaMemcpyDeviceToDevice);
}
extern "C" int ds_cuda_project_split_attention(const uint8_t *w, const void *packed, float *output,
                                               unsigned rows, unsigned cols, unsigned tokens,
                                               unsigned groups) {
    if (!rows || rows % 4 || !cols || cols % 256)
        return cudaErrorInvalidValue;
    auto *x = static_cast<const DenseQ8Block *>(packed);
#define HEAD(T)                                                                                      \
    case T:                                                                                          \
        project_split6<T><<<dim3(rows / 4, groups), 128>>>(w, x, output, rows, cols);                \
        break
    switch (tokens) {
        HEAD(1);
        HEAD(2);
        HEAD(3);
        HEAD(4);
        HEAD(5);
        HEAD(6);
    default:
        return cudaErrorInvalidValue;
    }
#undef HEAD
    return cudaGetLastError();
}

extern "C" int ds_cuda_pack_attention(const uint8_t *w, uint8_t *dst, unsigned blocks) {
    if (!blocks || blocks > 0xffffffffu / 210u)
        return cudaErrorInvalidValue;
    split6<<<(blocks + 3) / 4, 128>>>(w, dst, blocks);
    return cudaGetLastError();
}
extern "C" int ds_cuda_project_split6(const uint8_t *w, const void *packed, float *output,
                                      unsigned rows, unsigned cols, unsigned tokens) {
    return ds_cuda_project_split_attention(w, packed, output, rows, cols, tokens, 1);
}
