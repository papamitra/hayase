#pragma once
#include <cublas_v2.h>

namespace {
__global__ void expand_q5_matrix(const uint8_t *w, unsigned count, __half *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = __float2half_rn(unpack<13>(w + (i / 256) * 176, i % 256));
}
__global__ void expand_float_input(const float *x, unsigned count, __half *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = __float2half_rn(x[i]);
}
// The ordered prefill workspace is idle during attention. Expand one
// projection there, including the Q8_1 scales, then reuse it for all rows.
template <bool Split>
__global__ void expand_q6_matrix(const uint8_t *w, unsigned blocks, __half *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * 32)
        return;
    DenseQ8WeightChunk chunk;
    if constexpr (Split)
        chunk = split_q6_chunk(w, blocks, i / 32, i % 32);
    else
        chunk = dense_q8_weight_chunk<14, 256>(w + i / 32 * 210, i % 32 * 8);
    alignas(16) __half v[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
        v[j] = __float2half_rn(
            float(int8_t((j < 4 ? chunk.first : chunk.second) >> (8 * (j % 4)))) * chunk.scale);
    reinterpret_cast<uint4 *>(out)[i] = *reinterpret_cast<const uint4 *>(v);
}

__global__ void expand_q8_input(const DenseQ8Block *x, unsigned blocks, __half2 *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * 8)
        return;
    unsigned q = x[i / 8].values[i % 8];
    float scale = __half2float(x[i / 8].scale);
    out[2 * i] = __floats2half2_rn(int8_t(q) * scale, int8_t(q >> 8) * scale);
    out[2 * i + 1] = __floats2half2_rn(int8_t(q >> 16) * scale, int8_t(q >> 24) * scale);
}

struct PrefillBlas {
    cublasHandle_t handle{};
    PrefillBlas() { cublasCreate(&handle); }
    ~PrefillBlas() {
        if (handle)
            cublasDestroy(handle);
    }
};
static PrefillBlas &prefill_blas() {
    static thread_local PrefillBlas context;
    return context;
}
} // namespace

extern "C" int ds_cuda_prefill_projection(unsigned kind, const uint8_t *w, const void *x,
                                          float *out, unsigned rows, unsigned cols, unsigned groups,
                                          unsigned n, bool split, void *scratch, size_t bytes) {
    size_t weights = size_t(rows) * cols * groups;
    size_t acts = size_t(n) * cols * groups;
    if (!rows || !cols || cols % 256 || !groups || !n || weights > UINT32_MAX ||
        acts > UINT32_MAX || (weights + acts) * 2 > bytes)
        return cudaErrorInvalidValue;
    auto &blas = prefill_blas();
    if (!blas.handle)
        return cudaErrorInitializationError;
    auto *a = static_cast<__half *>(scratch);
    auto *b = a + weights;
    if (kind == 13 && !split) {
        expand_q5_matrix<<<(weights + 255) / 256, 256>>>(w, weights, a);
        expand_float_input<<<(acts + 255) / 256, 256>>>(static_cast<const float *>(x), acts, b);
    } else if (kind == 14) {
        if (split)
            expand_q6_matrix<true><<<(weights + 2047) / 2048, 256>>>(w, weights / 256, a);
        else
            expand_q6_matrix<false><<<(weights + 2047) / 2048, 256>>>(w, weights / 256, a);
        expand_q8_input<<<(acts + 1023) / 1024, 256>>>(static_cast<const DenseQ8Block *>(x),
                                                       acts / 32, reinterpret_cast<__half2 *>(b));
    } else
        return cudaErrorInvalidValue;
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    float alpha = 1, beta = 0;
    // Reuse the expanded weights across windows. Keep the earlier GEMM
    // geometry, including the final partial window: changing N can select
    // a different reduction in cuBLAS and change subsequent routing.
    constexpr unsigned Window = 512;
    for (unsigned first = 0; first < n; first += Window) {
        const unsigned count = n - first < Window ? n - first : Window;
        auto result = cublasGemmStridedBatchedEx(
            blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, count, cols, &alpha,
            a, CUDA_R_16F, cols, rows * cols,
            b + size_t(first) * cols * groups, CUDA_R_16F, cols * groups, cols, &beta,
            out + size_t(first) * rows * groups, CUDA_R_32F, rows * groups, rows,
            groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (result != CUBLAS_STATUS_SUCCESS)
            return cudaErrorUnknown;
    }
    return cudaSuccess;
}
