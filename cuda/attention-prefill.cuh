#pragma once

namespace {
// Gather the causal rows once per query, sharing them across all 64 heads.
// Pad partial windows with zeros; mask these columns before normalizing.
__global__ void gather_attention(__half2 *keys, __half2 *q, const __half2 *raw,
                                 const __half2 *extra, const float2 *query,
                                 const __grid_constant__ TileQueries batch, unsigned width) {
    unsigned token = blockIdx.y, i = blockIdx.x, j = threadIdx.x;
    const auto &p = batch.row[token];
    if (i < width) {
        __half2 value = __float2half2_rn(0);
        if (i < p.total) {
            const auto *src = i < p.rows ? raw + (p.start + i) * AttentionPairs
                                         : extra + p.slots(i - p.rows) * AttentionPairs;
            value = src[j];
        }
        keys[(token * width + i) * AttentionPairs + j] = value;
    } else {
        unsigned k = (token * 64 + i - width) * AttentionPairs + j;
        q[k] = __float22half2_rn(rotate_attention_pair(query[k], p.forward, 2 * j));
    }
}

__global__ void normalize_attention(const float *scores, const float *sinks, __half *weights,
                                    unsigned width, const __grid_constant__ TileQueries batch) {
    unsigned token = blockIdx.x / 64, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned n = batch.row[token].total;
    unsigned base = blockIdx.x * width;
    float sink = sinks[blockIdx.x % 64], high = sink;
    float a[5];
#pragma unroll
    for (unsigned j = 0; j < 5; ++j) {
        unsigned i = threadIdx.x + j * 128;
        a[j] = i < n ? scores[base + i] : -INFINITY;
        high = fmaxf(high, a[j]);
    }
    __shared__ float partial[4];
#pragma unroll
    for (int i = 16; i; i /= 2)
        high = fmaxf(high, q8_xor(high, i));
    if (!lane)
        partial[warp] = high;
    __syncthreads();
    high = fmaxf(fmaxf(partial[0], partial[1]), fmaxf(partial[2], partial[3]));
    float total = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        a[i] = expf(a[i] - high);
        total += a[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 16; i; i /= 2)
        total += q8_xor(total, i);
    if (!lane)
        partial[warp] = total;
    __syncthreads();
    float inv = 1.f / (expf(sink - high) + (partial[0] + partial[1]) + (partial[2] + partial[3]));
#pragma unroll
    for (unsigned j = 0; j < 5; ++j) {
        unsigned i = threadIdx.x + j * 128;
        if (i < width)
            weights[base + i] = __float2half_rn(a[j] * inv);
    }
}

__global__ void inverse_rotary(float2 *out, TileResults results) {
    unsigned i = blockIdx.x * AttentionPairs + AttentionPairs - 32 + threadIdx.x;
    out[i] =
        rotate_attention_pair(out[i], results.inverse[blockIdx.x / 64], 2 * (i % AttentionPairs));
}

static int tensor_attention(float *out, const float *query, const __half2 *raw,
                            const __half2 *extra, const float *sinks, float *scratch, unsigned n,
                            unsigned width, float scale, const TileQueries &batch,
                            const TileResults &results) {
    auto &blas = prefill_blas();
    if (!blas.handle)
        return cudaErrorInitializationError;
    auto *keys = reinterpret_cast<__half *>(scratch);
    auto *q = keys + n * width * 512;
    auto *weights = q + n * 64 * 512;
    auto *scores = reinterpret_cast<float *>(weights + n * 64 * width);
    gather_attention<<<dim3(width + 64, n), 256>>>(
        reinterpret_cast<__half2 *>(keys), reinterpret_cast<__half2 *>(q), raw, extra,
        reinterpret_cast<const float2 *>(query), batch, width);
    float zero = 0, one = 1;
    if (cublasGemmStridedBatchedEx(
            blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, width, 64, 512, &scale, keys, CUDA_R_16F, 512,
            width * 512, q, CUDA_R_16F, 512, 64 * 512, &zero, scores, CUDA_R_32F, width, width * 64,
            n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        return cudaErrorUnknown;
    normalize_attention<<<64 * n, 128>>>(scores, sinks, weights, width, batch);
    if (cublasGemmStridedBatchedEx(
            blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, 512, 64, width, &one, keys, CUDA_R_16F, 512,
            width * 512, weights, CUDA_R_16F, width, width * 64, &zero, out, CUDA_R_32F, 512,
            512 * 64, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        return cudaErrorUnknown;
    inverse_rotary<<<64 * n, 32>>>(reinterpret_cast<float2 *>(out), results);
    return cudaGetLastError();
}
} // namespace

namespace {
// One warp per residual stream. Tokens with identical n-grams can share
// a projected key/value row, but the gate depends on each token's state.
__global__ void engram_gate_batch(float *streams, const float *projection, const float *weight,
                                  const uint32_t *map, unsigned width, float eps) {
    const unsigned lane = threadIdx.x % 32, stream = threadIdx.x / 32;
    const float *base = projection + size_t(map[blockIdx.x]) * 5 * width;
    const float *key = base + stream * width;
    const float *w = weight + stream * width;
    float *x = streams + (size_t(blockIdx.x) * 4 + stream) * width;
    float dot = 0, xx = 0, kk = 0;
    for (unsigned j = lane; j < width; j += 32) {
        const float a = x[j], b = key[j];
        dot = fmaf(a * w[j], b, dot);
        xx = fmaf(a, a, xx);
        kk = fmaf(b, b, kk);
    }
#pragma unroll
    for (unsigned d = 16; d; d >>= 1) {
        dot += __shfl_xor_sync(0xffffffff, dot, d);
        xx += __shfl_xor_sync(0xffffffff, xx, d);
        kk += __shfl_xor_sync(0xffffffff, kk, d);
    }
    const float v = dot * rsqrtf(xx / width + eps) * rsqrtf(kk / width + eps) * rsqrtf(float(width));
    const float gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(v), 1.e-6f)), v)));
    for (unsigned j = lane; j < width; j += 32)
        x[j] = fmaf(gate, base[4 * width + j], x[j]);
}
} // namespace

extern "C" int ds_cuda_engram_gate(float *streams, const float *projection, const float *weights,
                                    const uint32_t *indices, unsigned width, unsigned count,
                                    float eps) {
    if (!width || !count)
        return cudaErrorInvalidValue;
    engram_gate_batch<<<count, 128>>>(streams, projection, weights, indices, width, eps);
    return cudaGetLastError();
}
