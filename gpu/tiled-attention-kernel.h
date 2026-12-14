#pragma once

namespace {
constexpr unsigned HeadsPerTile = 4;
#if defined(__HIP__)
constexpr unsigned KeysPerTile = 16;
#else
// GB10 can stage 32 rows in one block. This halves the
// number of partial value vectors written and reread for long sequences.
constexpr unsigned KeysPerTile = 32;
#endif
static_assert(KeysPerTile <= Q8Width && HeadsPerTile * Q8Width <= AttentionThreads);
constexpr unsigned AttentionPairs = AttentionWidth / 2;
// Each partial stores the local maximum, denominator, and unnormalized value sum.
constexpr unsigned PartialStride = AttentionWidth + 2;

struct AttentionSelection {
    unsigned rows[512];
    __device__ unsigned operator()(unsigned i) const { return rows[i]; }
};
struct LinearSelection {
    __device__ unsigned operator()(unsigned i) const { return i; }
};
// Each complete wave follows the same XOR tree. On gfx1201, exchange
// halves directly and use quad permutations for the two shortest steps.
template <bool Batched>
__device__ __forceinline__ float attention_xor(float x, unsigned distance) {
#if defined(__HIP__) && defined(__gfx1201__)
    if constexpr (Batched) {
        const int bits = __float_as_int(x);
        if (distance == 16)
            return __int_as_float(__builtin_amdgcn_permlanex16(
                0, bits, 0x76543210, 0xfedcba98, false, false));
        if (distance == 2)
            return __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x4e, 15, 15, false));
        if (distance == 1)
            return __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0xb1, 15, 15, false));
    }
#endif
    return q8_xor(x, distance);
}

template <unsigned HeadsPerWave = 1, bool Batched = false, unsigned Block = AttentionThreads, bool Full = false, typename Selection>
__device__ __forceinline__ void score_tile(float* partials, const float* query, const __half2* raw,
                               const __half2* extra, unsigned heads, unsigned raw_rows,
                               unsigned all_rows, const RotaryPairs& forward, float scale, const Selection& selection) {
    // Multiple heads share each KV conversion only for complete blocks.
    // All waves cooperate on the KV load, including those in a partial block.
    static_assert(Block % Q8Width == 0);
    constexpr unsigned Waves = Block / Q8Width;
    constexpr unsigned Pairs = AttentionPairs / Q8Width;
    static_assert(AttentionPairs % Q8Width == 0 && KeysPerTile <= Q8Width);
    __shared__ __half2 keys[KeysPerTile][AttentionPairs];
    const unsigned lane = threadIdx.x % Q8Width;
    const unsigned wave = threadIdx.x / Q8Width;
    const unsigned head = blockIdx.x * Waves * HeadsPerWave + wave;
    const unsigned first = blockIdx.y * KeysPerTile;
    const unsigned rows = Full ? KeysPerTile : min(KeysPerTile, all_rows - first);
#pragma unroll
    for (unsigned j = wave; j < KeysPerTile; j += Waves) {
        if (j >= rows) continue;
        const unsigned index = first + j;
        const auto* source = index < raw_rows ? raw + index * AttentionPairs
            : extra + selection(index - raw_rows) * AttentionPairs;
#pragma unroll
        for (unsigned i = lane; i < AttentionPairs; i += Q8Width) keys[j][i] = source[i];
    }
    __syncthreads();
    if (head >= heads) return;
    float2 rotated[HeadsPerWave][Pairs];
#pragma unroll
    for (unsigned h = 0; h < HeadsPerWave; ++h) {
        const auto* q = reinterpret_cast<const float2*>(query) + (head + h * Waves) * AttentionPairs;
#pragma unroll
        for (unsigned i = 0; i < Pairs; ++i) {
            const unsigned col = lane + i * Q8Width;
            rotated[h][i] = rotate_attention_pair(q[col], forward, 2 * col);
        }
    }
    // Keep the same FMA order and shuffle tree within each head.
    float logit[HeadsPerWave];
#pragma unroll
    for (unsigned h = 0; h < HeadsPerWave; ++h) logit[h] = -INFINITY;
#pragma unroll 2
    for (unsigned j = 0; j < rows; ++j) {
        float dot[HeadsPerWave]{};
#pragma unroll
        for (unsigned i = 0; i < Pairs; ++i) {
            const float2 k = __half22float2(keys[j][lane + i * Q8Width]);
#pragma unroll
            for (unsigned h = 0; h < HeadsPerWave; ++h) {
                dot[h] = fmaf(rotated[h][i].x, k.x, dot[h]);
                dot[h] = fmaf(rotated[h][i].y, k.y, dot[h]);
            }
        }
#pragma unroll
        for (unsigned h = 0; h < HeadsPerWave; ++h) {
#pragma unroll
            for (unsigned d = Q8Width / 2; d; d /= 2) dot[h] += attention_xor<Batched>(dot[h], d);
            if (lane == j) logit[h] = dot[h] * scale;
        }
    }
    float weight[HeadsPerWave];
#pragma unroll
    for (unsigned h = 0; h < HeadsPerWave; ++h) {
        float maximum = logit[h];
#pragma unroll
        for (unsigned d = Q8Width / 2; d; d /= 2) maximum = fmaxf(maximum, attention_xor<Batched>(maximum, d));
        weight[h] = lane < rows ? expf(logit[h] - maximum) : 0.0f;
        float denominator = weight[h];
#pragma unroll
        for (unsigned d = Q8Width / 2; d; d /= 2) denominator += attention_xor<Batched>(denominator, d);
        auto* tile = partials + (blockIdx.y * heads + head + h * Waves) * PartialStride;
        if (lane == 0) {
            tile[0] = maximum;
            tile[1] = denominator;
        }
    }
    float2 sums[HeadsPerWave][Pairs]{};
    auto accumulate = [&](unsigned j) {
        float w[HeadsPerWave];
#pragma unroll
        for (unsigned h = 0; h < HeadsPerWave; ++h) {
#if defined(__HIP__)
            if constexpr (Full)
                w[h] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(weight[h]), j));
            else
                w[h] = __shfl(weight[h], j, Q8Width);
#else
            w[h] = __shfl_sync(0xffffffffu, weight[h], j, Q8Width);
#endif
        }
#pragma unroll
        for (unsigned i = 0; i < Pairs; ++i) {
            const float2 v = __half22float2(keys[j][lane + i * Q8Width]);
#pragma unroll
            for (unsigned h = 0; h < HeadsPerWave; ++h) {
                sums[h][i].x = fmaf(w[h], v.x, sums[h][i].x);
                sums[h][i].y = fmaf(w[h], v.y, sums[h][i].y);
            }
        }
    };
    if constexpr (Full) {
        // One scalar broadcast per key. Keep the value FMA order unchanged.
#pragma unroll
        for (unsigned j = 0; j < KeysPerTile; ++j) accumulate(j);
    } else {
#pragma unroll 2
        for (unsigned j = 0; j < rows; ++j) accumulate(j);
    }
#pragma unroll
    for (unsigned h = 0; h < HeadsPerWave; ++h) {
        auto* tile = partials + (blockIdx.y * heads + head + h * Waves) * PartialStride;
#pragma unroll
        for (unsigned i = 0; i < Pairs; ++i)
            reinterpret_cast<float2*>(tile + 2)[lane + i * Q8Width] = sums[h][i];
    }
}

template <unsigned HeadsPerWave = 1, typename Selection>
__global__ void attention_tile(float* partials, const float* query, const __half2* raw,
                               const __half2* extra, unsigned heads, unsigned raw_rows,
                               unsigned all_rows, RotaryPairs forward, float scale, const Selection selection) {
    score_tile<HeadsPerWave>(partials, query, raw, extra, heads, raw_rows, all_rows, forward, scale, selection);
}

__device__ __forceinline__ void merge_tiles(float* output, const float* partials, const float* sinks,
                                        unsigned heads, unsigned tiles, const RotaryPairs& inverse) {
    __shared__ float weights[(AttentionMaxScores + KeysPerTile - 1) / KeysPerTile];
    __shared__ float denominator;
    const unsigned tid = threadIdx.x;
    const unsigned h = blockIdx.x;
    const unsigned stride = heads * PartialStride;
    const auto* first = partials + h * PartialStride;
    // Rescale the tile partials to one maximum and count the sink once.
#if defined(__HIP__)
    // Fetch every tile statistic in parallel, then preserve the original
    // order of the maximum and denominator reductions in LDS.
    __shared__ float maxima[AttentionMaxScores / KeysPerTile];
    __shared__ float sums[AttentionMaxScores / KeysPerTile];
    __shared__ float maximum;
    if (tid < tiles) {
        maxima[tid] = first[tid * stride];
        sums[tid] = first[tid * stride + 1];
    }
    __syncthreads();
    if (tid == 0) {
        float m = sinks[h];
        for (unsigned i = 0; i < tiles; ++i) m = fmaxf(m, maxima[i]);
        maximum = m;
    }
    __syncthreads();
    if (tid < tiles) weights[tid] = expf(maxima[tid] - maximum);
    __syncthreads();
    if (tid == 0) {
        float sum = expf(sinks[h] - maximum);
        for (unsigned i = 0; i < tiles; ++i) sum = fmaf(weights[i], sums[i], sum);
        denominator = 1.0f / sum;
    }
    __syncthreads();
#else
    if (tid == 0) {
        const float sink = sinks[h];
        float maximum = sink;
        for (unsigned i = 0; i < tiles; ++i) maximum = fmaxf(maximum, first[i * stride]);
        float sum = expf(sink - maximum);
        for (unsigned i = 0; i < tiles; ++i) {
            const auto* tile = first + i * stride;
            weights[i] = expf(tile[0] - maximum);
            sum = fmaf(weights[i], tile[1], sum);
        }
        denominator = 1.0f / sum;
    }
    __syncthreads();
#endif
    float2 result{};
    for (unsigned i = 0; i < tiles; ++i) {
        const auto v = reinterpret_cast<const float2*>(first + i * stride + 2)[tid];
        result.x = fmaf(weights[i], v.x, result.x);
        result.y = fmaf(weights[i], v.y, result.y);
    }
    result.x *= denominator;
    result.y *= denominator;
    reinterpret_cast<float2*>(output)[h * AttentionPairs + tid] =
        rotate_attention_pair(result, inverse, 2 * tid);
}

__global__ void combine_attention_tiles(float* output, const float* partials, const float* sinks,
                                        unsigned heads, unsigned tiles, RotaryPairs inverse) {
    merge_tiles(output, partials, sinks, heads, tiles, inverse);
}

// Each query owns its causal window, rotary phases and range of partials.
constexpr unsigned QueryBatch = 8;
struct TileQueries {
    struct Row {
        RotaryPairs forward;
        AttentionSelection slots;
        unsigned start, rows, total;
    } row[QueryBatch];
};
struct TileResults {
    RotaryPairs inverse[QueryBatch];
    unsigned tiles[QueryBatch];
};

template <unsigned HeadsPerWave, unsigned Block = AttentionThreads, bool Full = false>
__global__ void score_queries(float* partials, const float* query, const __half2* raw,
                              const __half2* extra, unsigned heads, float scale,
#if defined(__HIP__)
                              TileQueries batch) {
#else
                              const __grid_constant__ TileQueries batch) {
#endif
    const unsigned i = blockIdx.z;
    const auto& p = batch.row[i];
    if (blockIdx.y * KeysPerTile >= p.total) return;
    score_tile<HeadsPerWave, true, Block, Full>(partials + i * gridDim.y * heads * PartialStride,
                  query + i * heads * AttentionWidth, raw + p.start * AttentionPairs, extra,
                  heads, p.rows, p.total, p.forward, scale, p.slots);
}

__global__ void merge_queries(float* output, const float* partials, const float* sinks,
                              unsigned heads, unsigned stride, TileResults batch) {
    const unsigned i = blockIdx.y;
    merge_tiles(output + i * heads * AttentionWidth, partials + i * stride * heads * PartialStride,
                sinks, heads, batch.tiles[i], batch.inverse[i]);
}
} // namespace
