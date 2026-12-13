#pragma once

namespace {
constexpr unsigned HeadsPerTile = 4;
#if defined(__HIP__)
constexpr unsigned KeysPerTile = 16;
#else
// GB10 can stage 32 rows and four queries in one block. This halves the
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
template <unsigned HeadsPerWave = 1, typename Selection>
__device__ __forceinline__ void score_tile(float* partials, const float* query, const __half2* raw,
                               const __half2* extra, unsigned heads, unsigned raw_rows,
                               unsigned all_rows, const RotaryPairs& forward, float scale, const Selection& selection) {
#if defined(__HIP__)
    // Pair heads on long sequences to share each KV conversion. Dispatch
    // pairs only for complete blocks, so neither head can be out of bounds.
    // All waves cooperate on the KV load, including those in a partial block.
    constexpr unsigned Waves = AttentionThreads / Q8Width;
    constexpr unsigned Pairs = AttentionPairs / Q8Width;
    static_assert(AttentionPairs % Q8Width == 0 && KeysPerTile <= Q8Width);
    __shared__ __half2 keys[KeysPerTile][AttentionPairs];
    const unsigned lane = threadIdx.x % Q8Width;
    const unsigned wave = threadIdx.x / Q8Width;
    const unsigned head = blockIdx.x * Waves * HeadsPerWave + wave;
    const unsigned first = blockIdx.y * KeysPerTile;
    const unsigned rows = min(KeysPerTile, all_rows - first);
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
            for (unsigned d = Q8Width / 2; d; d /= 2) dot[h] += q8_xor(dot[h], d);
            if (lane == j) logit[h] = dot[h] * scale;
        }
    }
    float weight[HeadsPerWave];
#pragma unroll
    for (unsigned h = 0; h < HeadsPerWave; ++h) {
        float maximum = logit[h];
        for (unsigned d = Q8Width / 2; d; d /= 2) maximum = fmaxf(maximum, q8_xor(maximum, d));
        weight[h] = lane < rows ? expf(logit[h] - maximum) : 0.0f;
        float denominator = weight[h];
        for (unsigned d = Q8Width / 2; d; d /= 2) denominator += q8_xor(denominator, d);
        auto* tile = partials + (blockIdx.y * heads + head + h * Waves) * PartialStride;
        if (lane == 0) {
            tile[0] = maximum;
            tile[1] = denominator;
        }
    }
    float2 sums[HeadsPerWave][Pairs]{};
#pragma unroll 2
    for (unsigned j = 0; j < rows; ++j) {
        float w[HeadsPerWave];
#pragma unroll
        for (unsigned h = 0; h < HeadsPerWave; ++h) w[h] = __shfl(weight[h], j, Q8Width);
#pragma unroll
        for (unsigned i = 0; i < Pairs; ++i) {
            const float2 v = __half22float2(keys[j][lane + i * Q8Width]);
#pragma unroll
            for (unsigned h = 0; h < HeadsPerWave; ++h) {
                sums[h][i].x = fmaf(w[h], v.x, sums[h][i].x);
                sums[h][i].y = fmaf(w[h], v.y, sums[h][i].y);
            }
        }
    }
#pragma unroll
    for (unsigned h = 0; h < HeadsPerWave; ++h) {
        auto* tile = partials + (blockIdx.y * heads + head + h * Waves) * PartialStride;
#pragma unroll
        for (unsigned i = 0; i < Pairs; ++i)
            reinterpret_cast<float2*>(tile + 2)[lane + i * Q8Width] = sums[h][i];
    }
#else
    __shared__ __half2 keys[KeysPerTile][AttentionPairs];
    __shared__ float2 queries[HeadsPerTile][AttentionPairs];
    __shared__ float logits[HeadsPerTile][KeysPerTile];
    const unsigned thread = threadIdx.x;
    const unsigned lane = thread % Q8Width;
    const unsigned first_head = blockIdx.x * HeadsPerTile;
    const unsigned first_row = blockIdx.y * KeysPerTile;
    const unsigned rows = min(KeysPerTile, all_rows - first_row);
    const auto* q = reinterpret_cast<const float2*>(query) + first_head * AttentionPairs;
    for (unsigned j = 0; j < rows; ++j) {
        const unsigned index = first_row + j;
        const __half2* source;
        if (index < raw_rows) {
            source = raw + index * AttentionPairs;
        } else {
            const unsigned slot = selection(index - raw_rows);
            source = extra + slot * AttentionPairs;
        }
        keys[j][thread] = source[thread];
    }
#pragma unroll
    for (unsigned h = 0; h < HeadsPerTile; ++h) {
        queries[h][thread] = rotate_attention_pair(q[h * AttentionPairs + thread], forward, thread * 2);
    }
    __syncthreads();
    // A wave scores one query head against one row of the shared KV tile.
    for (unsigned work = thread / Q8Width; work < HeadsPerTile * KeysPerTile; work += AttentionThreads / Q8Width) {
        const unsigned h = work / KeysPerTile;
        const unsigned j = work % KeysPerTile;
        if (j >= rows) continue;
        float dot = 0.0f;
#pragma unroll
        for (unsigned i = lane; i < AttentionPairs; i += Q8Width) {
            const float2 k = __half22float2(keys[j][i]);
            const float2 x = queries[h][i];
            dot = fmaf(x.x, k.x, dot);
            dot = fmaf(x.y, k.y, dot);
        }
        for (unsigned stride = Q8Width / 2; stride; stride /= 2) dot += q8_xor(dot, stride);
        if (lane == 0) logits[h][j] = dot * scale;
    }
    __syncthreads();
    auto* tile = partials + (blockIdx.y * heads + first_head) * PartialStride;
    if (thread < HeadsPerTile * Q8Width) {
        const unsigned h = thread / Q8Width;
        const float logit = lane < rows ? logits[h][lane] : -INFINITY;
        float maximum = logit;
        for (unsigned stride = Q8Width / 2; stride; stride /= 2)
            maximum = fmaxf(maximum, q8_xor(maximum, stride));
        const float weight = lane < rows ? expf(logit - maximum) : 0.0f;
        if (lane < rows) logits[h][lane] = weight;
        float sum = weight;
        for (unsigned stride = Q8Width / 2; stride; stride /= 2) sum += q8_xor(sum, stride);
        if (lane == 0) {
            tile[h * PartialStride] = maximum;
            tile[h * PartialStride + 1] = sum;
        }
    }
    __syncthreads();
    float2 sums[HeadsPerTile]{};
    for (unsigned j = 0; j < rows; ++j) {
        const float2 v = __half22float2(keys[j][thread]);
#pragma unroll
        for (unsigned h = 0; h < HeadsPerTile; ++h) {
            const float weight = logits[h][j];
            sums[h].x = fmaf(weight, v.x, sums[h].x);
            sums[h].y = fmaf(weight, v.y, sums[h].y);
        }
    }
#pragma unroll
    for (unsigned h = 0; h < HeadsPerTile; ++h) {
        reinterpret_cast<float2*>(tile + h * PartialStride + 2)[thread] = sums[h];
    }
#endif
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
    score_tile<2>(partials + i * gridDim.y * heads * PartialStride,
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
