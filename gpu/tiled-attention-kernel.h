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

__global__ void attention_tile(float* partials, const float* query, const __half2* raw,
                               const __half2* extra, unsigned heads, unsigned raw_rows,
                               unsigned all_rows, RotaryPairs forward, float scale) {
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
        const auto* source = index < raw_rows
            ? raw + index * AttentionPairs : extra + (index - raw_rows) * AttentionPairs;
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
}

__global__ void combine_attention_tiles(float* output, const float* partials, const float* sinks,
                                        unsigned heads, unsigned tiles, RotaryPairs inverse) {
    __shared__ float weights[(AttentionMaxScores + KeysPerTile - 1) / KeysPerTile];
    __shared__ float denominator;
    const unsigned tid = threadIdx.x;
    const unsigned h = blockIdx.x;
    const unsigned stride = heads * PartialStride;
    const auto* first = partials + h * PartialStride;
    // Rescale the tile partials to one maximum and count the sink once.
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
} // namespace
