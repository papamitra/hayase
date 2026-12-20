#pragma once

namespace {
constexpr unsigned AttentionWidth = 512;
constexpr unsigned AttentionThreads = 256;
constexpr unsigned AttentionRotaryWidth = 64;
constexpr unsigned AttentionMaxRows = 517;
constexpr unsigned AttentionMaxScores = 128 + 512;

struct RotaryPairs {
    float val[AttentionRotaryWidth];
};

__device__ float rms_inverse_scale(const float* squares, unsigned width, float epsilon) {
    // Reduce the individually rounded squares in the same order as the CPU.
    float sum = -0.0f;
    for (unsigned i = 0; i < width; ++i) sum = __fadd_rn(sum, squares[i]);
    const float mean = static_cast<float>(static_cast<double>(sum) / width);
    const float root = static_cast<float>(sqrt(static_cast<double>(__fadd_rn(mean, epsilon))));
    return static_cast<float>(1.0 / static_cast<double>(root));
}

__device__ float2 rotate_attention_pair(float2 pair, const RotaryPairs& phases, unsigned feature) {
    if (feature < AttentionWidth - AttentionRotaryWidth) return pair;
    const unsigned i = feature - (AttentionWidth - AttentionRotaryWidth);
    const float sine = phases.val[i];
    const float cosine = phases.val[i + 1];
    return make_float2(
        __fsub_rn(__fmul_rn(pair.x, cosine), __fmul_rn(pair.y, sine)),
        __fadd_rn(__fmul_rn(pair.x, sine), __fmul_rn(pair.y, cosine)));
}

template <bool Normalize, typename Cache>
__device__ __forceinline__ void store_attention_value(Cache* keys, Cache* values, const float* row,
    unsigned capacity, unsigned index, const RotaryPairs& phases, bool rotate,
    const float* weights, float epsilon) {
    const unsigned feature = threadIdx.x * 2;
    auto pair = reinterpret_cast<const float2*>(row)[threadIdx.x];
    if constexpr (Normalize) {
        __shared__ float squares[AttentionWidth];
        __shared__ float scale;
        squares[feature] = __fmul_rn(pair.x, pair.x);
        squares[feature + 1] = __fmul_rn(pair.y, pair.y);
        __syncthreads();
        if (threadIdx.x == 0) scale = rms_inverse_scale(squares, AttentionWidth, epsilon);
        __syncthreads();
        pair.x = __fmul_rn(pair.x, __fmul_rn(weights[feature], scale));
        pair.y = __fmul_rn(pair.y, __fmul_rn(weights[feature + 1], scale));
    }
    if (rotate) pair = rotate_attention_pair(pair, phases, feature);
    // Retain three 128-row windows for two checkpoints and a tail.
    // Only the first window needs a mirror to read across the wrap.
    constexpr unsigned Ring = 384;
    constexpr unsigned LocalRows = 517;
    const bool ring = Normalize && capacity > 512;
    if (ring) {
        capacity = LocalRows;
        index %= Ring;
    }
    auto* value = values + index * AttentionWidth;
    if constexpr (sizeof(Cache) == sizeof(__half)) {
        const __half2 packed = __floats2half2_rn(pair.x, pair.y);
        if (keys != nullptr) {
            keys[feature * capacity + index] = __low2half(packed);
            keys[(feature + 1) * capacity + index] = __high2half(packed);
        }
        reinterpret_cast<__half2*>(value)[threadIdx.x] = packed;
        if (ring && index < LocalRows - Ring) {
            if (keys != nullptr) {
                keys[feature * capacity + index + Ring] = __low2half(packed);
                keys[(feature + 1) * capacity + index + Ring] = __high2half(packed);
            }
            reinterpret_cast<__half2*>(value + Ring * AttentionWidth)[threadIdx.x] = packed;
        }
    } else {
        keys[feature * capacity + index] = pair.x;
        keys[(feature + 1) * capacity + index] = pair.y;
        reinterpret_cast<float2*>(value)[threadIdx.x] = pair;
        if (ring && index < LocalRows - Ring) {
            keys[feature * capacity + index + Ring] = pair.x;
            keys[(feature + 1) * capacity + index + Ring] = pair.y;
            reinterpret_cast<float2*>(value + Ring * AttentionWidth)[threadIdx.x] = pair;
        }
    }
}

template <bool Normalize, typename Cache>
__global__ void store_attention_row(Cache* keys, Cache* values, const float* row,
    unsigned capacity, unsigned index, RotaryPairs phases, bool rotate,
    const float* weights, float epsilon) {
    const unsigned i = blockIdx.x;
    store_attention_value<Normalize>(keys, values, row + i * AttentionWidth, capacity, index + i,
                                     phases, rotate, weights, epsilon);
}

// Match MAX_KV_STORE_ROWS. A wider HIP batch amortizes the ring write
// and the two attention launches across more causal windows.
#if defined(__HIP__)
constexpr unsigned AttentionStoreRows = 16;
#else
constexpr unsigned AttentionStoreRows = 8;
#endif
struct RotaryBatch {
    RotaryPairs rows[AttentionStoreRows];
};

template <typename Cache>
__global__ void store_attention_rows(Cache* keys, Cache* values, const float* rows,
    unsigned capacity, unsigned start, RotaryBatch phases, const float* weights, float epsilon) {
    const unsigned i = blockIdx.x;
    store_attention_value<true>(keys, values, rows + i * AttentionWidth, capacity, start + i,
                                phases.rows[i], true, weights, epsilon);
}

__device__ __forceinline__ float cache_to_float(float value) { return value; }
__device__ __forceinline__ float cache_to_float(__half value) { return __half2float(value); }

__device__ __forceinline__ float2 get_cache_pair(const float* values, unsigned lane) {
    return reinterpret_cast<const float2*>(values)[lane];
}
__device__ __forceinline__ float2 get_cache_pair(const __half* values, unsigned lane) {
    return __half22float2(reinterpret_cast<const __half2*>(values)[lane]);
}

template <typename Cache, unsigned ScoreCapacity>
__global__ void attention_heads(float* output, const float* query,
    const Cache* keys, const Cache* values, const Cache* compressed_keys,
    const Cache* compressed_values, const float* sink, unsigned rows, unsigned compressed,
    unsigned capacity, RotaryPairs forward, RotaryPairs inverse, float root_width) {
    __shared__ float rotated[AttentionWidth];
    __shared__ float scores[ScoreCapacity];
    __shared__ float maximum, normalizer;
    const unsigned lane = threadIdx.x;
    const unsigned feature = lane * 2;
    const unsigned head_offset = blockIdx.x * AttentionWidth;
    const auto* q = reinterpret_cast<const float2*>(query + head_offset);
    const auto pair = rotate_attention_pair(q[lane], forward, feature);
    rotated[feature] = pair.x;
    rotated[feature + 1] = pair.y;
    __syncthreads();

    const unsigned total = rows + compressed;
    const float head_sink = sink[blockIdx.x];
    for (unsigned j = lane; j < total; j += AttentionThreads) {
        const auto* key = j < rows ? keys + j : compressed_keys + (j - rows);
        // The sparse gather bank always has 512 rows, even with a longer
        // mirror for draft proposals in the local bank.
        const unsigned stride = j < rows ? capacity : min(capacity, 512u);
        float sum = -0.0f;
#pragma unroll 4
        for (unsigned i = 0; i < AttentionWidth; ++i) {
            sum = __fadd_rn(sum, __fmul_rn(cache_to_float(key[i * stride]), rotated[i]));
        }
        scores[j] = __fdiv_rn(sum, root_width);
        if constexpr (ScoreCapacity == AttentionThreads) break;
    }
    __syncthreads();
    if (lane == 0) {
        float max_score = head_sink;
        for (unsigned j = 0; j < total; ++j) max_score = fmaxf(max_score, scores[j]);
        maximum = max_score;
    }
    __syncthreads();
    for (unsigned j = lane; j < total; j += AttentionThreads) {
        scores[j] = expf(__fsub_rn(scores[j], maximum));
        if constexpr (ScoreCapacity == AttentionThreads) break;
    }
    __syncthreads();
    if (lane == 0) {
        float sum = expf(__fsub_rn(head_sink, maximum));
        for (unsigned j = 0; j < total; ++j) sum = __fadd_rn(sum, scores[j]);
        normalizer = sum;
    }
    __syncthreads();

    float a = 0.0f, b = 0.0f;
    for (unsigned j = 0; j < total; ++j) {
        const auto* row = j < rows ? values + j * AttentionWidth
                                    : compressed_values + (j - rows) * AttentionWidth;
        const auto value = get_cache_pair(row, lane);
        a = __fadd_rn(a, __fmul_rn(scores[j], value.x));
        b = __fadd_rn(b, __fmul_rn(scores[j], value.y));
    }
    auto result = make_float2(__fdiv_rn(a, normalizer), __fdiv_rn(b, normalizer));
    reinterpret_cast<float2*>(output + head_offset)[lane] =
        rotate_attention_pair(result, inverse, feature);
}
} // namespace
