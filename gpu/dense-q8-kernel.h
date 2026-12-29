#pragma once

namespace {
// Internal activation layout. HIP stores the sum of the quantized codes
// for Q5_K minima. CUDA retains the original Q8_1 half-precision sum.
struct DenseQ8Block {
    __half scale;
#if defined(__HIP__)
    int16_t total;
#else
    __half sum;
#endif
    uint32_t values[8];
};
static_assert(sizeof(DenseQ8Block) == 36);

__device__ __forceinline__ void store_dense_q8(float value, DenseQ8Block& packed, unsigned lane) {
    float largest = fabsf(value);
#if !defined(__HIP__)
    float sum = value;
#endif
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
        largest = fmaxf(largest, q8_xor(largest, distance));
#if !defined(__HIP__)
        sum += q8_xor(sum, distance);
#endif
    }
    const float scale = q8_1_scale(largest);
    const int8_t code = q8_1_value(value, scale);
    reinterpret_cast<int8_t*>(packed.values)[lane] = code;
#if defined(__HIP__)
    int total = code;
    for (unsigned distance = Q8Width / 2; distance; distance /= 2)
        total += q8_xor(total, distance);
#endif
    if (lane == 0) {
        packed.scale = __float2half_rn(scale);
#if defined(__HIP__)
        packed.total = static_cast<int16_t>(total);
#else
        packed.sum = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, sum)));
#endif
    }
}

__global__ void pack_dense_q8(const float* input, DenseQ8Block* packed, unsigned blocks) {
    const unsigned block = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    if (block >= blocks) return;
    const unsigned lane = threadIdx.x % Q8Width;
    store_dense_q8(input[block * Q8Width + lane], packed[block], lane);
}

// Expand four consecutive six-bit weights in one 32-bit register.
__device__ __forceinline__ uint32_t q6_four(const uint8_t* block, unsigned col) {
    const unsigned half = col / 128;
    const unsigned group = (col / 32) % 4;
    const unsigned lane = col % 32;
    const uint32_t low = le(block + half * 64 + (group % 2) * 32 + lane, 4);
    const uint32_t high = le(block + 128 + half * 32 + lane, 4);
    const uint32_t codes = ((low >> (4 * (group / 2))) & 0x0f0f0f0f)
                         | (((high >> (2 * group)) & 0x03030303) << 4);
    const uint32_t sign = ((~codes & 0x20202020) >> 5) * 224u;
    return (codes & 0x1f1f1f1f) | sign;
}

// One lane handles eight codes from each half of a Q4_K 64-element tile.
struct DenseQ8Q4Chunk {
    uint32_t first, second;
    KQuantScale quant[2];
    float scale, offset;
    unsigned group, lane;

    __device__ __forceinline__ float dot(const DenseQ8Block* input) const {
        float products = 0.0f;
        float minimum = 0.0f;
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned shift = 4 * i;
            const auto& x = input[group + i];
            const uint32_t a = x.values[lane];
            const uint32_t b = x.values[lane + 4];
            const int product = dot_four_bytes((second >> shift) & 0x0f0f0f0f, b,
                                dot_four_bytes((first >> shift) & 0x0f0f0f0f, a, 0));
            const int sum = dot_four_bytes(0x01010101, b, dot_four_bytes(0x01010101, a, 0));
            const float activation_scale = __half2float(x.scale);
            products += activation_scale * (product * int(quant[i].scale));
            minimum += activation_scale * (sum * int(quant[i].offset));
        }
        return scale * products - offset * minimum;
    }
};

__device__ __forceinline__ DenseQ8Q4Chunk dense_q8_q4_chunk(const uint8_t* weight, unsigned chunk) {
    const unsigned group = (chunk / 4) * 2;
    const unsigned lane = chunk % 4;
    const auto* codes = weight + 16 + group * 16 + lane * 4;
    return {
        le(codes, 4), le(codes + 16, 4),
        {get_k_quant_scale(weight + 4, group), get_k_quant_scale(weight + 4, group + 1)},
        half_value(weight), half_value(weight + 2), group, lane,
    };
}

struct DenseQ8WeightChunk {
    uint32_t first, second;
    float scale;

    __device__ __forceinline__ float accumulate(const DenseQ8Block& activation, unsigned i, float sum) const {
        const int dot = dot_four_bytes(second, activation.values[i + 1],
                         dot_four_bytes(first, activation.values[i], 0));
        return fmaf(float(dot), scale * __half2float(activation.scale), sum);
    }
};

// Q5_K adds an independent offset per 32 weights. Keep both integer
// dot products local to the same eight columns as the Q6_K reduction.
struct DenseQ5Chunk {
    uint32_t first, second;
    float scale, offset;

    __device__ __forceinline__ float accumulate(const DenseQ8Block& x, unsigned i, float sum) const {
        const unsigned a = x.values[i], b = x.values[i + 1];
        const int dot = dot_four_bytes(second, b, dot_four_bytes(first, a, 0));
        const int total = dot_four_bytes(0x01010101u, b, dot_four_bytes(0x01010101u, a, 0));
        return fmaf(scale * dot - offset * total, __half2float(x.scale), sum);
    }
};

template <unsigned Kind, unsigned Elements>
__device__ __forceinline__ auto dense_q8_weight_chunk(const uint8_t* block, unsigned column) {
    const unsigned col = column % Elements;
    if constexpr (Kind == 8) {
        const auto* values = block + 2 + col;
        return DenseQ8WeightChunk{le(values, 4), le(values + 4, 4), half_value(block)};
    } else if constexpr (Kind == 13) {
        const unsigned group = col / 32;
        const auto sm = get_k_quant_scale(block + 4, group);
        const auto four = [&](unsigned lane) {
            const unsigned low = le(block + 48 + (group / 2) * 32 + lane, 4);
            const unsigned high = le(block + 16 + lane, 4);
            return ((low >> (4 * (group % 2))) & 0x0f0f0f0fu) |
                   (((high >> group) & 0x01010101u) << 4);
        };
        return DenseQ5Chunk{four(col % 32), four(col % 32 + 4),
                            half_value(block) * sm.scale, half_value(block + 2) * sm.offset};
    } else {
        return DenseQ8WeightChunk{q6_four(block, col), q6_four(block, col + 4),
                                  half_value(block + 208) * int8_t(block[192 + col / 16])};
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Pair = false, bool SharedWeights = false>
__global__ void grouped_dense_q8(const uint8_t* weights, const DenseQ8Block* inputs,
    float* output, unsigned rows, unsigned columns, const uint8_t* alt_weights = nullptr,
    float* alt_output = nullptr, unsigned alt_rows = 0) {
    unsigned block = blockIdx.x;
    unsigned group = blockIdx.y;
    if constexpr (Pair) {
        const unsigned first_blocks = (rows - 1) / Q8Waves + 1;
        if (block >= first_blocks) {
            block -= first_blocks;
            rows = alt_rows;
            weights = alt_weights;
            output = alt_output;
        }
        group = 0;
    }
    const unsigned row = block * Q8Waves + threadIdx.x / Q8Width;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const auto index = uint64_t(group) * rows + row;
    const auto* weights_row = weights + (SharedWeights ? row : index) * (columns / Elements) * Bytes;
    const auto* input = inputs + uint64_t(group) * (columns / Q8Width);
    float sum = 0.0f;
    if constexpr (Kind == 12) {
        constexpr unsigned ChunksPerBlock = 16;
#if defined(__HIP__)
#pragma unroll 2
#endif
        for (unsigned chunk = lane; chunk < (columns / 256) * ChunksPerBlock; chunk += Q8Width) {
            const unsigned block = chunk / ChunksPerBlock;
            const auto weights = dense_q8_q4_chunk(weights_row + block * Bytes, chunk % ChunksPerBlock);
            sum += weights.dot(input + block * 8);
        }
    } else {
#if defined(__HIP__)
#pragma unroll 2
#endif
        for (unsigned column = lane * 8; column < columns; column += Q8Width * 8) {
            const auto* block = weights_row + (column / Elements) * Bytes;
            const auto& activation = input[column / Q8Width];
            const unsigned i = (column % Q8Width) / 4;
            sum = dense_q8_weight_chunk<Kind, Elements>(block, column).accumulate(activation, i, sum);
        }
    }
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
        sum += q8_xor(sum, distance);
    }
    if (lane == 0) output[index] = sum;
}

// Share each weight fetch and unpack, keeping the single-input sum order on each row.
template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Shared = false>
__global__ void two_input_dense_q8(const uint8_t* weights, const DenseQ8Block* packed,
    float* first_output, float* second_output, unsigned rows, unsigned columns, unsigned tokens = 0) {
    const unsigned group = blockIdx.y;
    const unsigned row = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const auto index = uint64_t(group) * rows + row;
    const auto* weights_row = weights + (Shared ? row : index) * (columns / Elements) * Bytes;
    const auto* first = packed + uint64_t(group) * (columns / Q8Width);
    // For an odd shared batch, the last pair has only a left input.
    const bool paired = !Shared || group + gridDim.y < tokens;
    const auto* second = paired ? first + uint64_t(gridDim.y) * (columns / Q8Width) : first;
    float left = 0.0f, right = 0.0f;
    if constexpr (Kind == 12) {
        constexpr unsigned ChunksPerBlock = 16;
#if defined(__HIP__)
#pragma unroll 2
#endif
        for (unsigned chunk = lane; chunk < (columns / 256) * ChunksPerBlock; chunk += Q8Width) {
            const unsigned block = chunk / ChunksPerBlock;
            const auto weights = dense_q8_q4_chunk(weights_row + block * Bytes, chunk % ChunksPerBlock);
            left += weights.dot(first + block * 8);
            right += weights.dot(second + block * 8);
        }
    } else {
#if defined(__HIP__)
#pragma unroll 2
#endif
        for (unsigned column = lane * 8; column < columns; column += Q8Width * 8) {
            const auto* block = weights_row + (column / Elements) * Bytes;
            const auto chunk = dense_q8_weight_chunk<Kind, Elements>(block, column);
            const unsigned i = (column % Q8Width) / 4;
            left = chunk.accumulate(first[column / Q8Width], i, left);
            right = chunk.accumulate(second[column / Q8Width], i, right);
        }
    }
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
        left += q8_xor(left, distance);
        right += q8_xor(right, distance);
    }
    if (lane == 0) {
        first_output[index] = left;
        if (paired) second_output[index] = right;
    }
}
} // namespace

// A short verification window uses the same packed activations for Q_A
// and KV. Give each wave one row and select its matrix once per block.
template <unsigned Tile>
__global__ void query_kv_window(const DenseQ8Block* input, unsigned query_kind, unsigned kv_kind,
                                const uint8_t* query_weights, const uint8_t* kv_weights,
                                float* query, float* kv, unsigned query_rows, unsigned kv_rows,
                                unsigned columns) {
    const unsigned index = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    const bool second = index >= query_rows;
    const unsigned row = second ? index - query_rows : index;
    const unsigned rows = second ? kv_rows : query_rows;
    const bool q8 = (second ? kv_kind : query_kind) == 8;
    const unsigned stride = q8 ? (columns / 32) * 34 : (columns / 256) * 210;
    const auto* weights = (second ? kv_weights : query_weights) + uint64_t(row) * stride;
    float* output = second ? kv : query;
    const unsigned lane = threadIdx.x % Q8Width;
    float sums[Tile]{};
#pragma unroll 2
    for (unsigned col = lane * 8; col < columns; col += Q8Width * 8) {
        const auto chunk = q8
            ? dense_q8_weight_chunk<8, 32>(weights + (col / 32) * 34, col)
            : dense_q8_weight_chunk<14, 256>(weights + (col / 256) * 210, col);
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            const auto& x = input[i * (columns / Q8Width) + col / Q8Width];
            sums[i] = chunk.accumulate(x, (col % Q8Width) / 4, sums[i]);
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) {
        for (unsigned d = Q8Width / 2; d; d /= 2) sums[i] += q8_xor(sums[i], d);
        if (lane == 0) output[i * rows + row] = sums[i];
    }
}

#if defined(__HIP__)
// Q6_K stores eight adjacent low and high fields at offsets that need
// not be aligned to a uint2. Load each span once without assuming alignment.
__device__ __forceinline__ DenseQ8WeightChunk projection_q6(const uint8_t* block, unsigned col) {
    const unsigned half = col / 128, group = col / 32 % 4, lane = col % 32;
    uint2 low, high;
    __builtin_memcpy(&low, block + half * 64 + (group % 2) * 32 + lane, sizeof(low));
    __builtin_memcpy(&high, block + 128 + half * 32 + lane, sizeof(high));
    const auto unpack = [&](unsigned lo, unsigned hi) {
        const unsigned codes = ((lo >> (4 * (group / 2))) & 0x0f0f0f0fu)
                             | (((hi >> (2 * group)) & 0x03030303u) << 4);
        // [0,63] + 96 never carries between bytes. Flip the sign bit to
        // obtain four signed values in [-32,31] for the integer dot product.
        return (codes + 0x60606060u) ^ 0x80808080u;
    };
    return {unpack(low.x, high.x), unpack(low.y, high.y),
            half_value(block + 208) * int8_t(block[192 + col / 16])};
}

template <unsigned Kind, unsigned Columns, unsigned Tile>
constexpr unsigned ProjectionOutputs = Kind == 14 ? (Tile == 2 ? 2 : 4)
        : Columns == 1280 ? (Tile >= 3 && Tile <= 5 ? 4 : 2) : (Tile <= 3 ? 1 : 2);

// Q_B and O_B have the same number of weights. Keep offsets within
// one matrix and the activation stride known at compile time.
template <unsigned Kind, unsigned Columns, unsigned Tile>
__global__ void short_dense_projection(const uint8_t* weights, const DenseQ8Block* input, float* output) {
    static_assert((Kind == 13 || Kind == 14) && (Columns == 1280 || Columns == 8192));
    constexpr unsigned Rows = Columns == 1280 ? 32768 : 5120;
    constexpr unsigned Blocks = Columns / 256, Bytes = Kind == 13 ? 176 : 210;
    constexpr unsigned Outputs = ProjectionOutputs<Kind, Columns, Tile>;
    static_assert(Rows % (Outputs * Q8Waves) == 0);
    const unsigned row = (blockIdx.x * Q8Waves + threadIdx.x / Q8Width) * Outputs;
    const unsigned lane = threadIdx.x % Q8Width;
    weights += row * Blocks * Bytes;
    float sums[Outputs][Tile]{};
    constexpr unsigned Unroll = Kind == 13 && Columns == 8192 ? 2 : 1;
#pragma unroll Unroll
    for (unsigned b = 0; b < Blocks; ++b) {
        decltype(dense_q8_weight_chunk<Kind, 256>(weights, 0)) chunks[Outputs];
#pragma unroll
        for (unsigned r = 0; r < Outputs; ++r) {
            const auto* w = weights + (r * Blocks + b) * Bytes;
            if constexpr (Kind == 14) chunks[r] = projection_q6(w, lane * 8);
            else chunks[r] = dense_q8_weight_chunk<Kind, 256>(w, lane * 8);
        }
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            const auto& x = input[(i * Blocks + b) * 8 + lane / 4];
#pragma unroll
            for (unsigned r = 0; r < Outputs; ++r)
                sums[r][i] = chunks[r].accumulate(x, lane % 4 * 2, sums[r][i]);
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) {
        for (unsigned d = Q8Width / 2; d; d /= 2) {
#pragma unroll
            for (unsigned r = 0; r < Outputs; ++r) sums[r][i] += q8_xor(sums[r][i], d);
        }
        if (!lane) {
#pragma unroll
            for (unsigned r = 0; r < Outputs; ++r) output[i * Rows + row + r] = sums[r][i];
        }
    }
}

// Q8_0 fits four outputs per wave. Q6_K needs more registers to unpack,
// so keep two. Preserve the column order and shuffle tree of two_input_dense_q8.
template <unsigned Kind, unsigned Elements, unsigned Bytes, unsigned Outputs, unsigned Tile = 8, bool Pack = false>
__global__ void window_dense_q8(const uint8_t* weights, const DenseQ8Block* input,
                                     float* output, unsigned rows, unsigned columns, unsigned tokens) {
    // For O_A each block owns a complete Q8 group. The launch requires
    // rows divisible by 32 so every wave reaches the shared barrier.
    constexpr unsigned Waves = Pack ? Q8Width / Outputs : Q8Waves;
    __shared__ float tile[Pack ? Tile : 1][Pack ? Q8Width : 1];
    const unsigned row = Outputs * (blockIdx.x * Waves + threadIdx.x / Q8Width);
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const unsigned group = blockIdx.y;
    const unsigned first = blockIdx.z * Tile * gridDim.y + group;
    const unsigned remaining = tokens - blockIdx.z * Tile;
    const unsigned stride = (columns / Elements) * Bytes;
    const auto* w = weights + (uint64_t(group) * rows + row) * stride;
    float sums[Outputs][Tile]{};
    for (unsigned col = lane * 8; col < columns; col += Q8Width * 8) {
        const unsigned offset = (col / Elements) * Bytes;
        decltype(dense_q8_weight_chunk<Kind, Elements>(w, col)) chunks[Outputs];
#pragma unroll
        for (unsigned r = 0; r < Outputs; ++r)
            chunks[r] = dense_q8_weight_chunk<Kind, Elements>(w + r * stride + offset, col);
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            const auto& x = input[(first + (i < remaining ? i : 0) * gridDim.y) * (columns / Q8Width) + col / Q8Width];
#pragma unroll
            for (unsigned r = 0; r < Outputs; ++r)
                sums[r][i] = chunks[r].accumulate(x, (col % Q8Width) / 4, sums[r][i]);
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) {
        for (unsigned d = Q8Width / 2; d; d /= 2) {
#pragma unroll
            for (unsigned r = 0; r < Outputs; ++r) sums[r][i] += q8_xor(sums[r][i], d);
        }
        if (lane == 0 && i < remaining) {
            auto* dst = Pack ? tile[i] + row % Q8Width : output + (first + i * gridDim.y) * rows + row;
#pragma unroll
            for (unsigned r = 0; r < Outputs; ++r) dst[r] = sums[r][i];
        }
    }
    if constexpr (Pack) {
        __syncthreads();
        const unsigned i = threadIdx.x / Q8Width;
        if (i < Tile && i < remaining) {
            const unsigned index = (first + i * gridDim.y) * (rows / Q8Width) + blockIdx.x;
            store_dense_q8(tile[i][lane], reinterpret_cast<DenseQ8Block*>(output)[index], lane);
        }
    }
}
#endif
