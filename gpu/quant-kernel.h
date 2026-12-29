#pragma once

#include <stdint.h>

#include "ggml-codebooks.h"

struct ExpertBatchItem {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    float scale;
};

struct PrefillExpertUse {
    unsigned token;
    unsigned slot;
    float scale;
};

namespace {
constexpr unsigned Threads = 128;
constexpr unsigned MaxExpertBatch = 6;

struct ExpertBatch {
    ExpertBatchItem items[MaxExpertBatch];
};

constexpr unsigned WaveLanes = 32;
constexpr unsigned WavesPerBlock = Threads / WaveLanes;
static_assert(WavesPerBlock == 4);

__device__ float reduce_wave32(float sum, unsigned lane) {
#if defined(__HIP__) && defined(__gfx1201__)
    // Adapted from ROCm/plasm 0a5e0404, arch/gfx1201/engines/qwen4/kernels/
    // k_gemv_bf16.asm (BF_DPP_RED), MIT, see LICENSE.plasm. Do the cross-row
    // exchange first to preserve Hayase's descending XOR summation tree.
    // Volatile keeps all lanes active before the lane-zero store.
    sum += __int_as_float(__builtin_amdgcn_permlanex16(
        0, __float_as_int(sum), 0x76543210, 0xfedcba98, false, false));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:8" : "+v"(sum));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4" : "+v"(sum));
    asm volatile("v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1]" : "+v"(sum));
    asm volatile("v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2]" : "+v"(sum));
    return sum;
#else
    for (unsigned stride = WaveLanes / 2; stride; stride /= 2) {
#if defined(__HIP__)
        const float other = __shfl_down(sum, stride, WaveLanes);
#else
        const float other = __shfl_down_sync(0xffffffffu, sum, stride, WaveLanes);
#endif
        if (lane < stride) sum += other;
    }
    return sum;
#endif
}

__device__ uint32_t le(const uint8_t* data, unsigned bytes) {
#if !defined(__HIP__)
    // CUDA allocations and cached matrix offsets are aligned. Every supported
    // GGUF block and every field read here is halfword-aligned. A 32-bit
    // load would be misaligned on every other 34-byte Q8_0 block.
    const auto* words = reinterpret_cast<const uint16_t*>(data);
    if (bytes == 2) return words[0];
    if (bytes == 4) return words[0] | (uint32_t(words[1]) << 16);
#endif
    uint32_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) value |= uint32_t(data[i]) << (8 * i);
    return value;
}

__device__ float half_value(const uint8_t* data) {
    return __half2float(__ushort_as_half(le(data, 2)));
}

__device__ float signed_grid(uint64_t grid, unsigned index, unsigned signs) {
    const auto value = float((grid >> (8 * index)) & 255);
    return ((signs >> index) & 1) ? -value : value;
}

struct KQuantScale {
    unsigned scale, offset;
};

__device__ __forceinline__ KQuantScale get_k_quant_scale(const uint8_t* packed, unsigned group) {
    if (group < 4) return {unsigned(packed[group] & 63), unsigned(packed[group + 4] & 63)};
    return {
        unsigned((packed[group + 4] & 15) | ((packed[group - 4] >> 6) << 4)),
        unsigned((packed[group + 4] >> 4) | ((packed[group] >> 6) << 4)),
    };
}

__device__ __forceinline__ float k_quant_weight(float base, float delta, const uint8_t* packed,
                                               unsigned group, unsigned value) {
    const auto scale = get_k_quant_scale(packed, group);
    return base * scale.scale * value - delta * scale.offset;
}

// IQ1_M splits the FP16 multiplier across four scale words. Each pair
// of eight-value codes has its own odd scale and two independent shifts.
// Layout: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L2614-L2666
struct Iq1Group {
    unsigned code;
    bool negative;
    float scale;
};

template <unsigned Kind>
__device__ __forceinline__ Iq1Group iq1_group(const uint8_t* b, unsigned group) {
    if constexpr (Kind == 19) {
#if defined(__HIP__)
        // IQ1_S has a 50-byte stride. Both fields stay halfword aligned.
        const auto* words = reinterpret_cast<const uint16_t*>(b);
        const unsigned high = words[17 + group / 4];
        const float scale = __half2float(__ushort_as_half(words[0]));
#else
        const unsigned high = le(b + 34 + 2 * (group / 4), 2);
        const float scale = half_value(b);
#endif
        return {b[2 + group] | (((high >> (3 * (group % 4))) & 7) << 8),
                bool(high & 0x8000), scale * (2 * ((high >> 12) & 7) + 1)};
    } else {
        const unsigned a = le(b + 48, 4), c = le(b + 52, 4);
        const unsigned bits = ((a >> 12) & 15) | ((a >> 24) & 0xf0) |
                              ((c >> 4) & 0xf00) | ((c >> 16) & 0xf000);
        const unsigned high = b[32 + group / 2] >> (4 * (group % 2));
        const unsigned word = (group < 16 ? a : c) >> (16 * ((group / 8) % 2));
        const unsigned scale = (word >> (3 * ((group / 2) % 4))) & 7;
        return {b[group] | ((high & 7) << 8), bool(high & 8),
                __half2float(__ushort_as_half(bits)) * (2 * scale + 1)};
    }
}

// GGML MXFP4 stores 32 E2M1 values with one E8M0 exponent.
// Use twice the magnitude in the byte dot and halve the scale.
__device__ __forceinline__ float mx_scale(unsigned exponent) {
    return __uint_as_float(exponent < 2 ? (0x00200000u << exponent) : ((exponent - 1) << 23));
}

__device__ __forceinline__ int mx_level(const uint8_t* b, unsigned i) {
    const unsigned nibble = b[1 + (i % 16)] >> (4 * (i / 16));
    constexpr int magnitude[] = {0, 1, 2, 3, 4, 6, 8, 12};
    const int value = magnitude[nibble & 7];
    return nibble & 8 ? -value : value;
}

// Offsets follow ggml-common.h; one thread decodes just the scalar it consumes.
template <unsigned Kind>
__device__ float unpack(const uint8_t* b, unsigned i) {
    if constexpr (Kind == 0) return __uint_as_float(le(b, 4));
    if constexpr (Kind == 1) return half_value(b);
    if constexpr (Kind == 30) return __uint_as_float(le(b, 2) << 16);
    if constexpr (Kind == 39) return mx_scale(b[0]) * mx_level(b, i);
    if constexpr (Kind == 8) return half_value(b) * int8_t(b[2 + i]);

    if constexpr (Kind == 20) {
        // GGML IQ4_NL pairs the first and second halves of a 32-value block.
        constexpr int8_t levels[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        const unsigned code = (b[2 + i % 16] >> (4 * (i / 16))) & 15;
        return half_value(b) * levels[code];
    }

    const auto group = i / 32;
    const auto lane = i % 32;
    const auto sub = lane / 8;
    const auto element = lane % 8;
    if constexpr (Kind == 10) {
        const auto sm = b[i / 16];
        const auto q = (b[16 + (i / 128) * 32 + lane] >> (2 * (group % 4))) & 3;
        return half_value(b + 80) * (sm & 15) * q - half_value(b + 82) * (sm >> 4);
    }
    if constexpr (Kind == 12) {
        const unsigned q = (b[16 + (group / 2) * 32 + lane] >> (4 * (group % 2))) & 15;
        return k_quant_weight(half_value(b), half_value(b + 2), b + 4, group, q);
    }
    if constexpr (Kind == 13) {
        const auto low = (b[48 + (group / 2) * 32 + lane] >> (4 * (group % 2))) & 15;
        const auto high = (b[16 + lane] >> group) & 1;
        return k_quant_weight(half_value(b), half_value(b + 2), b + 4, group, low | (high << 4));
    }
    if constexpr (Kind == 14) {
        const auto low = (b[(i / 128) * 64 + (group % 2) * 32 + lane] >> (4 * ((group % 4) / 2))) & 15;
        const auto high = (b[128 + (i / 128) * 32 + lane] >> (2 * (group % 4))) & 3;
        return half_value(b + 208) * int8_t(b[192 + i / 16]) * (int(low | (high << 4)) - 32);
    }
    if constexpr (Kind == 16) {
        const auto* packed = b + 2 + 8 * group;
        const auto aux = le(packed + 4, 4);
        const auto signs = ksigns_iq2xs[(aux >> (7 * sub)) & 127];
        const float scale = half_value(b) * (0.5f + (aux >> 28)) * 0.25f;
        return scale * signed_grid(iq2xxs_grid[packed[sub]], element, signs);
    }
    if constexpr (Kind == 17) {
        const auto packed = le(b + 2 + 2 * (i / 8), 2);
        const auto scale_nibble = (b[66 + group] >> (4 * (lane / 16))) & 15;
        const float scale = half_value(b) * (0.5f + scale_nibble) * 0.25f;
        return scale * signed_grid(iq2xs_grid[packed & 511], element, ksigns_iq2xs[packed >> 9]);
    }
    if constexpr (Kind == 18) {
        const auto aux = le(b + 66 + 4 * group, 4);
        const auto signs = ksigns_iq2xs[(aux >> (7 * sub)) & 127];
        const auto grid = iq3xxs_grid[b[2 + i / 4]];
        const float scale = half_value(b) * (0.5f + (aux >> 28)) * 0.5f;
        const auto magnitude = (grid >> (8 * (element % 4))) & 255;
        return scale * magnitude * (((signs >> element) & 1) ? -1.0f : 1.0f);
    }
    if constexpr (Kind == 19 || Kind == 29) {
        const auto [code, negative, scale] = iq1_group<Kind>(b, i / 8);
#if defined(__HIP__)
        const int level = int((iq1s_grid[code].selectors >> (element * 8)) & 3) - 1;
#else
        const int level = int((iq1s_grid[code].selectors >> (element * 4)) & 3) - 1;
#endif
        const float shift = negative ? -0.125f : 0.125f;
        return scale * (level + shift);
    }
    if constexpr (Kind == 22) {
        const auto code = b[2 + i / 8] | (((b[66 + group] >> (2 * sub)) & 3) << 8);
        const auto scale_nibble = (b[74 + group] >> (4 * (lane / 16))) & 15;
        const float scale = half_value(b) * (0.5f + scale_nibble) * 0.25f;
        return scale * signed_grid(iq2s_grid[code], element, b[34 + i / 8]);
    }
    return 0;
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool UnrollDense = false, unsigned Unroll = 4>
__device__ __forceinline__ void matvec_row(const uint8_t* row, const float* input, float* output,
                                          unsigned columns, bool accumulate) {
    __shared__ float partial[Threads];
    float sum = 0;
    if constexpr (UnrollDense) {
        static_assert(Elements == 1 && ((Kind == 0 && Bytes == 4) || (Kind == 30 && Bytes == 2)));
        // Issue more loads per loop while keeping the original FMA chain per thread.
#pragma unroll Unroll
        for (unsigned col = threadIdx.x; col < columns; col += Threads) {
            float value;
            if constexpr (Kind == 0) value = reinterpret_cast<const float*>(row)[col];
            else value = __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(row)[col]) << 16);
            sum = fmaf(value, input[col], sum);
        }
    } else {
        for (unsigned col = threadIdx.x; col < columns; col += Threads)
            sum = fmaf(unpack<Kind>(row + (col / Elements) * Bytes, col % Elements), input[col], sum);
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
#if defined(__HIP__) && defined(__gfx1201__)
    const unsigned lane = threadIdx.x;
    if (lane < WaveLanes) {
        // Combine the same partial sums as the first two stages of the block reduction.
        sum = (partial[lane] + partial[lane + 2 * WaveLanes])
            + (partial[lane + WaveLanes] + partial[lane + 3 * WaveLanes]);
        sum = reduce_wave32(sum, lane);
    }
    if (lane == 0) {
        if (accumulate) *output += sum;
        else *output = sum;
    }
#else
    for (unsigned stride = Threads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (accumulate) *output += partial[0];
        else *output = partial[0];
    }
#endif
}

#if defined(__HIP__)
// Short residual batches have too few rows to hide load latency.
// Issue more loads per iteration without changing the per-lane FMA order.
template <unsigned Unroll>
__global__ void residual_scores(const uint8_t* weights, const float* input, float* output) {
    constexpr unsigned columns = 20480;
    matvec_row<30, 1, 2, true, Unroll>(weights + blockIdx.x * columns * 2,
        input + blockIdx.y * columns, output + blockIdx.y * gridDim.x + blockIdx.x, columns, false);
}

// A single wave owns a 256-column F16 row. Four independent partials per
// lane reproduce the 128-thread kernel's FMA chains and reduction tree.
struct InlineRow256 {
    float values[256];
    __device__ float operator[](unsigned i) const { return values[i]; }
};

template<class Input>
__global__ void half_matvec_256(const uint16_t* weights, const Input input, float* output) {
    const unsigned lane = threadIdx.x % WaveLanes;
    const unsigned row = blockIdx.x * WavesPerBlock + threadIdx.x / WaveLanes;
    const auto* w = weights + uint64_t(row) * 256 + lane;
    float sums[WavesPerBlock];
#pragma unroll
    for (unsigned i = 0; i < WavesPerBlock; ++i) {
        const unsigned offset = WaveLanes * i;
        const float a = __half2float(__ushort_as_half(w[offset]));
        const float b = __half2float(__ushort_as_half(w[offset + Threads]));
        const float first = fmaf(a, input[lane + offset], 0.0f);
        sums[i] = fmaf(b, input[lane + offset + Threads], first);
    }
    const float sum = reduce_wave32((sums[0] + sums[2]) + (sums[1] + sums[3]), lane);
    if (lane == 0) output[row] = sum;
}
#endif

// Reuse dense weights across positions and inputs across output rows.
// Keep the scalar kernel's 128 FMA chains and reduction order per result.
template <unsigned Tile, unsigned Kind = 0, unsigned Rows = Tile, class Weight>
__global__ void dense_projection_tile(const Weight* weights, const float* input, float* output,
                                     unsigned columns, unsigned batch) {
    static_assert(Tile % WavesPerBlock == 0);
    const unsigned first = blockIdx.y * Tile;
    const unsigned row = (blockIdx.z * gridDim.x + blockIdx.x) * Rows;
    const unsigned t = threadIdx.x;
    float sums[Rows][Tile]{};
#pragma unroll 2
    for (unsigned col = t; col < columns; col += Threads) {
        float x[Tile];
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            const unsigned p = first + i < batch ? first + i : first;
            x[i] = input[(uint64_t(p) * gridDim.z + blockIdx.z) * columns + col];
        }
#pragma unroll
        for (unsigned j = 0; j < Rows; ++j) {
            const uint64_t index = uint64_t(row + j) * columns + col;
            float w;
            if constexpr (Kind == 8) {
                w = unpack<8>(weights + (index / 32) * 34, index % 32);
            } else if constexpr (Kind == 13) {
                w = unpack<13>(weights + (index / 256) * 176, index % 256);
            } else if constexpr (Kind == 14) {
                w = unpack<14>(weights + (index / 256) * 210, index % 256);
            } else if constexpr (sizeof(Weight) == 2) {
                w = __uint_as_float(uint32_t(weights[index]) << 16);
            } else {
                w = weights[index];
            }
#pragma unroll
            for (unsigned i = 0; i < Tile; ++i) sums[j][i] = fmaf(w, x[i], sums[j][i]);
        }
    }
    __shared__ float partial[Rows][Tile][Threads];
#pragma unroll
    for (unsigned j = 0; j < Rows; ++j) {
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) partial[j][i][t] = sums[j][i];
    }
    __syncthreads();
    const unsigned lane = t % WaveLanes;
#pragma unroll
    for (unsigned i = t / WaveLanes; i < Tile; i += WavesPerBlock) {
        if (first + i >= batch) return;
#pragma unroll
        for (unsigned j = 0; j < Rows; ++j) {
            const auto* v = partial[j][i] + lane;
            const float sum = reduce_wave32((v[0] + v[64]) + (v[32] + v[96]), lane);
            if (lane == 0) output[uint64_t(first + i) * (gridDim.z * gridDim.x * Rows) + row + j] = sum;
        }
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Grouped = false,
          bool UnrollDense = false, bool SharedWeights = false>
__global__ void packed_matvec(const uint8_t* weights, const float* input, float* output,
                              unsigned columns, bool accumulate) {
    unsigned row_id = blockIdx.x;
    if constexpr (Grouped) {
        row_id += blockIdx.y * gridDim.x;
        input += uint64_t(blockIdx.y) * columns;
    }
    if constexpr (SharedWeights) {
        input += uint64_t(blockIdx.y) * columns;
        output += uint64_t(blockIdx.y) * gridDim.x;
    }
    const auto row = weights + uint64_t(row_id) * (columns / Elements) * Bytes;
    matvec_row<Kind, Elements, Bytes, UnrollDense>(row, input, output + row_id, columns, accumulate);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_paired_matvec(const uint8_t* first_weights, const uint8_t* second_weights,
                                     const float* input, float* first_output, float* second_output,
                                     unsigned first_rows, unsigned columns) {
    const bool second = blockIdx.x >= first_rows;
    const unsigned row_id = second ? blockIdx.x - first_rows : blockIdx.x;
    const auto* weights = second ? second_weights : first_weights;
    auto* output = second ? second_output : first_output;
    const auto* row = weights + uint64_t(row_id) * (columns / Elements) * Bytes;
    matvec_row<Kind, Elements, Bytes>(row, input, output + row_id, columns, false);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_expert_down(ExpertBatch batch, const float* input, float* output,
                                    unsigned columns) {
    const auto row = batch.items[blockIdx.y].down + uint64_t(blockIdx.x) * (columns / Elements) * Bytes;
    matvec_row<Kind, Elements, Bytes>(row, input + uint64_t(blockIdx.y) * columns,
        output + uint64_t(blockIdx.y) * gridDim.x + blockIdx.x, columns, false);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_prefill_matvec(const uint8_t* weights, const float* input, float* output,
    const PrefillExpertUse* uses, unsigned columns, bool down) {
    const auto item = uses[blockIdx.y];
    const auto in_row = down ? blockIdx.y : item.token;
    const auto out_row = down ? item.slot : blockIdx.y;
    const auto* row = weights + uint64_t(blockIdx.x) * (columns / Elements) * Bytes;
    matvec_row<Kind, Elements, Bytes>(row, input + uint64_t(in_row) * columns,
        output + uint64_t(out_row) * gridDim.x + blockIdx.x, columns, false);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__device__ __forceinline__ void matvec_pair_row(
    const uint8_t* row, const float* lhs, const float* rhs, float* out_lhs, float* out_rhs,
    unsigned columns, bool paired) {
    __shared__ float low[Threads], high[Threads];
    const unsigned lane = threadIdx.x;
    float x = 0, y = 0;
    // Decode each packed weight once and keep separate FP32 sums for the two rows.
    for (unsigned col = lane; col < columns; col += Threads) {
        const float weight = unpack<Kind>(row + (col / Elements) * Bytes, col % Elements);
        x = fmaf(weight, lhs[col], x);
        if (paired) y = fmaf(weight, rhs[col], y);
    }
    low[lane] = x;
    high[lane] = y;
    __syncthreads();
#if defined(__HIP__) && defined(__gfx1201__)
    if (lane < WaveLanes) {
        x = reduce_wave32((low[lane] + low[lane + 2 * WaveLanes])
                       + (low[lane + WaveLanes] + low[lane + 3 * WaveLanes]), lane);
        if (paired) {
            y = reduce_wave32((high[lane] + high[lane + 2 * WaveLanes])
                           + (high[lane + WaveLanes] + high[lane + 3 * WaveLanes]), lane);
        }
    }
#else
    for (unsigned stride = Threads / 2; stride; stride /= 2) {
        if (lane < stride) {
            low[lane] += low[lane + stride];
            if (paired) high[lane] += high[lane + stride];
        }
        __syncthreads();
    }
    x = low[0];
    y = high[0];
#endif
    if (lane == 0) {
        *out_lhs = x;
        if (paired) *out_rhs = y;
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_prefill_pair(const uint8_t* weights, const float* input, float* output,
    const PrefillExpertUse* uses, unsigned columns, unsigned tokens, bool down) {
    const unsigned first = blockIdx.y * 2;
    const bool paired = first + 1 < tokens;
    const unsigned second = first + unsigned(paired);
    const auto a = uses[first];
    const auto b = uses[second];
    const auto* row = weights + uint64_t(blockIdx.x) * (columns / Elements) * Bytes;
    matvec_pair_row<Kind, Elements, Bytes>(row,
        input + uint64_t(down ? first : a.token) * columns,
        input + uint64_t(down ? second : b.token) * columns,
        output + uint64_t(down ? a.slot : first) * gridDim.x + blockIdx.x,
        output + uint64_t(down ? b.slot : second) * gridDim.x + blockIdx.x, columns, paired);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_projection_pair(const uint8_t* weights,
    const float* left, const float* right, float* out_left, float* out_right, unsigned columns) {
    const unsigned row_id = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned column_offset = blockIdx.y * columns;
    const auto* row = weights + uint64_t(row_id) * (columns / Elements) * Bytes;
    matvec_pair_row<Kind, Elements, Bytes>(row, left + column_offset, right + column_offset,
        out_left + row_id, out_right + row_id, columns, true);
}

__global__ void f32_matvec_batch(const uint8_t* weights, const float* input,
    float* output, unsigned columns, unsigned tokens) {
    const unsigned first = blockIdx.y * 2;
    const bool paired = first + 1 < tokens;
    const unsigned second = first + unsigned(paired);
    const unsigned row = blockIdx.x;
    const auto* matrix_row = weights + size_t(row) * columns * sizeof(float);
    matvec_pair_row<0, 1, 4>(matrix_row,
        input + size_t(first) * columns, input + size_t(second) * columns,
        output + size_t(first) * gridDim.x + row, output + size_t(second) * gridDim.x + row,
        columns, paired);
}

__device__ float expert_activation(float gate, float up, float scale) {
    const float value = fminf(gate, 10.0f);
    const float clipped = up < -10.0f ? -10.0f : (up > 10.0f ? 10.0f : up);
    const float sigmoid = 1.0f / (1.0f + expf(-value));
    return value * sigmoid * clipped * scale;
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__device__ __forceinline__ void gate_up_row(const uint8_t* gate, const uint8_t* up, const float* input,
                                            float* hidden, unsigned columns, float scale) {
    const auto offset = uint64_t(blockIdx.x) * (columns / Elements) * Bytes;
    gate += offset;
    up += offset;
    __shared__ float gate_partial[Threads];
    __shared__ float up_partial[Threads];
    float gate_sum = 0;
    float up_sum = 0;
    const unsigned lane = threadIdx.x;
    for (unsigned col = lane; col < columns; col += Threads) {
        const auto block_offset = (col / Elements) * Bytes;
        const auto element = col % Elements;
        const float value = input[col];
        gate_sum = fmaf(unpack<Kind>(gate + block_offset, element), value, gate_sum);
        up_sum = fmaf(unpack<Kind>(up + block_offset, element), value, up_sum);
    }
    gate_partial[lane] = gate_sum;
    up_partial[lane] = up_sum;
    __syncthreads();
#if defined(__HIP__) && defined(__gfx1201__)
    if (lane < WaveLanes) {
        // Preserve the order of the first two shared-memory reduction steps.
        gate_sum = (gate_partial[lane] + gate_partial[lane + 2 * WaveLanes])
                 + (gate_partial[lane + WaveLanes] + gate_partial[lane + 3 * WaveLanes]);
        up_sum = (up_partial[lane] + up_partial[lane + 2 * WaveLanes])
               + (up_partial[lane + WaveLanes] + up_partial[lane + 3 * WaveLanes]);
        gate_sum = reduce_wave32(gate_sum, lane);
        up_sum = reduce_wave32(up_sum, lane);
    }
#else
    for (unsigned stride = Threads / 2; stride; stride /= 2) {
        if (lane < stride) {
            gate_partial[lane] += gate_partial[lane + stride];
            up_partial[lane] += up_partial[lane + stride];
        }
        __syncthreads();
    }
    gate_sum = gate_partial[0];
    up_sum = up_partial[0];
#endif
    if (lane == 0) {
        hidden[blockIdx.x] = expert_activation(gate_sum, up_sum, scale);
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_gate_up(const uint8_t* gate, const uint8_t* up, const float* input,
                                float* hidden, unsigned columns, float scale) {
    gate_up_row<Kind, Elements, Bytes>(gate, up, input, hidden, columns, scale);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_expert_gate_up(ExpertBatch batch, const float* input, float* hidden,
                                       unsigned columns) {
    const auto item = batch.items[blockIdx.y];
    gate_up_row<Kind, Elements, Bytes>(item.gate, item.up, input,
        hidden + uint64_t(blockIdx.y) * gridDim.x, columns, item.scale);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_prefill_gate_up(const uint8_t* gate, const uint8_t* up,
    const float* input, float* hidden, const PrefillExpertUse* uses, unsigned columns) {
    const auto item = uses[blockIdx.y];
    gate_up_row<Kind, Elements, Bytes>(gate, up, input + uint64_t(item.token) * columns,
        hidden + uint64_t(blockIdx.y) * gridDim.x, columns, item.scale);
}

#if defined(__HIP__)
// One lane visits the same position in both halves of every Q6_K block.
// Keep the original per-lane FMA order across all verification positions.
__device__ __forceinline__ float shared_q6_weight(const uint8_t* b, unsigned lane, unsigned half) {
    const unsigned low = (b[half * 64 + lane % 64] >> (4 * (lane / 64))) & 15;
    const unsigned high = (b[128 + half * 32 + lane % 32] >> (2 * (lane / 32))) & 3;
    const auto bits = *reinterpret_cast<const uint16_t*>(b + 208);
    return __half2float(__ushort_as_half(bits)) * int8_t(b[192 + half * 8 + lane / 16])
        * (int(low | (high << 4)) - 32);
}

template <unsigned Tile>
__global__ void shared_q6_gate(const uint8_t* gate, const uint8_t* up,
    const float* input, float* output, const PrefillExpertUse* uses, unsigned columns) {
    const unsigned lane = threadIdx.x;
    const auto offset = uint64_t(blockIdx.x) * (columns / 256) * 210;
    gate += offset;
    up += offset;
    float g[Tile]{}, u[Tile]{};
    const float* x[Tile];
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) x[i] = input + uint64_t(uses[i].token) * columns;
    for (unsigned c = 0; c < columns; c += 256, gate += 210, up += 210) {
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const float a = shared_q6_weight(gate, lane, h);
            const float b = shared_q6_weight(up, lane, h);
#pragma unroll
            for (unsigned i = 0; i < Tile; ++i) {
                const float v = x[i][c + h * 128 + lane];
                g[i] = fmaf(a, v, g[i]);
                u[i] = fmaf(b, v, u[i]);
            }
        }
    }
    __shared__ float gp[Tile][Threads], upart[Tile][Threads];
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) {
        gp[i][lane] = g[i];
        upart[i][lane] = u[i];
    }
    __syncthreads();
    const unsigned l = lane % WaveLanes;
#pragma unroll
    for (unsigned i = lane / WaveLanes; i < Tile; i += WavesPerBlock) {
        const auto reduce = [&](const float* v) {
            return reduce_wave32((v[l] + v[l + 64]) + (v[l + 32] + v[l + 96]), l);
        };
        const float a = reduce(gp[i]), b = reduce(upart[i]);
        if (!l) output[uint64_t(i) * gridDim.x + blockIdx.x] = expert_activation(a, b, uses[i].scale);
    }
}
#endif

// The shared expert keeps float activations. Reuse each decoded Q5_K or Q6_K weight
// across positions without changing the 128-lane reduction order. The down
// projection can fit two output rows in the same block.
template <unsigned Tile, unsigned Outputs, bool Gate, unsigned Kind = 13>
__global__ void shared_k_projection(const uint8_t* weights, const uint8_t* up,
    const float* input, float* output, const PrefillExpertUse* uses, unsigned columns, unsigned tokens) {
    constexpr unsigned Count = Outputs * (Gate ? 2 : 1);
    const unsigned lane = threadIdx.x;
    const unsigned first = blockIdx.y * Tile;
    const unsigned row = blockIdx.x * Outputs;
    float sums[Count][Tile]{};
    const float* rows[Tile];
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) {
        const unsigned index = first + i < tokens ? first + i : first;
        rows[i] = input + uint64_t(Gate ? uses[index].token : index) * columns;
    }
    for (unsigned col = lane; col < columns; col += Threads) {
        float x[Tile];
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) x[i] = rows[i][col];
#pragma unroll
        for (unsigned r = 0; r < Count; ++r) {
            constexpr unsigned Bytes = Kind == 14 ? 210 : 176;
            const auto offset = (uint64_t(row + r % Outputs) * (columns / 256) + col / 256) * Bytes;
            const float w = unpack<Kind>((r < Outputs ? weights : up) + offset, col % 256);
#pragma unroll
            for (unsigned i = 0; i < Tile; ++i) sums[r][i] = fmaf(w, x[i], sums[r][i]);
        }
    }
    __shared__ float partial[Count][Tile][Threads];
#pragma unroll
    for (unsigned r = 0; r < Count; ++r) {
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) partial[r][i][lane] = sums[r][i];
    }
    __syncthreads();
    const unsigned l = lane % WaveLanes;
    const auto reduce = [&](const float* v) {
        return reduce_wave32((v[l] + v[l + 64]) + (v[l + 32] + v[l + 96]), l);
    };
#pragma unroll
    for (unsigned i = lane / WaveLanes; i < Tile; i += WavesPerBlock) {
        if (first + i >= tokens) continue;
        const unsigned dst = Gate ? first + i : uses[first + i].slot;
#pragma unroll
        for (unsigned r = 0; r < Outputs; ++r) {
            float v = reduce(partial[r][i]);
            if constexpr (Gate)
                v = expert_activation(v, reduce(partial[r + Outputs][i]), uses[first + i].scale);
            if (l == 0) output[uint64_t(dst) * gridDim.x * Outputs + row + r] = v;
        }
    }
}

#if defined(__HIP__)
template <bool Pair>
__device__ __forceinline__ void accumulate_q5k_wave32(const uint8_t* row,
    const float* input, const float* second_input, unsigned columns, unsigned lane,
    float (&partial)[WavesPerBlock], float (&second)[WavesPerBlock]) {
    for (unsigned column = 0; column < columns; column += 256, row += 176) {
        const float base = half_value(row);
        const float delta = half_value(row + 2);
        const unsigned high = row[16 + lane];
#pragma unroll
        for (unsigned pair = 0; pair < 4; ++pair) {
            const unsigned low = row[48 + pair * WaveLanes + lane];
#pragma unroll
            for (unsigned nibble = 0; nibble < 2; ++nibble) {
                const unsigned group = 2 * pair + nibble;
                const unsigned q = ((low >> (4 * nibble)) & 15) | (((high >> group) & 1) << 4);
                const float weight = k_quant_weight(base, delta, row + 4, group, q);
                const unsigned col = column + group * WaveLanes + lane;
                const unsigned acc = group % WavesPerBlock;
                partial[acc] = fmaf(weight, input[col], partial[acc]);
                if constexpr (Pair) {
                    second[acc] = fmaf(weight, second_input[col], second[acc]);
                }
            }
        }
    }
}

template <bool Pair>
__device__ __forceinline__ void accumulate_q6k_wave32(const uint8_t* row,
    const float* input, const float* second_input, unsigned columns, unsigned lane,
    float (&partial)[WavesPerBlock], float (&second)[WavesPerBlock]) {
    for (unsigned column = 0; column < columns; column += 256, row += 210) {
        const float base = half_value(row + 208);
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            // Each lane reuses each low byte twice and the high byte four times.
            const unsigned low[2] = {row[half * 64 + lane], row[half * 64 + 32 + lane]};
            const unsigned high = row[128 + half * 32 + lane];
            const auto* scales = row + 192 + half * 8 + lane / 16;
#pragma unroll
            for (unsigned group = 0; group < WavesPerBlock; ++group) {
                const unsigned ql = (low[group % 2] >> (4 * (group / 2))) & 15;
                const unsigned qh = (high >> (2 * group)) & 3;
                const float weight = base * int8_t(scales[group * 2]) * (int(ql | (qh << 4)) - 32);
                const unsigned col = column + half * 128 + group * WaveLanes + lane;
                partial[group] = fmaf(weight, input[col], partial[group]);
                if constexpr (Pair) {
                    second[group] = fmaf(weight, second_input[col], second[group]);
                }
            }
        }
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Pair = false>
__device__ __forceinline__ void matvec_wave32_rows(const uint8_t* weights, const float* input,
    float* output, unsigned rows, unsigned columns, bool accumulate,
    const float* second_input = nullptr, float* second_output = nullptr) {
    const unsigned row_id = blockIdx.x * WavesPerBlock + threadIdx.x / WaveLanes;
    if (row_id >= rows) return;
    const unsigned lane = threadIdx.x % WaveLanes;
    const auto* row = weights + uint64_t(row_id) * (columns / Elements) * Bytes;
    float partial[WavesPerBlock] = {};
    float second[WavesPerBlock] = {};

    if constexpr (Kind == 14) {
        accumulate_q6k_wave32<Pair>(row, input, second_input, columns, lane, partial, second);
    } else if constexpr (Kind == 13) {
        accumulate_q5k_wave32<Pair>(row, input, second_input, columns, lane, partial, second);
    } else {
        for (unsigned base = lane; base < columns; base += Threads) {
#pragma unroll
            for (unsigned i = 0; i < WavesPerBlock; ++i) {
                const unsigned col = base + i * WaveLanes;
                if (col < columns) {
                    const float weight = unpack<Kind>(row + (col / Elements) * Bytes, col % Elements);
                    partial[i] = fmaf(weight, input[col], partial[i]);
                    if constexpr (Pair) {
                        second[i] = fmaf(weight, second_input[col], second[i]);
                    }
                }
            }
        }
    }

    // Match the first two stages of the 128-thread reduction before shuffling.
    const float sum = reduce_wave32((partial[0] + partial[2]) + (partial[1] + partial[3]), lane);
    float next = 0;
    if constexpr (Pair) {
        next = reduce_wave32((second[0] + second[2]) + (second[1] + second[3]), lane);
    }
    if (lane == 0) {
        if (accumulate) output[row_id] += sum;
        else output[row_id] = sum;
        if constexpr (Pair) second_output[row_id] = next;
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Grouped = false>
__global__ void packed_matvec_wave32(const uint8_t* weights, const float* input, float* output,
                                     unsigned rows, unsigned columns, bool accumulate) {
    if constexpr (Grouped) {
        const auto group = uint64_t(blockIdx.y);
        weights += group * rows * (columns / Elements) * Bytes;
        input += group * columns;
        output += group * rows;
    }
    matvec_wave32_rows<Kind, Elements, Bytes>(weights, input, output, rows, columns, accumulate);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_expert_down_wave32(ExpertBatch batch, const float* input, float* output,
                                           unsigned rows, unsigned columns) {
    const unsigned expert = blockIdx.y;
    matvec_wave32_rows<Kind, Elements, Bytes>(batch.items[expert].down,
        input + uint64_t(expert) * columns, output + uint64_t(expert) * rows, rows, columns, false);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void packed_prefill_down_wave32(const uint8_t* weights, const float* input,
    float* output, const PrefillExpertUse* uses, unsigned rows, unsigned columns, unsigned tokens) {
    const auto first = blockIdx.y * 2;
    const auto* lhs = input + uint64_t(first) * columns;
    auto* out_lhs = output + uint64_t(uses[first].slot) * rows;
    if (first + 1 < tokens) {
        const auto* rhs = lhs + columns;
        auto* out_rhs = output + uint64_t(uses[first + 1].slot) * rows;
        matvec_wave32_rows<Kind, Elements, Bytes, true>(
            weights, lhs, out_lhs, rows, columns, false, rhs, out_rhs);
    } else {
        matvec_wave32_rows<Kind, Elements, Bytes>(weights, lhs, out_lhs, rows, columns, false);
    }
}
#endif

template <unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void unpack_rows(const uint8_t* weights, float* output, unsigned columns) {
    const auto col = blockIdx.x * Threads + threadIdx.x;
    if (col < columns) {
        const auto row = uint64_t(blockIdx.y);
        weights += row * (columns / Elements) * Bytes;
        output += row * columns;
        output[col] = unpack<Kind>(weights + (col / Elements) * Bytes, col % Elements);
    }
}

}
