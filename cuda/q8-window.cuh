#pragma once
#include <cuda.h>

namespace {
// Read a lane from the same lossless Q6_K layout used during verification.
// One matrix contains all groups. Each lane owns eight successive values.
__device__ __forceinline__ DenseQ8WeightChunk split_q6_chunk(
        const uint8_t* w, unsigned blocks, unsigned k, unsigned lane) {
    const unsigned i = k * 32 + lane;
    // Reconstruct signed bytes scaled by four. Compensate in FP32 before DP4A accumulation.
    unsigned hi = reinterpret_cast<const unsigned *>(w)[i];
    unsigned low = reinterpret_cast<const unsigned short *>(w + blocks * 128)[i];
    low = __byte_perm(low, 0, 0x1100);
    low = (low & 0x000f000fu) | ((low >> 4) & 0x0f000f00u);
    float scale = __half2float(reinterpret_cast<const __half *>(w + blocks * 208)[k]) *
                  int8_t(w[blocks * 192 + i / 2]);
    return {(hi & 0xf0f0f0f0u) | ((low << 2) & 0x0c0c0c0cu),
            ((hi << 4) & 0xf0f0f0f0u) | (low & 0x0c0c0c0cu), scale * 0.25f};
}

// One warp per output row. Keep the lane assignment, FMA order and XOR
// reduction of grouped_dense_q8 while reusing each chunk across positions.
template <unsigned Kind, unsigned Elements, unsigned Bytes, unsigned Tokens, bool Split = false>
__global__ void window_projection(const uint8_t* weights, const DenseQ8Block* input,
                                  float* output, unsigned rows, unsigned columns) {
    const unsigned row = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const auto index = uint64_t(blockIdx.y) * rows + row;
    const auto* w = weights + index * (columns / Elements) * Bytes;
    const auto stride = uint64_t(gridDim.y) * (columns / Q8Width);
    input += uint64_t(blockIdx.y) * (columns / Q8Width);
    float sums[Tokens]{};
    // Overlap independent Q6_K block loads in short verification windows.
    // Narrower windows showed mixed results with larger unroll factors.
    constexpr unsigned Unroll = Kind == 14 && Tokens >= 5 && Tokens <= 6
        ? (Tokens == 5 ? 4 : 3) : 1;
#pragma unroll Unroll
    for (unsigned col = lane * 8; col < columns; col += Q8Width * 8) {
        const auto* block = w + (col / Elements) * Bytes;
        DenseQ8WeightChunk chunk;
        if constexpr (Split)
            chunk = split_q6_chunk(weights, gridDim.y * rows * (columns / 256),
                                   unsigned(index) * (columns / 256) + col / 256, lane);
        else
            chunk = dense_q8_weight_chunk<Kind, Elements>(block, col);
#pragma unroll
        for (unsigned t = 0; t < Tokens; ++t) {
            const auto& x = input[t * stride + col / Q8Width];
            sums[t] = chunk.accumulate(x, (col % Q8Width) / 4, sums[t]);
        }
    }
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
#pragma unroll
        for (unsigned t = 0; t < Tokens; ++t) sums[t] += q8_xor(sums[t], distance);
    }
    if (lane == 0) {
#pragma unroll
        for (unsigned t = 0; t < Tokens; ++t) output[uint64_t(t) * gridDim.y * rows + index] = sums[t];
    }
}

// One activation tile covers 32 positions and 256 columns. The tensor map
// skips the other projection groups between consecutive positions.
constexpr unsigned TileBlocks = 256 / Q8Width;
constexpr unsigned TileWords = TileBlocks * sizeof(DenseQ8Block) / sizeof(uint32_t);
constexpr unsigned TileBytes = 32 * TileBlocks * sizeof(DenseQ8Block);

bool activation_map(CUtensorMap& map, const DenseQ8Block* x, unsigned columns, unsigned groups) {
    const cuuint64_t row_bytes = uint64_t(columns / Q8Width) * sizeof(DenseQ8Block);
    const cuuint64_t dims[] = {row_bytes / sizeof(uint32_t), groups, 32};
    const cuuint64_t strides[] = {row_bytes, row_bytes * groups};
    const cuuint32_t box[] = {TileWords, 1, 32}, stride[] = {1, 1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3,
        const_cast<DenseQ8Block*>(x), dims, strides, box, stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

__device__ __forceinline__ void fetch_tile(const CUtensorMap* map, unsigned dest,
                                            unsigned barrier, unsigned tile) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(barrier), "n"(TileBytes) : "memory");
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, 0}], [%4];"
                 :: "r"(dest), "l"(map), "r"(tile * TileWords), "r"(blockIdx.y), "r"(barrier) : "memory");
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Scatter, bool Split = false>
__global__ void staged_window(const uint8_t* weights, const __grid_constant__ CUtensorMap map,
                              float* output, unsigned rows, unsigned columns) {
    __shared__ __align__(128) DenseQ8Block data[2][32][TileBlocks];
    __shared__ unsigned long long ready[2];
    const unsigned base = __cvta_generic_to_shared(data);
    const unsigned bar = __cvta_generic_to_shared(ready);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; "
                     "mbarrier.init.shared::cta.b64 [%1], 1; fence.proxy.async.shared::cta;"
                     :: "r"(bar), "r"(bar + 8) : "memory");
        fetch_tile(&map, base, bar, 0);
    }
    __syncthreads();

    // Each warp reuses one activation for two adjacent output rows.
    const unsigned row = 2 * (blockIdx.x * Q8Waves + threadIdx.x / Q8Width);
    const unsigned lane = threadIdx.x % Q8Width;
    const auto index = uint64_t(blockIdx.y) * rows + row;
    const auto* w = weights + index * (columns / Elements) * Bytes;
    float sums[2][32]{};
    for (unsigned tile = 0; tile < columns / 256; ++tile) {
        const unsigned slot = tile % 2;
        const unsigned col = tile * 256 + lane * 8;
        DenseQ8WeightChunk chunks[2];
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const auto* block = w + (col / Elements + j * (columns / Elements)) * Bytes;
            if constexpr (Split)
                chunks[j] = split_q6_chunk(weights, gridDim.y * rows * (columns / 256),
                                           (unsigned(index) + j) * (columns / 256) + tile, lane);
            else
                chunks[j] = dense_q8_weight_chunk<Kind, Elements>(block, col);
        }
        // Everyone must finish reading the previous slot before it is reused.
        if (tile) __syncthreads();
        if (threadIdx.x == 0 && tile + 1 < columns / 256) {
            fetch_tile(&map, base + (1 - slot) * TileBytes, bar + (1 - slot) * 8, tile + 1);
        }
        asm volatile("{ .reg .pred p; wait_tile: "
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra wait_tile; }"
                     :: "r"(bar + slot * 8), "r"((tile / 2) % 2) : "memory");
#pragma unroll
        for (unsigned t = 0; t < 32; ++t) {
            const auto& x = data[slot][t][lane / 4];
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
                sums[j][t] = chunks[j].accumulate(x, (lane % 4) * 2, sums[j][t]);
        }
    }
    if constexpr (Scatter) {
        // Keep the XOR tree, but halve the live positions at each step.
        // Lane L keeps the half containing position L and sends the other
        // half to its partner. Each lane ends with both rows for one position.
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
#pragma unroll
            for (unsigned d = Q8Width / 2; d; d /= 2) {
#pragma unroll
                for (unsigned t = 0; t < d; ++t) {
                    const float a = sums[j][t], b = sums[j][t + d];
                    const float keep = lane & d ? b : a;
                    const float send = lane & d ? a : b;
                    sums[j][t] = keep + q8_xor(send, d);
                }
            }
        }
        auto* out = output + uint64_t(lane) * gridDim.y * rows + index;
        *reinterpret_cast<float2*>(out) = make_float2(sums[0][0], sums[1][0]);
        return;
    }
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
#pragma unroll
            for (unsigned t = 0; t < 32; ++t) sums[j][t] += q8_xor(sums[j][t], distance);
        }
        if (lane == 0) {
#pragma unroll
            for (unsigned t = 0; t < 32; ++t)
                output[uint64_t(t) * gridDim.y * rows + index + j] = sums[j][t];
        }
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Split = false>
int launch_window(const uint8_t* w, const DenseQ8Block* x, float* y, unsigned rows,
                  unsigned columns, unsigned groups, unsigned tokens) {
    const dim3 grid((rows - 1) / Q8Waves + 1, groups);
    // A full block participates in the shared-memory barriers. Short rows
    // do not have enough tiles to amortize setting up the transfer.
    if (tokens == 32 && rows % (2 * Q8Waves) == 0 && columns >= 1024 && columns % 256 == 0) {
        CUtensorMap map{};
        if (activation_map(map, x, columns, groups)) {
            const dim3 tiles(grid.x / 2, groups);
            if ((Kind == 8 || columns <= 5120) && uintptr_t(y) % alignof(float2) == 0)
                staged_window<Kind, Elements, Bytes, true, Split><<<tiles, Threads>>>(w, map, y, rows, columns);
            else
                staged_window<Kind, Elements, Bytes, false, Split><<<tiles, Threads>>>(w, map, y, rows, columns);
            return cudaGetLastError();
        }
    }
    // Reuse the short specializations for incomplete 32-position windows.
    if (tokens > 16 && tokens < 32) {
        window_projection<Kind, Elements, Bytes, 16, Split><<<grid, Threads>>>(w, x, y, rows, columns);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        x += 16 * groups * (columns / Q8Width);
        y += 16 * groups * rows;
        tokens -= 16;
    }
#define WINDOW(n) case n: window_projection<Kind, Elements, Bytes, n, Split><<<grid, Threads>>>(w, x, y, rows, columns); break
    switch (tokens) {
        WINDOW(1);
        WINDOW(2);
        WINDOW(3);
        WINDOW(4);
        WINDOW(5);
        WINDOW(6);
        WINDOW(7);
        WINDOW(8);
        WINDOW(9);
        WINDOW(10);
        WINDOW(11);
        WINDOW(12);
        WINDOW(13);
        WINDOW(14);
        WINDOW(15);
        WINDOW(16);
        WINDOW(32);
        default: return cudaErrorInvalidValue;
    }
#undef WINDOW
    return cudaGetLastError();
}
} // namespace

extern "C" int ds_gpu_window_q8(unsigned kind, const uint8_t* weights, const void* packed, float* output,
                                unsigned rows, unsigned columns, unsigned groups, unsigned tokens) {
    if (!rows || !columns || !groups) return cudaErrorInvalidValue;
    const auto* x = static_cast<const DenseQ8Block*>(packed);
    if (kind == 8 && columns % 32 == 0)
        return launch_window<8, 32, 34>(weights, x, output, rows, columns, groups, tokens);
    if (kind == 14 && columns % 256 == 0)
        return launch_window<14, 256, 210>(weights, x, output, rows, columns, groups, tokens);
    return cudaErrorInvalidValue;
}

// Assign a half warp to one output row and keep two adjacent lanes'
// running sums together. XOR 16/8/4/2 become 8/4/2/1, then add the pair.
template<unsigned Tile>
__global__ void q5_dual(const uint8_t *weights, const float *input, float *output,
                        unsigned rows, unsigned columns) {
    const unsigned lane = threadIdx.x % 16;
    const unsigned row = blockIdx.x * (Threads / 16) + threadIdx.x / 16;
    if (row >= rows) return;
    const unsigned group = blockIdx.z;
    const auto* w = weights + (uint64_t(group) * rows + row) * (columns / 256) * 176;
    float2 sums[Tile][4]{};
    for (unsigned col = 0; col < columns; col += 256, w += 176) {
        const float2 scales = __half22float2(*reinterpret_cast<const __half2 *>(w));
        const unsigned hi = reinterpret_cast<const uint16_t *>(w + 16)[lane];
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const auto scale = get_k_quant_scale(w + 4, g);
            const float mul = scales.x * scale.scale;
            const float off = scales.y * scale.offset;
            const unsigned lo = reinterpret_cast<const uint16_t *>(w + 48 + (g / 2) * 32)[lane];
            const unsigned code = ((lo >> (4 * (g % 2))) & 0x0f0fu) | (((hi >> g) & 0x0101u) << 4);
            const float a = mul * (code & 31) - off;
            const float b = mul * (code >> 8) - off;
#pragma unroll
            for (unsigned t = 0; t < Tile; ++t) {
                const auto *x = input + (uint64_t(t) * gridDim.z + group) * columns + col + 32 * g;
                const auto v = reinterpret_cast<const float2 *>(x)[lane];
                auto &p = sums[t][g % 4];
                p.x = fmaf(a, v.x, p.x);
                p.y = fmaf(b, v.y, p.y);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < Tile; ++t) {
        const auto &s = sums[t];
        float a = (s[0].x+s[2].x) + (s[1].x+s[3].x);
        float b = (s[0].y+s[2].y) + (s[1].y+s[3].y);
#pragma unroll
        for (int d = 8; d; d >>= 1) {
            a += __shfl_xor_sync(~0u, a, d, 16);
            b += __shfl_xor_sync(~0u, b, d, 16);
        }
        if (!lane) output[(uint64_t(t) * gridDim.z + group) * rows + row] = a + b;
    }
}

// Each lane owns four of the original 128 partial sums, so the reduction
// order stays identical without a shared-memory round trip per output.
template<unsigned Tile>
__global__ void q5_window(const uint8_t* weights, const float* input, float* output,
                          unsigned rows, unsigned columns, unsigned tokens) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = 2 * (blockIdx.x * WavesPerBlock + threadIdx.x / 32);
    if (row >= rows) return;
    const unsigned first = blockIdx.y * Tile;
    const unsigned group = blockIdx.z;
    const unsigned stride = gridDim.z;
    // Rows are a multiple of four. Each warp can share an activation
    // between adjacent output rows without padding the last pair.
    const unsigned pitch = (columns / 256) * 176;
    const auto* w = weights + (uint64_t(group) * rows + row) * pitch;
    float sums[Tile][4]{}, second[Tile][4]{};
    for (unsigned col = 0; col < columns; col += 256, w += 176) {
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const float a = unpack<13>(w, g * 32 + lane);
            const float other = unpack<13>(w + pitch, g * 32 + lane);
#pragma unroll
            for (unsigned t = 0; t < Tile; ++t) {
                const auto pos = min(first + t, tokens - 1);
                const float x = input[(uint64_t(pos)*stride + group)*columns + col + 32*g + lane];
                second[t][g%4] = fmaf(other, x, second[t][g%4]);
                sums[t][g%4] = fmaf(a, x, sums[t][g%4]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < Tile; ++t) {
        if (first + t >= tokens) break;
        const auto& s = sums[t];
        const float sum = reduce_wave32((s[0]+s[2]) + (s[1]+s[3]), lane);
        const auto& u = second[t];
        const float y = reduce_wave32((u[0]+u[2]) + (u[1]+u[3]), lane);
        if (!lane) {
            auto* dst = output + (uint64_t(first+t)*stride + group)*rows + row;
            dst[0] = sum;
            dst[1] = y;
        }
    }
}

namespace {
__device__ __forceinline__ unsigned pack_half_pair(float a, float b) {
    const __half2_raw v = __floats2half2_rn(a, b);
    return unsigned(v.x) | (unsigned(v.y) << 16);
}

__device__ __forceinline__ void mma_step(float *o, unsigned a, unsigned b, unsigned c, unsigned d,
                                         const float *x) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3])
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(pack_half_pair(x[0], x[1])),
          "r"(pack_half_pair(x[8], x[9])));
}

// A warp multiplies 16 output rows by 32 positions, using four m16n8k16
// fragments per K step. Read both Q5 codes in each halfword together.
// Unroll a whole 256-column block so shifts and scale offsets are constants.
// Q5_K prefill only. Decode and partial windows keep the FP32 path.
__global__ void q5_mma(const uint8_t *weights, const float *input, float *output, unsigned rows,
                       unsigned columns, unsigned groups) {
    const unsigned lane = threadIdx.x % 32, t = lane % 4;
    const unsigned row = (blockIdx.x * WavesPerBlock + threadIdx.x / 32) * 16 + lane / 4;
    const unsigned group = blockIdx.y;
    const unsigned pitch = columns / 256 * 176;
    weights += uint64_t(rows * group + row) * pitch;
    input += (groups * (lane / 4) + group) * columns;
    float acc[4][4]{};
    for (unsigned base = 0; base < columns; base += 256) {
#pragma unroll
        for (unsigned u = 0; u < 16; u++) {
            const unsigned k = base + 16 * u;
            const auto *w = weights + (k / 256) * 176;
            const auto load = [&](const uint8_t *p, unsigned off) {
                const unsigned i = k % 256 + t * 2 + off;
                const unsigned g = i / 32, l = i % 32;
                unsigned lo = le(p + 48 + g / 2 * 32 + l, 2);
                unsigned hi = le(p + 16 + l, 2);
                unsigned q = ((lo >> (4 * (g % 2))) & 0x0f0fu) | (((hi >> g) & 0x101u) << 4);
                const auto s = get_k_quant_scale(p + 4, g);
                float a = half_value(p) * s.scale, b = half_value(p + 2) * s.offset;
                return pack_half_pair(a * (q & 31) - b, a * (q >> 8) - b);
            };
            unsigned a = load(w, 0), b = load(w + pitch * 8, 0);
            unsigned c = load(w, 8), d = load(w + pitch * 8, 8);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float *x = input + j * 8 * groups * columns + k + t * 2;
                float *o = acc[j];
                mma_step(o, a, b, c, d, x);
            }
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned i = 0; i < 2; ++i) {
            auto *y = output + ((j * 8 + 2 * t + i) * groups + group) * rows + row;
            y[0] = acc[j][i];
            y[8] = acc[j][i + 2];
        }
    }
}
// Q6_K shared expert. Gate gathers input token rows and fuses the up
// projection. Down scatters to the original router slots. Pad only loads
// in the last tile so every lane participates in the warp MMA.
template <bool Gate>
__global__ void shared_mma(const uint8_t *weights, const uint8_t *up, const float *input,
                           float *output, const PrefillExpertUse *uses, unsigned rows,
                           unsigned columns, unsigned tokens) {
    const unsigned lane = threadIdx.x % 32, t = lane % 4;
    const unsigned row = (blockIdx.x * WavesPerBlock + threadIdx.x / 32) * 16 + lane / 4;
    const unsigned pitch = columns / 256 * 210;
    unsigned first = blockIdx.y * 32;
    unsigned idx[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned i = min(tokens - 1, first + j * 8 + lane / 4);
        idx[j] = (Gate ? uses[i].token : i) * columns;
    }
    float acc[Gate ? 2 : 1][4][4]{};
    for (unsigned base = 0; base < columns; base += 256) {
#pragma unroll
        for (unsigned u = 0; u < 16; u++) {
            unsigned k = base + u * 16;
            auto load = [&](const uint8_t *p, unsigned off) {
                unsigned i = u * 16 + t * 2 + off;
                const unsigned g = (i / 32) % 4;
                const unsigned low = le(p + i / 128 * 64 + g % 2 * 32 + i % 32, 2);
                const unsigned high = le(p + 128 + i / 128 * 32 + i % 32, 2);
                const unsigned codes = ((low >> (4 * (g / 2))) & 0x0f0fu)
                                     | (((high >> (2 * g)) & 0x0303u) << 4);
                const float scale = half_value(p + 208) * int8_t(p[192 + u]);
                return pack_half_pair(scale * (int(codes & 63) - 32), scale * (int(codes >> 8) - 32));
            };
#pragma unroll
            for (unsigned m = 0; m < (Gate ? 2 : 1); m++) {
                const auto *w = (m ? up : weights) + row * pitch + (base / 256) * 210;
                unsigned a = load(w, 0), b = load(w + pitch * 8, 0);
                unsigned c = load(w, 8), d = load(w + pitch * 8, 8);
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float *x = input + idx[j] + k + t * 2;
                    float *o = acc[m][j];
                    mma_step(o, a, b, c, d, x);
                }
            }
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned i = 0; i < 2; ++i) {
            unsigned r = first + j * 8 + t * 2 + i;
            if (r >= tokens) continue;
            auto *y = output + uint64_t(Gate ? r : uses[r].slot) * rows + row;
            for (unsigned h = 0; h < 2; h++) {
                float v = acc[0][j][i + 2 * h];
                if constexpr (Gate) v = expert_activation(v, acc[1][j][i + 2 * h], uses[r].scale);
                y[h * 8] = v;
            }
        }
    }
}
} // namespace

// Q5_K layers use FP32 activations even when adjacent Q6_K layers use Q8_1.
// Reuse each unpacked weight without changing matvec_pair_row's reduction.
extern "C" int ds_gpu_window_q5_float(const uint8_t *weights, const float *input, float *output,
                                      unsigned rows, unsigned columns, unsigned groups,
                                      unsigned tokens, bool tensor) {
    if (!rows || rows % 4 || !columns || columns % 256 || !groups || !tokens)
        return cudaErrorInvalidValue;
    constexpr unsigned blockRows = 2 * WavesPerBlock;
    const unsigned blocks = (rows - 1) / blockRows + 1;
    if (tensor && tokens == 32 && rows % (16 * WavesPerBlock) == 0) {
        q5_mma<<<dim3(rows / (16 * WavesPerBlock), groups), Threads>>>(weights, input, output, rows,
                                                                       columns, groups);
        return cudaGetLastError();
    }
    // A pair of adjacent activations per lane amortizes scale decoding.
    // Limit the extra accumulators to verification shapes that benefit.
    if (tokens == 3 || (tokens >= 4 && tokens <= 6 && columns == 1280) ||
        (columns == 8192 && tokens == 4)) {
        const dim3 grid(blocks, 1, groups);
        switch (tokens) {
        case 3: q5_dual<3><<<grid, Threads>>>(weights, input, output, rows, columns); break;
        case 4: q5_dual<4><<<grid, Threads>>>(weights, input, output, rows, columns); break;
        case 5: q5_dual<5><<<grid, Threads>>>(weights, input, output, rows, columns); break;
        case 6: q5_dual<6><<<grid, Threads>>>(weights, input, output, rows, columns); break;
        }
        return cudaGetLastError();
    }
#define Q5_TILE(n)                                                                                   \
    q5_window<n><<<dim3(blocks, (tokens + n - 1) / n, groups), Threads>>>(weights, input, output,    \
                                                                          rows, columns, tokens)
    switch (tokens) {
        case 1: Q5_TILE(1); break;
        case 2: Q5_TILE(2); break;
        case 3: Q5_TILE(3); break;
        case 4: Q5_TILE(4); break;
        case 5: Q5_TILE(5); break;
        case 6: Q5_TILE(6); break;
        default: Q5_TILE(8); break;
    }
#undef Q5_TILE
    return cudaGetLastError();
}
