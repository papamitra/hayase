#pragma once
#if defined(__HIP__)
namespace {
// gfx12 wave32. Each half-wave owns eight contiguous K elements per
// operand. Lane mod 16 selects the column of the accumulator.
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));
__device__ inline Float8 mma16(Half8 a, Half8 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c);
}
// Reuse each weight fragment across up to eight 16-token tiles. Split the K dimension across
// waves and convert integer products to FP32 at each quantization scale.
using Packed8 = int __attribute__((ext_vector_type(2)));
using Dot8 = int __attribute__((ext_vector_type(8)));
template <unsigned Kind, unsigned Waves, unsigned Tiles = 1, class Block = DenseQ8Block>
__global__ void matrix_dense_q8(const uint8_t* weights, const Block* input, float* output,
                                unsigned rows, unsigned columns, const PrefillExpertUse* uses = nullptr,
                                bool down = false) {
    constexpr bool Expert = std::is_same_v<Block, ExpertQ8Block>;
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned col = lane % 16, half_wave = lane / 16;
    const unsigned row = blockIdx.x * 16 + col;
    const unsigned token = blockIdx.z * Tiles * 16 + col;
    constexpr unsigned Elements = Kind == 8 ? 32 : 256;
    constexpr unsigned Bytes = Kind == 8 ? 34 : (Kind == 13 ? 176 : 210);
    constexpr unsigned Step = Kind == 14 ? 16 : 32;
    weights += (size_t(blockIdx.y) * rows + row) * (columns / Elements) * Bytes;
    const Block* inputs[Tiles];
#pragma unroll
    for (unsigned t = 0; t < Tiles; ++t) {
        unsigned pos = token + 16 * t;
        if constexpr (Expert) pos = down ? pos : uses[pos].token;
        inputs[t] = input + (pos * gridDim.y + blockIdx.y) * (columns / 32);
    }
    float sum[Tiles][8]{};
    for (unsigned k = wave * Step; k < columns; k += Waves * Step) {
        Dot8 dot[Tiles]{};
        float scale, offset = 0;
        int totals[Tiles]{};
#pragma unroll
        for (unsigned j = 0; j < Step; j += 16) {
            unsigned index = k + j + half_wave * 8;
            auto w = dense_q8_weight_chunk<Kind, Elements>(weights + index / Elements * Bytes, index);
            scale = w.scale;
            if constexpr (Kind == 13) offset = w.offset;
            Packed8 b{int(w.first), int(w.second)};
#pragma unroll
            for (unsigned t = 0; t < Tiles; ++t) {
                auto x = inputs[t][index / 32].values + index % 32 / 4;
                Packed8 a{int(x[0]), int(x[1])};
                // Shared experts have an FP32 scale and no stored sum.
                if constexpr (Kind == 13 && Expert)
                    totals[t] = dot_four_bytes(0x01010101u, x[1],
                        dot_four_bytes(0x01010101u, x[0], totals[t]));
                dot[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, dot[t], false);
            }
        }
#pragma unroll
        for (unsigned t = 0; t < Tiles; ++t) {
            if constexpr (Kind == 13 && Expert)
                totals[t] += __shfl_xor(totals[t], 16, 32);
            float xs;
            if constexpr (Expert) xs = inputs[t][k / 32].scale;
            else xs = __half2float(inputs[t][k / 32].scale);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                float x;
                if constexpr (Kind == 8 && Tiles == 8) {
                    // Stage each half-wave's eight scales in its own 16-lane row.
                    // One shuffle then serves all eight row-local broadcasts.
                    float row_scale = __shfl(xs, (lane + half_wave * 8) % 16, 32);
                    unsigned selector = i * 0x11111111u;
                    x = __int_as_float(__builtin_amdgcn_permlane16(
                        0, __float_as_int(row_scale), selector, selector, false, false));
                } else {
                    x = __shfl(xs, half_wave * 8 + i, 32);
                }
                if constexpr (Kind == 13) {
                    int total;
                    if constexpr (Expert) {
                        total = __shfl(totals[t], half_wave * 8 + i, 32);
                    } else {
                        // Broadcast the scale and signed sum in one 32-bit shuffle.
                        auto& block = inputs[t][k / 32];
                        unsigned meta = (unsigned(block.total) << 16) | __half_as_ushort(block.scale);
                        int pair = __shfl(meta, half_wave * 8 + i, 32);
                        total = pair >> 16;
                        x = __half2float(__ushort_as_half(static_cast<unsigned short>(pair)));
                    }
                    sum[t][i] = fmaf(scale * dot[t][i] - offset * total, x, sum[t][i]);
                } else {
                    sum[t][i] = fmaf(float(dot[t][i]), scale * x, sum[t][i]);
                }
            }
        }
    }
    __shared__ float partial[Tiles][Waves][8][32];
#pragma unroll
    for (unsigned t = 0; t < Tiles; ++t)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            partial[t][wave][i][lane] = sum[t][i];
    __syncthreads();
#pragma unroll
    for (unsigned tile = 0; tile < Tiles; ++tile) {
        for (unsigned p = threadIdx.x; p < 256; p += Waves * 32) {
            float acc = 0;
#pragma unroll
            for (unsigned w = 0; w < Waves; ++w)
                acc += partial[tile][w][p / 32][p % 32];
            const unsigned t = (blockIdx.z * Tiles + tile) * 16 + (p / 16 % 2) * 8 + p / 32;
            unsigned dst = t;
            if constexpr (Expert) dst = down ? uses[t].slot : t;
            output[(size_t(dst) * gridDim.y + blockIdx.y) * rows + blockIdx.x * 16 + p % 16] = acc;
        }
    }
}

// Each half-wave reads a different group of 16 consecutive rows.
__device__ __forceinline__ unsigned ordered_group(unsigned row, unsigned k, unsigned groups) {
    return (row / 16 * groups + k) * 16 + row % 16;
}

template<unsigned Kind, unsigned Bytes>
__global__ void pack_ordered_weights(const uint8_t* weights, const uint8_t* up, ExpertWeightGroup* dst,
                                  unsigned groups, unsigned count) {
    // Cover all 32 groups of each 256-element block together. Each
    // half-wave writes two sets of eight rows in the 16-row layout.
    const unsigned row = blockIdx.y * 8 + threadIdx.x % 8;
    const unsigned k = blockIdx.x * 32 + threadIdx.x / 8;
    const unsigned offset = blockIdx.z * count;
    const auto* src = offset ? up : weights;
    dst[offset + ordered_group(row, k, groups)] =
        expert_weight_group<Kind>(src + ((row * groups + k) / 32) * Bytes, k % 32);
}

template<bool Down>
__global__ void pack_ordered_inputs(const ExpertQ8Block* input, ExpertWeightGroup* dst,
                                   const PrefillExpertUse* uses, unsigned groups, unsigned tokens) {
    const unsigned row = blockIdx.y * 16 + threadIdx.x % 16;
    const unsigned k = blockIdx.x * 8 + threadIdx.x / 16;
    const unsigned src = min(row, tokens - 1);
    const auto& x = input[size_t(Down ? src : uses[src].token) * (groups / 4) + k / 4];
    // Odd groups feed the upper half-wave, which accumulates tokens 8..15.
    // Rotate only their scales once here, including the padded last tile.
    const float scale = __shfl_xor(x.scale, (k & 1) * 8, 32);
    dst[ordered_group(row, k, groups)] = {x.values[k % 4 * 2], x.values[k % 4 * 2 + 1], scale};
}

// Apply the quantization fusion idea from MonoMoE to prefill down inputs
// (https://arxiv.org/abs/2609.04244). One wave quantizes one row of 32.
// Transpose within the block instead of materializing Q8 in global memory.
__global__ void quantize_ordered_down(const float* input, ExpertWeightGroup* dst,
                                      unsigned groups, unsigned tokens) {
    __shared__ ExpertQ8Block tile[16];
    const unsigned tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const unsigned first = blockIdx.y * 16;
    const unsigned row = min(first + wave, tokens - 1);
    const float value = input[(size_t(row) * gridDim.x + blockIdx.x) * 32 + lane];
    float largest = isfinite(value) ? fabsf(value) : INFINITY;
#pragma unroll
    for (unsigned d = 16; d; d /= 2) largest = fmaxf(largest, q8_xor(largest, d));
    const float scale = isfinite(largest) ? q8_1_scale(largest) : 0.f;
    reinterpret_cast<int8_t*>(tile[wave].values)[lane] = q8_1_value(value, scale);
    if (!lane) tile[wave].scale = __half2float(__float2half_rn(scale));
    __syncthreads();
    if (tid < 64) {
        const unsigned r = tid % 16, k = tid / 16;
        const auto& x = tile[r];
        dst[ordered_group(first + r, blockIdx.x * 4 + k, groups)] =
            {x.values[k * 2], x.values[k * 2 + 1], tile[r ^ ((k & 1) * 8)].scale};
    }
}

template<bool Down, unsigned Columns>
__device__ __forceinline__ void finish_ordered_expert(const float partial[2][Columns][8][32],
    float* output, const PrefillExpertUse* uses, unsigned rows, unsigned row, unsigned first, unsigned tokens) {
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned half_wave = lane / 16;
    __syncthreads();
    const unsigned pos = first + wave + half_wave * 8;
    if (wave >= 8 || pos >= tokens) return;
    float result[2];
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
        float v[Columns];
#pragma unroll
        for (unsigned j = 0; j < Columns; ++j) v[j] = partial[p][j][wave][lane];
#pragma unroll
        for (unsigned d = Columns / 2; d; d /= 2)
#pragma unroll
            for (unsigned j = 0; j < d; ++j) v[j] += v[j + d];
        result[p] = v[0];
    }
    if constexpr (Down) {
        output[size_t(uses[pos].slot) * rows + row] = result[0];
        output[size_t(uses[pos].slot) * rows + row + 16] = result[1];
    } else {
        output[size_t(pos) * rows + row] = expert_activation(result[0], result[1], uses[pos].scale);
    }
}

// Adjacent eight-element groups share both Q8 and IQ scales. Each
// half-wave supplies one group. Mask one half of the input per WMMA to
// preserve separate integer dots and the expanded kernel's FP32 order.
template<bool Down>
__global__ void ordered_expert(const ExpertWeightGroup* __restrict__ weights,
                              const ExpertWeightGroup* __restrict__ input, float* output,
                              const PrefillExpertUse* uses, unsigned rows, unsigned groups, unsigned tokens) {
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned col = lane % 16, half_wave = lane / 16;
    // Share one input across gate and up, or two adjacent down tiles.
    const unsigned row = blockIdx.y * (Down ? 32 : 16) + col;
    const unsigned token = blockIdx.x * 16 + col;
    // Gate/up uses 16 waves. Down uses eight waves, combining k and k+16
    // in registers before writing the remaining reduction tree to LDS.
    constexpr unsigned Pairs = Down ? 2 : 1;
    constexpr unsigned Columns = 32 / Pairs;
    // For down projections, accumulate into the bits of 1.5 * 2^23.
    // FP32 spacing is one throughout [2^23, 2^24). Eight signed byte
    // products sum to at most 2^17 in magnitude, so subtracting the
    // bias recovers the exact integer without a per-element conversion.
    constexpr float Bias = 0x1.8p23f;
    const Dot8 initial = Down ? Dot8{} + __float_as_int(Bias) : Dot8{};
    float sums[Pairs][2][2][8]{};
    // Groups come in complete sets of 32. Give all down waves the same
    // loop bounds and apply the wave offset only when addressing the pair.
    for (unsigned step = Down ? 0 : wave * 2; step < groups; step += 32) {
        const unsigned base = Down ? step + wave * 2 : step;
#pragma unroll
        for (unsigned pair = 0; pair < Pairs; ++pair) {
            const unsigned k = base + pair * 16 + half_wave;
            const auto x = input[ordered_group(token, k, groups)];
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const Packed8 a = half_wave == h ? Packed8{int(x.low), int(x.high)} : Packed8{};
#pragma unroll
                for (unsigned p = 0; p < 2; ++p) {
                    const auto w = weights[ordered_group(row + p * (Down ? 16 : rows), k, groups)];
                    const Packed8 b{int(w.low), int(w.high)};
                    const auto dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, initial, false);
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i) {
                        const float scale = __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(x.scale),
                            i * 0x11111111u, i * 0x11111111u, false, false));
                        float& sum = sums[pair][h][p][i];
                        const float value = Down ? __int_as_float(dot[i]) - Bias : float(dot[i]);
                        sum = fmaf(value, scale * w.scale, sum);
                    }
                }
            }
        }
    }
    __shared__ float partial[2][Columns][8][32];
#pragma unroll
    for (unsigned h = 0; h < 2; ++h)
#pragma unroll
        for (unsigned p = 0; p < 2; ++p)
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                float v = sums[0][h][p][i];
                if constexpr (Down) v += sums[1][h][p][i];
                partial[p][wave * 2 + h][i][lane] = v;
            }
    finish_ordered_expert<Down, Columns>(partial, output, uses, rows, row, blockIdx.x * 16, tokens);
}

// IQ1_S and IQ2_XXS share a scale across four consecutive eight-byte
// dots. Assign eight waves per projection and keep those four dots
// separate until the original 32-column reduction.
__global__ void ordered_gate32(const ExpertWeightGroup* __restrict__ weights,
                             const ExpertWeightGroup* __restrict__ input, float* output,
                             const PrefillExpertUse* uses, unsigned rows, unsigned groups, unsigned tokens) {
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned col = lane % 16, half_wave = lane / 16;
    const unsigned row = (blockIdx.y * 2 + blockIdx.x % 2) * 16 + col;
    const unsigned first = (blockIdx.x / 2) * 16;
    const unsigned projection = wave / 8, slice = wave % 8;
    float sums[4][8]{};
    // Use the exact biased integer conversion described in ordered_expert.
    constexpr float Bias = 0x1.8p23f;
    const Dot8 initial = Dot8{} + __float_as_int(Bias);
    for (unsigned step = 0; step < groups; step += 32) {
        const unsigned k = step + slice * 4 + half_wave;
        const auto* x = input + ordered_group(first + col, k, groups);
        const auto* w = weights + ordered_group(row + projection * rows, k, groups);
#pragma unroll
        for (unsigned pair = 0; pair < 2; ++pair) {
            // Two groups apart in the packed layout of 16 rows.
            const auto a = x[pair * 32];
            const auto b = w[pair * 32];
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const Packed8 av = half_wave == h ? Packed8{int(a.low), int(a.high)} : Packed8{};
                const Packed8 bv{int(b.low), int(b.high)};
                const auto dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, initial, false);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    const float scale = __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(x->scale),
                        i * 0x11111111u, i * 0x11111111u, false, false));
                    float& sum = sums[pair * 2 + h][i];
                    sum = fmaf(__int_as_float(dot[i]) - Bias, scale * w->scale, sum);
                }
            }
        }
    }
    __shared__ float partial[2][32][8][32];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            partial[projection][slice * 4 + j][i][lane] = sums[j][i];
    finish_ordered_expert<false, 32>(partial, output, uses, rows, row, first, tokens);
}

// IQ2_XXS and IQ3_XXS use one scale per 32; IQ2_XS, IQ2_S and IQ1_M per 16.
template <unsigned Kind, unsigned Bytes, bool Fused, unsigned Waves, unsigned Tiles = 1>
__global__ void matrix_expert(const uint8_t* weights, const uint8_t* up, const ExpertQ8Block* input,
                              float* out, const PrefillExpertUse* uses, unsigned rows, unsigned columns,
                              unsigned tokens, bool down) {
    constexpr unsigned Step = Kind == 17 || Kind == 22 || Kind == 29 ? 16 : 32;
    constexpr unsigned Block = Kind == 8 ? 32 : 256;
    // Adjacent gate/up accumulators share inputs. All token tiles
    // reuse each decoded weight without changing the K reduction.
    constexpr unsigned Projections = Fused ? 2 : 1;
    constexpr unsigned M = Projections * Tiles;
    constexpr unsigned Span = Tiles * 16;
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32, c = lane % 16, h = lane / 16;
    const unsigned row = blockIdx.x * 16 + c, token = blockIdx.y * Span + c;
    const ExpertQ8Block* inputs[M];
#pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        unsigned src = min(token + (m / Projections) * 16, tokens - 1);
        inputs[m] = input + (down ? src : uses[src].token) * (columns / 32);
    }
    float sum[M][8]{};
    for (unsigned k = wave * Step; k < columns; k += Step * Waves) {
        Dot8 dot[M]{};
        float scales[M];
#pragma unroll
        for (unsigned j = 0; j < Step; j += 16) {
            const unsigned col = k + j + h * 8;
#pragma unroll
            for (unsigned m = 0; m < M; m++) {
                auto x = inputs[m][col / 32].values + col % 32 / 4;
                Packed8 a{int(x[0]), int(x[1])};
                const uint8_t* w = (Fused && m % 2 ? up : weights)
                    + (size_t(row) * (columns / Block) + col / Block) * Bytes;
                auto codes = expert_weight_group<Kind>(w, col % Block / 8);
                Packed8 b{int(codes.low), int(codes.high)};
                scales[m] = codes.scale;
                dot[m] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, dot[m], false);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
#pragma unroll
            for (unsigned m = 0; m < M; m++) {
                float xs;
                if constexpr (Kind == 19 && Fused && Tiles == 3) {
                    // Each half-wave needs its own eight input scales.
                    float sw = __shfl(inputs[m][k / 32].scale, (lane + h * 8) % 16, 32);
                    xs = __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(sw),
                        i * 0x11111111u, i * 0x11111111u, false, false));
                } else {
                    xs = __shfl(inputs[m][k / 32].scale, h * 8 + i, 32);
                }
                sum[m][i] = fmaf(float(dot[m][i]), xs * scales[m], sum[m][i]);
            }
        }
    }
    __shared__ float partial[M][Waves][8][32];
#pragma unroll
    for (unsigned m = 0; m < M; m++)
#pragma unroll
        for (unsigned i = 0; i < 8; i++)
            partial[m][wave][i][lane] = sum[m][i];
    __syncthreads();
    for (unsigned p = threadIdx.x; p < 256; p += Waves * 32) {
        unsigned t = blockIdx.y * Span + p / 16;
        if (t >= tokens)
            continue;
        float v[M]{};
#pragma unroll
        for (unsigned m = 0; m < M; m++)
#pragma unroll
            for (unsigned w = 0; w < Waves; w++)
                v[m] += partial[m][w][p / 16 % 8][p % 16 + p / 128 * 16];
#pragma unroll
        for (unsigned tile = 0; tile < Span / 16; ++tile) {
            const unsigned pos = t + tile * 16;
            if (pos >= tokens) continue;
            float value = v[tile * Projections];
            if constexpr (Fused)
                value = expert_activation(value, v[tile * Projections + 1], uses[pos].scale);
            const unsigned dst = blockIdx.x * 16 + p % 16;
            out[size_t(down ? uses[pos].slot : pos) * rows + dst] = value;
        }
    }
}

template<class T>
__global__ void matrix_index(const T* keys, const float* q, const float* w, float* out, unsigned rows, const unsigned* blocks, unsigned visible) {
    const unsigned t = threadIdx.x, col = t % 16, group = t / 32;
    const unsigned row = blockIdx.x * 16 + col, head = group * 16 + col;
    q += blockIdx.y * 4096 + head * 128;
    w += blockIdx.y * 32;
    keys += index_key(min(rows - 1, row), rows, blocks, visible) * 128;
    Float8 acc{};
    for (unsigned k = (t / 16 % 2) * 8; k < 128; k += 16) {
        Half8 a, b, lo, rem;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            float key = float(keys[k+i]);
            a[i] = q[k+i];
            lo[i] = q[k+i] - float(a[i]);
            b[i] = key;
            rem[i] = key - float(b[i]);
        }
        acc = mma16(a,b,acc);
        acc = mma16(lo,b,acc);
        if constexpr (sizeof(T)==4) acc = mma16(a,rem,acc);
    }
    __shared__ float scores[32][16];
    for (unsigned i=0;i<8;++i) scores[t/16*8+i][col]=acc[i];
    __syncthreads();
    if (t < 16 && row < rows) {
        float sum=0;
        for (unsigned h=0;h<32;h++) sum+=w[h]*fmaxf(0.f,scores[h][col]);
        out[size_t(blockIdx.y)*rows+row]=sum;
    }
}

template<class Selection>
__global__ void matrix_attention(float* partials, const float* query, const __half2* raw,
    const __half2* extra, unsigned heads, unsigned raw_rows, unsigned total,
    RotaryPairs forward, float scale, Selection selection) {
    __shared__ __half2 tile[16][AttentionPairs];
    __shared__ float scores[16][16];
    unsigned t=threadIdx.x, wave=t/32, lane=t%32;
    unsigned first=blockIdx.y*16, n=min(16u,total-first), base=blockIdx.x*16;
    if (wave<n) {
        unsigned index=first+wave;
        const auto* src=index<raw_rows ? raw+index*AttentionPairs :
            extra+selection(index-raw_rows)*AttentionPairs;
        for(unsigned j=lane;j<AttentionPairs;j+=32) tile[wave][j]=src[j];
    }
    __syncthreads();
    if (!wave) {
        unsigned col=lane%16;
        auto* q=reinterpret_cast<const float2*>(query)+(base+col)*AttentionPairs;
        Float8 acc{};
        for(unsigned k=lane/16*4;k<AttentionPairs;k+=8) {
            Half8 a,lo,b;
#pragma unroll
            for(unsigned i=0;i<4;++i) {
                float2 x=rotate_attention_pair(q[k+i],forward,2*(k+i));
                float2 key=__half22float2(tile[min(col,n-1)][k+i]);
                a[2*i]=x.x; a[2*i+1]=x.y;
                lo[2*i]=x.x-float(a[2*i]); lo[2*i+1]=x.y-float(a[2*i+1]);
                b[2*i]=key.x; b[2*i+1]=key.y;
            }
            acc=mma16(a,b,acc);
            acc=mma16(lo,b,acc);
        }
        for(unsigned i=0;i<8;++i) scores[lane/16*8+i][col]=acc[i]*scale;
    }
    __syncthreads();
    float v=lane<n?scores[wave][lane]:-INFINITY;
    float m=v;
    for(unsigned d=16;d;d/=2) m=fmaxf(m,q8_xor(m,d));
    float w=lane<n?expf(v-m):0.f, den=w;
    for(unsigned d=16;d;d/=2) den+=q8_xor(den,d);
    auto* dst=partials+(blockIdx.y*heads+base+wave)*PartialStride;
    if(!lane){dst[0]=m;dst[1]=den;}
    for(unsigned k=lane;k<AttentionPairs;k+=32){
        float2 sum{};
        for(unsigned i=0;i<n;i++){
            float weight=__shfl(w,i,32);
            float2 x=__half22float2(tile[i][k]);
            sum.x=fmaf(weight,x.x,sum.x);
            sum.y=fmaf(weight,x.y,sum.y);
        }
        reinterpret_cast<float2*>(dst+2)[k]=sum;
    }
}
}
#endif

#if defined(__HIP__)
namespace {
template<unsigned Kind, unsigned Elements, unsigned Bytes>
__global__ void expand_half_matrix(const uint8_t* src, _Float16* dst, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = unpack<Kind>(src + (i / Elements) * Bytes, i % Elements);
}

// A is indexed by token for gate/up and contiguous for down.
// B is the row-major, transposed right operand. Scatter down to router slots.
__global__ void expert_half_gemm(const float* x, const _Float16* matrix, float* out,
    const PrefillExpertUse* uses, unsigned rows, unsigned cols, unsigned tokens, bool down) {
    const unsigned lane = threadIdx.x % 32, col = lane % 16;
    const unsigned row = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + col;
    const unsigned first = blockIdx.y * 16;
    const unsigned token = min(first + col,tokens - 1);
    x += (down ? token : uses[token].token) * cols;
    matrix += row * cols;
    Float8 acc{};
    for (unsigned k=lane/16*8; k<cols; k+=16) {
        Half8 a,b;
#pragma unroll
        for(unsigned i=0;i<8;i++) {a[i]=x[k+i]; b[i]=matrix[k+i];}
        acc=mma16(a,b,acc);
    }
#pragma unroll
    for(unsigned i=0;i<8;i++){
        unsigned t=first+lane/16*8+i;
        if(t<tokens) out[(down?uses[t].slot:t)*rows+row]=acc[i];
    }
}
}
#endif
