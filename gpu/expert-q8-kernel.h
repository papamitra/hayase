#pragma once

namespace {
constexpr unsigned Q8Width = 32;
constexpr unsigned Q8Waves = Threads / Q8Width;

struct ExpertQ8Block {
    float scale;
    uint32_t values[8];
};
static_assert(sizeof(ExpertQ8Block) == 36);

template <typename T>
__device__ __forceinline__ T q8_xor(T value, unsigned distance) {
#if defined(__HIP__)
    return __shfl_xor(value, distance, Q8Width);
#else
    return __shfl_xor_sync(0xffffffffu, value, distance, Q8Width);
#endif
}

__device__ __forceinline__ float q8_1_scale(float largest) {
    return fminf(largest / 127.0f, 65504.0f);
}

__device__ __forceinline__ int8_t q8_1_value(float value, float scale) {
    const float q = scale == 0.0f ? 0.0f : fmaxf(-127.0f, fminf(127.0f, roundf(value / scale)));
    return static_cast<int8_t>(q);
}

template <bool Q8_1>
__device__ __forceinline__ void pack_expert_block(const float* input, ExpertQ8Block* output, unsigned blocks) {
    const unsigned group = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    if (group >= blocks) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const uint64_t index = uint64_t(blockIdx.y) * blocks + group;
    const float value = input[index * Q8Width + lane];
    float max_abs = isfinite(value) ? fabsf(value) : INFINITY;
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
        max_abs = fmaxf(max_abs, q8_xor(max_abs, distance));
    }
    auto& packed = output[index];
    auto* codes = reinterpret_cast<int8_t*>(packed.values);
    if constexpr (Q8_1) {
        const float scale = isfinite(max_abs) ? q8_1_scale(max_abs) : 0.0f;
        codes[lane] = q8_1_value(value, scale);
        // Expand once here so each expert dot product can load an FP32 scale.
        if (lane == 0) packed.scale = __half2float(__float2half_rn(scale));
    } else {
        const float scale = max_abs / 127.0f;
        const float q = scale > 0 && isfinite(scale) ? rintf(value / scale) : 0.0f;
        codes[lane] = static_cast<int8_t>(q);
        if (lane == 0) packed.scale = scale;
    }
}

template <bool Q8_1>
__global__ void quantize_expert_q8(const float* input, ExpertQ8Block* output, unsigned blocks) {
    pack_expert_block<Q8_1>(input, output, blocks);
}

struct ShortRoutes {
    PrefillExpertUse rows[42];
};

__global__ void quantize_routed_q8_1(const float* input, ExpertQ8Block* output, unsigned blocks,
                                     PrefillExpertUse* dst, ShortRoutes routes, unsigned count) {
    // Later kernels on this stream consume both arrays.
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < count)
        dst[threadIdx.x] = routes.rows[threadIdx.x];
    pack_expert_block<true>(input, output, blocks);
}

__device__ __forceinline__ int dot_four_bytes(uint32_t a, uint32_t b, int sum) {
#if defined(__HIP__) && defined(__gfx1201__) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, sum, false);
#elif !defined(__HIP__)
    return __dp4a(static_cast<int>(a), static_cast<int>(b), sum);
#else
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        sum += int8_t(a >> (8 * i)) * int8_t(b >> (8 * i));
    }
    return sum;
#endif
}

__device__ __forceinline__ uint32_t apply_codebook_signs(uint32_t magnitudes, unsigned signs) {
    constexpr uint32_t spread = 1u | (1u << 7) | (1u << 14) | (1u << 21);
    const uint32_t ones = (signs * spread) & 0x01010101u;
    // These IQ2 and IQ3 codebooks contain only positive magnitudes. Inverting
    // a selected byte therefore leaves room to add one without a carry.
    return (magnitudes ^ (ones * 255u)) + ones;
}

struct ExpertWeightGroup {
    uint32_t low, high;
    float scale;
};

#if defined(__HIP__)
// IQ2_S stores all eight signs. Other IQ formats reconstruct the last
// sign from even parity. Keep each lookup table in its native index order.
template <bool Full>
struct IqSignMasks {
    uint64_t bytes[Full ? 256 : 128]{};

    constexpr IqSignMasks() {
        for (unsigned raw = 0; raw < (Full ? 256 : 128); ++raw) {
            unsigned signs = Full ? raw : raw | ((__builtin_popcount(raw) & 1) << 7);
            for (unsigned i = 0; i < 8; ++i)
                if (signs & (1u << i)) bytes[raw] |= uint64_t(255) << (8 * i);
        }
    }
};
template <bool Full>
static __device__ const IqSignMasks<Full> iq_sign_masks{};

template <bool Full = false>
__device__ __forceinline__ ExpertWeightGroup signed_iq_group(uint64_t grid, unsigned raw, float scale) {
    const uint64_t mask = iq_sign_masks<Full>.bytes[raw];
    // All magnitudes are positive, so adding one cannot carry into another byte.
    const uint32_t lo = mask, hi = mask >> 32;
    return {(uint32_t(grid) ^ lo) + (lo & 0x01010101u),
            (uint32_t(grid >> 32) ^ hi) + (hi & 0x01010101u), scale};
}
#endif

#if !defined(__HIP__)
// Each PRMT selector has two bits for the magnitude and one for the sign.
// Derive both tables from GGML so scalar and packed paths share the same grid.
struct Iq2Selectors {
    unsigned levels[512]{};
    unsigned xxs[256]{};
    unsigned signs[128]{};

    __device__ constexpr Iq2Selectors() {
        for (unsigned i = 0; i < 256; ++i)
            for (unsigned j = 0; j < 8; ++j)
                xxs[i] |= ((iq2xxs_grid[i] >> (8 * j + 4)) & 3u) << (4 * j);
        for (unsigned i = 0; i < 512; ++i)
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned level = (iq2xs_grid[i] >> (8 * j)) & 255;
                levels[i] |= (level >> 4) << (4 * j); // 8, 25, 43 -> 0, 1, 2
            }
        for (unsigned i = 0; i < 128; ++i)
            for (unsigned j = 0; j < 8; ++j)
                signs[i] |= ((ksigns_iq2xs[i] >> j) & 1u) << (4 * j + 2);
    }
};
static __device__ const Iq2Selectors iq2_selectors{};
#endif

template <unsigned Kind, bool WideGate = false, bool ShortTile = false, bool HalfLoad = false>
__device__ __forceinline__ ExpertWeightGroup expert_weight_group(const uint8_t* block, unsigned group) {
    const unsigned chunk = group / 4;
    const unsigned slice = group % 4;
    if constexpr (Kind == 39) {
        auto pack = [&](unsigned i) {
            unsigned word = 0;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                word |= (unsigned(mx_level(block, i + j)) & 255) << (j * 8);
            return word;
        };
        return {pack(group * 8), pack(group * 8 + 4), mx_scale(block[0])};
    }
    const float base = HalfLoad ? __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(block))) : half_value(block);
    if constexpr (Kind == 8) {
        return {le(block + 2 + group * 8, 4), le(block + 6 + group * 8, 4), base};
    }
    uint64_t grid = 0;
    unsigned signs = 0;
    float scale = 0;
    if constexpr (Kind == 16) {
        const auto* codes = block + 2 + chunk * 8;
        // IQ2_XXS blocks are 66 bytes apart. Only halfword alignment is guaranteed.
        const auto* words = reinterpret_cast<const uint16_t*>(codes + 4);
        const unsigned aux = HalfLoad ? (words[0] | (unsigned(words[1]) << 16)) : le(codes + 4, 4);
        grid = iq2xxs_grid[codes[slice]];
        const unsigned raw = (aux >> (7 * slice)) & 127;
        scale = base * (0.5f + (aux >> 28)) * 0.25f;
#if defined(__HIP__)
        return signed_iq_group(grid, raw, scale);
#else
        if constexpr (ShortTile && !WideGate) {
            const unsigned select = iq2_selectors.xxs[codes[slice]] | iq2_selectors.signs[raw];
            constexpr unsigned positive = 0x002b1908u, negative = 0x00d5e7f8u;
            return {__byte_perm(positive, negative, select),
                    __byte_perm(positive, negative, select >> 16), scale};
        }
        if constexpr (WideGate) {
            // IQ2_XXS stores seven signs and completes even parity.
            signs = raw | ((__popc(raw) & 1) << 7);
        } else {
            signs = ksigns_iq2xs[raw];
        }
#endif
    } else if constexpr (Kind == 17) {
        const unsigned code = le(block + 2 + group * 2, 2);
        scale = base * (0.5f + ((block[66 + chunk] >> (4 * (slice / 2))) & 15)) * 0.25f;
#if defined(__HIP__)
        return signed_iq_group(iq2xs_grid[code & 511], code >> 9, scale);
#else
        const unsigned select = iq2_selectors.levels[code & 511] | iq2_selectors.signs[code >> 9];
        constexpr unsigned positive = 0x002b1908u, negative = 0x00d5e7f8u;
        return {__byte_perm(positive, negative, select),
                __byte_perm(positive, negative, select >> 16), scale};
#endif
    } else if constexpr (Kind == 18) {
        const unsigned aux = le(block + 66 + chunk * 4, 4);
        const auto* codes = block + 2 + group * 2;
        grid = iq3xxs_grid[codes[0]] | (uint64_t(iq3xxs_grid[codes[1]]) << 32);
        scale = base * (0.5f + (aux >> 28)) * 0.5f;
#if defined(__HIP__)
        return signed_iq_group(grid, (aux >> (7 * slice)) & 127, scale);
#else
        signs = ksigns_iq2xs[(aux >> (7 * slice)) & 127];
#endif
    } else if constexpr (Kind == 19 || Kind == 29) {
        const auto [code, negative, factor] = iq1_group<Kind>(block, group);
#if defined(__HIP__)
        // Each selector byte picks 8 * level +/- 1, exactly as in the
        // original integer dot product. The fourth table byte is unused.
        const uint64_t idx = iq1s_grid[code].selectors;
        const unsigned table = negative ? 0x0007fff7u : 0x000901f9u;
        return {__builtin_amdgcn_perm(0, table, unsigned(idx)),
                __builtin_amdgcn_perm(0, table, unsigned(idx >> 32)), factor * 0.125f};
#else
        // Byte lookup inspired by Basalt's packed vector dots:
        // https://github.com/jesdga95/basalt/blob/16917ab4852388d97dd2fe8da85284fef3a2c7f4/src/kernels/cuda/iq_kernels_vecdot.cuh
        // Three signed bytes encode 8*level + offset for levels -1, 0, 1.
        const unsigned idx = iq1s_grid[code].selectors;
        const unsigned table = negative ? 0x0007fff7u : 0x000901f9u;
        return {__byte_perm(table, 0, idx), __byte_perm(table, 0, idx >> 16),
                factor * 0.125f};
#endif
    } else if constexpr (Kind == 22) {
        const unsigned code = block[2 + group] | (((block[66 + chunk] >> (2 * slice)) & 3) << 8);
        grid = iq2s_grid[code];
        signs = block[34 + group];
        scale = base * (0.5f + ((block[74 + chunk] >> (4 * (slice / 2))) & 15)) * 0.25f;
#if defined(__HIP__)
        if constexpr (ShortTile) return signed_iq_group<true>(grid, signs, scale);
#endif
    }
    return {
        apply_codebook_signs(static_cast<uint32_t>(grid), signs & 15),
        apply_codebook_signs(static_cast<uint32_t>(grid >> 32), signs >> 4),
        scale,
    };
}

__device__ __forceinline__ float q8_partial(
    ExpertWeightGroup weight, const ExpertQ8Block* input, unsigned group, float sum) {
    const auto& block = input[group / 4];
    const unsigned at = (group % 4) * 2;
    const int dot = dot_four_bytes(weight.high, block.values[at + 1],
                                    dot_four_bytes(weight.low, block.values[at], 0));
    return fmaf(float(dot), weight.scale * block.scale, sum);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool Paired, bool Compact>
__device__ __forceinline__ float2 expert_q8_row(const uint8_t* row, const ExpertQ8Block* lhs,
    const ExpertQ8Block* rhs, unsigned columns, unsigned lane) {
    float left = 0;
    float right = 0;
#if defined(__HIP__)
#pragma unroll 2
#endif
    for (unsigned group = lane; group < columns / 8; group += Q8Width) {
        const unsigned at = group * 8;
        const auto* block = row + (at / Elements) * Bytes;
        const unsigned within = at % Elements;
        if constexpr (Kind == 10 || Kind == 12) {
            const unsigned channel = within / 32;
            const unsigned i = within % 32;
            unsigned packed_offset, shift, mask;
            float scale, minimum;
            if constexpr (Kind == 10) {
                const unsigned sm = block[within / 16];
                packed_offset = 16 + (within / 128) * 32 + i;
                shift = 2 * (channel % 4);
                mask = 0x03030303;
                scale = half_value(block + 80) * (sm & 15);
                minimum = half_value(block + 82) * (sm >> 4);
            } else {
                const auto sm = get_k_quant_scale(block + 4, channel);
                packed_offset = 16 + (channel / 2) * 32 + i;
                shift = 4 * (channel % 2);
                mask = 0x0f0f0f0f;
                scale = half_value(block) * sm.scale;
                minimum = half_value(block + 2) * sm.offset;
            }
            const uint32_t a = (le(block + packed_offset, 4) >> shift) & mask;
            const uint32_t b = (le(block + packed_offset + 4, 4) >> shift) & mask;
            const auto apply = [&](const ExpertQ8Block* input, float sum) {
                const auto& x = input[group / 4];
                const uint32_t lo = x.values[i / 4], hi = x.values[i / 4 + 1];
                const int dot = dot_four_bytes(b, hi, dot_four_bytes(a, lo, 0));
                const int total = dot_four_bytes(0x01010101, hi, dot_four_bytes(0x01010101, lo, 0));
                return fmaf(x.scale, scale * dot - minimum * total, sum);
            };
            left = apply(lhs, left);
            if constexpr (Paired) right = apply(rhs, right);
        } else {
            const auto weight = expert_weight_group<Kind, false, Compact && Kind == 16>(block, within / 8);
            left = q8_partial(weight, lhs, group, left);
            if constexpr (Paired) right = q8_partial(weight, rhs, group, right);
        }
    }
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
        left += q8_xor(left, distance);
        if constexpr (Paired) right += q8_xor(right, distance);
    }
    return make_float2(left, right);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool FusedGate, bool Compact = true>
__device__ __forceinline__ void apply_expert_q8_pair(const uint8_t* weights, const uint8_t* up,
    const ExpertQ8Block* inputs, float* output, unsigned rows, unsigned columns, unsigned row_id,
    unsigned lane, bool paired, PrefillExpertUse a, PrefillExpertUse b) {
    const auto stride = columns / Q8Width;
    const auto* lhs = inputs + uint64_t(a.token) * stride;
    const auto* rhs = inputs + uint64_t(b.token) * stride;
    const auto offset = uint64_t(row_id) * (columns / Elements) * Bytes;
    const auto* row = weights + offset;
    auto result = paired ? expert_q8_row<Kind, Elements, Bytes, true, Compact>(row, lhs, rhs, columns, lane)
                         : expert_q8_row<Kind, Elements, Bytes, false, Compact>(row, lhs, rhs, columns, lane);
    if constexpr (FusedGate) {
        const auto* up_row = up + offset;
        const auto u = paired ? expert_q8_row<Kind, Elements, Bytes, true, Compact>(up_row, lhs, rhs, columns, lane)
                              : expert_q8_row<Kind, Elements, Bytes, false, Compact>(up_row, lhs, rhs, columns, lane);
        if (lane == 0) {
            result.x = expert_activation(result.x, u.x, a.scale);
            if (paired) result.y = expert_activation(result.y, u.y, b.scale);
        }
    }
    if (lane == 0) {
        output[uint64_t(a.slot) * rows + row_id] = result.x;
        if (paired) output[uint64_t(b.slot) * rows + row_id] = result.y;
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool FusedGate>
__global__ void packed_expert_q8(const uint8_t* weights, const uint8_t* up,
    const ExpertQ8Block* inputs, float* output, const PrefillExpertUse* uses,
    unsigned rows, unsigned columns, unsigned tokens, bool down) {
    const unsigned row_id = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    if (row_id >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const unsigned first = blockIdx.y * 2;
    const bool paired = first + 1 < tokens;
    const unsigned second = first + unsigned(paired);
    auto a = uses[first], b = uses[second];
    if (down) {
        a.token = first;
        b.token = second;
    } else {
        a.slot = first;
        b.slot = second;
    }
    apply_expert_q8_pair<Kind, Elements, Bytes, FusedGate>(
        weights, up, inputs, output, rows, columns, row_id, lane, paired, a, b);
}

// Keep the pair kernel's lane assignment, FMA order and XOR reduction for
// each token. Only the unpack of each group of eight weights is shared.
template <unsigned Kind, unsigned Bytes, unsigned Tile>
__device__ __forceinline__ void iq_rows(const uint8_t* row, const ExpertQ8Block* input,
    const PrefillExpertUse (&use)[Tile], unsigned columns, unsigned lane, float (&sum)[Tile]) {
#if defined(__HIP__)
#pragma unroll 2
#endif
    for (unsigned group = lane; group < columns / 8; group += Q8Width) {
        const auto weight = expert_weight_group<Kind>(row + (group / 32) * Bytes, group % 32);
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            const auto* x = input + uint64_t(use[i].token) * (columns / Q8Width);
            sum[i] = q8_partial(weight, x, group, sum[i]);
        }
    }
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) sum[i] += q8_xor(sum[i], distance);
    }
}

template <unsigned Kind, unsigned Bytes, bool FusedGate, unsigned Tile>
__device__ __forceinline__ void apply_iq_rows(const uint8_t* weights, const uint8_t* up,
    const ExpertQ8Block* inputs, float* output, const PrefillExpertUse (&use)[Tile],
    unsigned rows, unsigned columns, unsigned row, unsigned lane, unsigned count) {
    const auto offset = uint64_t(row) * (columns / 256) * Bytes;
    float result[Tile] = {}, u[Tile] = {};
    iq_rows<Kind, Bytes>(weights + offset, inputs, use, columns, lane, result);
    if constexpr (FusedGate) iq_rows<Kind, Bytes>(up + offset, inputs, use, columns, lane, u);
    if (lane == 0) {
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            if (i >= count) continue;
            float value = result[i];
            if constexpr (FusedGate) value = expert_activation(value, u[i], use[i].scale);
            output[uint64_t(use[i].slot) * rows + row] = value;
        }
    }
}

#if defined(__HIP__)
// Long runs reuse the same signed codes and FP32 scales across token tiles.
template <unsigned Kind, unsigned Bytes, bool Gate>
__global__ void expand_iq(const uint8_t* weights, const uint8_t* up,
                          ExpertWeightGroup* dst, unsigned groups) {
    const unsigned i = blockIdx.x * Threads + threadIdx.x;
    if (i >= groups) return;
    const auto offset = uint64_t(i / 32) * Bytes;
    dst[i] = expert_weight_group<Kind>(weights + offset, i % 32);
    if constexpr (Gate) dst[groups + i] = expert_weight_group<Kind>(up + offset, i % 32);
}

#endif

#if !defined(__HIP__)
// Four warps share a tile. Each position contributes eight 36-byte blocks
// per 256 columns, copied in aligned 16-byte chunks.
template <unsigned Tile>
struct IqInputStage {
    static constexpr unsigned Chunks = 8 * sizeof(ExpertQ8Block) / sizeof(uint4);
    static constexpr unsigned Copies = (Tile * Chunks + Threads - 1) / Threads;
    using Buffer = ExpertQ8Block[2][Tile][8];
    const uint4* source[Copies];
    unsigned source_bytes[Copies];

    __device__ void init(const ExpertQ8Block* input, const PrefillExpertUse* uses,
                         unsigned first, unsigned count, unsigned columns, bool down) {
#pragma unroll
        for (unsigned j = 0; j < Copies; ++j) {
            const unsigned k = threadIdx.x + j * Threads;
            // Zero-fill unused positions instead of repeatedly reading the first token.
            const bool valid = k < Tile * Chunks && k / Chunks < count;
            source_bytes[j] = valid ? sizeof(uint4) : 0;
            const unsigned index = first + (valid ? k / Chunks : 0);
            const unsigned token = down ? index : uses[index].token;
            source[j] = reinterpret_cast<const uint4*>(input + uint64_t(token) * (columns / Q8Width))
                + k % Chunks;
        }
    }

    __device__ void copy(Buffer& buffer, unsigned col) const {
#pragma unroll
        for (unsigned j = 0; j < Copies; ++j) {
            const unsigned k = threadIdx.x + j * Threads;
            if (k < Tile * Chunks) {
                const unsigned dst = __cvta_generic_to_shared(buffer[col % 2]) + k * sizeof(uint4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                    :: "r"(dst), "l"(source[j] + col * Chunks), "r"(source_bytes[j]) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};
#endif

// At each XOR step, the two halves keep different outputs and send the
// partial their partner needs. Lane i * Stride finishes output i using
// the same reduction tree as a full wave. Unused outputs are zero-padded.
template <unsigned Stride, unsigned Count>
__device__ __forceinline__ float scatter_sum(float (&v)[Count], unsigned lane) {
    static_assert(Count * Stride <= Q8Width && Count * Stride >= Q8Width / 2);
#pragma unroll
    for (unsigned d = Q8Width / 2; d >= Stride; d /= 2) {
#pragma unroll
        for (unsigned i = 0; i < d / Stride; ++i) {
            const unsigned other = i + d / Stride;
            const float a = v[i], b = other < Count ? v[other] : 0.0f;
            const float keep = lane & d ? b : a;
            const float send = lane & d ? a : b;
            v[i] = keep + q8_xor(send, d);
        }
    }
#pragma unroll
    for (unsigned d = Stride / 2; d; d /= 2) v[0] += q8_xor(v[0], d);
    return v[0];
}

#if defined(__HIP__)
// Share each Q2_K scale/minimum across eight tokens and the Q8 byte sum
// across four outputs. Preserve the pair kernel's FMA order per lane.
__global__ void tiled_q2_down(const uint8_t* weights, const ExpertQ8Block* inputs,
    float* output, const PrefillExpertUse* uses, unsigned rows, unsigned columns, unsigned tokens) {
    constexpr unsigned Rows = 4, Tile = 8;
    const unsigned row = (blockIdx.y * Q8Waves + threadIdx.x / Q8Width) * Rows;
    if (row >= rows) return;
    const unsigned first = blockIdx.x * Tile;
    const unsigned lane = threadIdx.x % Q8Width;
    float sums[Rows * Tile]{};
    for (unsigned base = 0; base < columns / 256; ++base) {
        uint32_t a[Rows], b[Rows];
        float scale[Rows], minimum[Rows];
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const auto* block = weights + (uint64_t(row + r) * (columns / 256) + base) * 84;
            const unsigned sm = block[lane / 2];
            const auto* p = block + 16 + lane / 16 * 32 + lane % 4 * 8;
            const unsigned shift = (lane / 4 % 4) * 2;
            a[r] = (le(p, 4) >> shift) & 0x03030303;
            b[r] = (le(p + 4, 4) >> shift) & 0x03030303;
            scale[r] = half_value(block + 80) * (sm & 15);
            minimum[r] = half_value(block + 82) * (sm >> 4);
        }
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            const auto& x = inputs[uint64_t(min(first + i, tokens - 1)) * (columns / 32) + base * 8 + lane / 4];
            const auto lo = x.values[lane % 4 * 2], hi = x.values[lane % 4 * 2 + 1];
            const int total = dot_four_bytes(0x01010101, hi, dot_four_bytes(0x01010101, lo, 0));
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const int dot = dot_four_bytes(b[r], hi, dot_four_bytes(a[r], lo, 0));
                auto& sum = sums[r * Tile + i];
                sum = fmaf(x.scale, scale[r] * dot - minimum[r] * total, sum);
            }
        }
    }
    static_assert(Rows * Tile == Q8Width);
    float v = scatter_sum<1>(sums, lane);
    const unsigned pos = first + lane % Tile;
    if (pos < tokens)
        output[uint64_t(uses[pos].slot) * rows + row + lane / Tile] = v;
}
#endif

// Keep the lane assignment and FMA order identical with either layout.
template <unsigned Kind, unsigned Bytes, bool FusedGate, unsigned Tile, unsigned Outputs, bool Expanded, bool Staged, bool Narrow = false,
          bool ScalarOffset = false>
__device__ __forceinline__ void iq_outputs(const uint8_t* weights, const uint8_t* up,
    const ExpertQ8Block* inputs, float* output, const PrefillExpertUse (&use)[Tile],
    unsigned rows, unsigned columns, unsigned row, unsigned lane, unsigned count,
    const PrefillExpertUse* uses, unsigned first, bool down) {
#if !defined(__HIP__)
    IqInputStage<Tile> stage;
    __shared__ __align__(16) typename IqInputStage<Tile>::Buffer buffer;
    if constexpr (Staged) {
        stage.init(inputs, uses, first, count, columns, down);
        stage.copy(buffer, 0);
    }
#endif
    constexpr unsigned Matrices = FusedGate ? 2 * Outputs : Outputs;
    float sums[Matrices][Tile]{};
    for (unsigned group = lane; group < columns / 8; group += Q8Width) {
#if !defined(__HIP__)
        const unsigned col = group / Q8Width;
        if constexpr (Staged) {
            // All warps must finish reading before the next copy reuses the buffer.
            if (col) __syncthreads();
            if (col + 1 < columns / 256) stage.copy(buffer, col + 1);
        }
#endif
#if defined(__HIP__)
        // IQ1_S and IQ2_XXS Gate and Up have the same row stride. Share offsets, not weights.
        // Only use narrow offsets when the whole matrix fits within 4 GiB.
        unsigned offsets[Outputs];
        if constexpr (Narrow) {
#pragma unroll
            for (unsigned j = 0; j < Outputs; ++j) {
                const unsigned r = row + j < rows ? row + j : row;
                offsets[j] = (r * (columns / 256) + group / 32) * Bytes;
            }
        }
#endif
        ExpertWeightGroup codes[Matrices];
#pragma unroll
        for (unsigned m = 0; m < Matrices; ++m) {
            const unsigned index = row + m % Outputs;
            const unsigned r = index < rows ? index : row;
            const auto* src = m < Outputs ? weights : up;
#if defined(__HIP__)
            if constexpr (Narrow) {
                static_assert((Kind == 19 || Kind == 16) && Tile <= 4 && !Expanded);
                // A wave processes one row pair and one 256-element block.
                // Broadcast only the block offset. Each lane still decodes its own group.
                codes[m] = expert_weight_group<Kind, FusedGate, true, Kind == 16 && (!FusedGate || Tile > 1)>(
                    src + (ScalarOffset ? __builtin_amdgcn_readfirstlane(offsets[m % Outputs])
                                        : offsets[m % Outputs]),
                    group % 32);
            } else
#endif
            if constexpr (Expanded) {
                codes[m] = reinterpret_cast<const ExpertWeightGroup*>(src)[r * (columns / 8) + group];
            } else {
                constexpr unsigned groups = Kind == 8 ? 4 : 32;
                const auto offset = (uint64_t(r) * (columns / (groups * 8)) + group / groups) * Bytes;
                codes[m] = expert_weight_group<Kind, FusedGate, (Tile <= 4)>(src + offset, group % groups);
            }
        }
#if !defined(__HIP__)
        if constexpr (Staged) {
            if (col + 1 < columns / 256) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
#endif
#pragma unroll
        for (unsigned i = 0; i < Tile; ++i) {
            const auto* x = inputs + uint64_t(use[i].token) * (columns / Q8Width);
#if !defined(__HIP__)
            if constexpr (Staged) x = buffer[col % 2][i];
#endif
#if defined(__HIP__)
            if constexpr ((Kind == 19 || Kind == 16) && Tile <= 4 && Matrices % 2 == 0) {
                // Interleave two independent rows without reordering either reduction.
                const auto& z = x[group / 4];
                const unsigned j = 2 * (group % 4);
#pragma unroll
                for (unsigned m = 0; m < Matrices; m += 2) {
                    auto l = codes[m], r = codes[m + 1];
                    float ls = l.scale * z.scale, rs = r.scale * z.scale;
                    int ld = dot_four_bytes(l.low, z.values[j], 0);
                    int rd = dot_four_bytes(r.low, z.values[j], 0);
                    ld = dot_four_bytes(l.high, z.values[j + 1], ld);
                    rd = dot_four_bytes(r.high, z.values[j + 1], rd);
                    sums[m][i] = fmaf(float(ld), ls, sums[m][i]);
                    sums[m + 1][i] = fmaf(float(rd), rs, sums[m + 1][i]);
                }
                continue;
            }
#endif
#pragma unroll
            for (unsigned m = 0; m < Matrices; ++m)
                sums[m][i] = q8_partial(codes[m], x, Staged ? lane : group, sums[m][i]);
        }
    }
#if defined(__HIP__)
    if constexpr (Expanded) {
        // Reduce two positions at a time with two lanes per output.
        constexpr unsigned Positions = 2;
        constexpr unsigned Stride = Q8Width / (Outputs * Positions);
        static_assert(Outputs == 8 && Tile == 6);
#pragma unroll
        for (unsigned base = 0; base < Tile; base += Positions) {
            float result[Matrices / Outputs];
#pragma unroll
            for (unsigned p = 0; p < Matrices / Outputs; ++p) {
                float v[Outputs * Positions];
#pragma unroll
                for (unsigned i = 0; i < Outputs * Positions; ++i)
                    v[i] = sums[p * Outputs + i / Positions][base + i % Positions];
                result[p] = scatter_sum<Stride>(v, lane);
            }
            const unsigned i = base + (lane / Stride) % Positions;
            const unsigned r = row + lane / (Stride * Positions);
            if (lane % Stride || r >= rows || i >= count) continue;
            const auto at = uses[first + i];
            float value = result[0];
            if constexpr (FusedGate) value = expert_activation(value, result[1], at.scale);
            output[uint64_t(down ? at.slot : first + i) * rows + r] = value;
        }
        return;
    }
#else
    constexpr bool scatter = Tile >= 4 && !Expanded && Outputs == 2 &&
        (FusedGate ? ((Kind == 16 || Kind == 19 || Kind == 22) &&
                      (Tile <= 10 || (Tile == 12 && Kind != 16) || Tile == 16))
                   : (Staged || (Kind == 22 && Tile >= 6) ||
                      (Kind == 16 && (Tile == 8 || Tile == 12)) ||
                      (Kind == 19 && (Tile == 6 || Tile == 8)) ||
                      (Kind == 17 && Tile == 6)));
    if constexpr (scatter) {
        constexpr unsigned Stride = Tile <= 8 ? 4 : Tile <= 16 ? 2 : 1;
#pragma unroll
        for (unsigned m = 0; m < Matrices; ++m)
            sums[m][0] = scatter_sum<Stride>(sums[m], lane);
        const unsigned i = lane / Stride;
        if (lane % Stride || i >= Tile || i >= count) return;
        const auto at = uses[first + i];
#pragma unroll
        for (unsigned j = 0; j < Outputs; ++j) {
            if (row + j >= rows) continue;
            float value = sums[j][0];
            if constexpr (FusedGate) value = expert_activation(value, sums[Outputs + j][0], at.scale);
            output[uint64_t(down ? at.slot : first + i) * rows + row + j] = value;
        }
        return;
    }
#endif
#pragma unroll
    for (unsigned d = Q8Width / 2; d; d /= 2) {
#pragma unroll
        for (unsigned m = 0; m < Matrices; ++m) {
#pragma unroll
            for (unsigned i = 0; i < Tile; ++i) sums[m][i] += q8_xor(sums[m][i], d);
        }
    }
    if (lane != 0) return;
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) {
        if (i >= count) continue;
#pragma unroll
        for (unsigned j = 0; j < Outputs; ++j) {
            if (row + j >= rows) continue;
            float value = sums[j][i];
            if constexpr (FusedGate) value = expert_activation(value, sums[Outputs + j][i], use[i].scale);
            output[uint64_t(use[i].slot) * rows + row + j] = value;
        }
    }
}

// On RDNA 4, share each activation load between two gate/up pairs or
// four down rows. Each lane still accumulates the same groups in order.
template <unsigned Kind, bool Gate>
constexpr unsigned ShortIqRows =
#if defined(__HIP__)
    (Kind == 16 || Kind == 17 || Kind == 18 || Kind == 22) ? (Gate ? 2 : 4) :
#endif
    1;

template <unsigned Kind, bool Gate, unsigned Tile>
constexpr unsigned PackedRows = [] {
    if constexpr (Kind == 8) return !Gate && Tile <= 6 ? 4u : 2u;
#if !defined(__HIP__)
    if constexpr (Tile == 3 || (!Gate && Tile == 2)) return 2u;
#endif
    return Tile >= 6 ? 2u : ShortIqRows<Kind, Gate>;
}();

template <unsigned Kind, unsigned Bytes, bool FusedGate, unsigned Tile, bool Expanded = false, bool Staged = false>
__global__ void packed_iq_rows(const uint8_t* weights, const uint8_t* up,
    const ExpertQ8Block* inputs, float* output, const PrefillExpertUse* uses,
    unsigned rows, unsigned columns, unsigned tokens, bool down) {
    constexpr unsigned Outputs = Expanded ? 8 : PackedRows<Kind, FusedGate, Tile>;
    const unsigned row = Outputs * ((Expanded ? blockIdx.y : blockIdx.x) * Q8Waves + threadIdx.x / Q8Width);
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const unsigned first = (Expanded ? blockIdx.x : blockIdx.y) * Tile;
    PrefillExpertUse use[Tile];
#pragma unroll
    for (unsigned i = 0; i < Tile; ++i) {
        const unsigned index = first + i < tokens ? first + i : first;
        use[i] = uses[index];
        if (down) use[i].token = index;
        else use[i].slot = index;
    }
    if constexpr (Outputs > 1) {
        iq_outputs<Kind, Bytes, FusedGate, Tile, Outputs, Expanded, Staged>(weights, up, inputs, output, use,
            rows, columns, row, lane, tokens - first, uses, first, down);
        return;
    }

    apply_iq_rows<Kind, Bytes, FusedGate>(weights, up, inputs, output, use,
        rows, columns, row, lane, tokens - first);
}

#if defined(__HIP__)
constexpr unsigned MaxQ8Pairs = 24;
#else
constexpr unsigned MaxQ8Pairs = 36;
#endif
struct Q8ExpertPair {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    PrefillExpertUse uses[2];
    uint32_t hidden_slot;
    uint32_t count;
};
static_assert(sizeof(Q8ExpertPair) == 56);

struct Q8ExpertBatch {
    static constexpr bool merged = false;
    Q8ExpertPair pairs[MaxQ8Pairs];
};

// Only batches with merged pairs need a map from workgroups to pairs.
struct Q8MergedBatch {
    static constexpr bool merged = true;
    Q8ExpertPair pairs[MaxQ8Pairs];
    unsigned first[MaxQ8Pairs];
};

// Short expert batches can share an activation load across adjacent
// weight rows independently of the prefill grid.
template <unsigned Kind, bool Gate>
constexpr unsigned BatchRows =
#if defined(__HIP__)
    // Reuse IQ1_S activations across two gate/up rows or four down rows.
    Kind == 19 ? (Gate ? 2u : 4u) :
#else
    !Gate && Kind == 19 ? 4u :
    !Gate && Kind == 16 ? 2u :
#endif
    ShortIqRows<Kind, Gate>;

template <unsigned Kind, unsigned Elements, unsigned Bytes, bool FusedGate, typename Batch, bool Narrow = false,
          bool ScalarOffset = false>
__global__ void batched_expert_q8(
#if !defined(__HIP__)
    const __grid_constant__
#endif
    Batch batch, const ExpertQ8Block* inputs, float* output,
    unsigned rows, unsigned columns) {
    constexpr unsigned Outputs = BatchRows<Kind, FusedGate>;
    const unsigned row_id = Outputs * (blockIdx.x * Q8Waves + threadIdx.x / Q8Width);
    if (row_id >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    unsigned index = blockIdx.y;
    if constexpr (Batch::merged) index = batch.first[index];
    const auto& pair = batch.pairs[index];
    if constexpr (Batch::merged) {
        if (pair.count > 2) {
            const auto& tail = batch.pairs[index + 1];
            PrefillExpertUse use[4] = {pair.uses[0], pair.uses[1], tail.uses[0], tail.uses[1]};
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned slot = pair.hidden_slot + (i < pair.count ? i : 0);
                if constexpr (FusedGate) use[i].slot = slot;
                else use[i].token = slot;
            }
            if constexpr (Outputs > 1) {
                iq_outputs<Kind, Bytes, FusedGate, 4, Outputs, false, false, Narrow, ScalarOffset>(FusedGate ? pair.gate : pair.down,
                    pair.up, inputs, output, use, rows, columns, row_id, lane, pair.count, nullptr, 0, !FusedGate);
            } else {
                apply_iq_rows<Kind, Bytes, FusedGate>(FusedGate ? pair.gate : pair.down,
                    pair.up, inputs, output, use, rows, columns, row_id, lane, pair.count);
            }
            return;
        }
    }
    auto a = pair.uses[0], b = pair.uses[1];
    const bool paired = pair.count == 2;
    const unsigned first = pair.hidden_slot, second = first + unsigned(paired);
    if constexpr (FusedGate) {
        a.slot = first;
        b.slot = second;
    } else {
        a.token = first;
        b.token = second;
    }
    if constexpr (Outputs > 1) {
        const auto* src = FusedGate ? pair.gate : pair.down;
        if (paired) {
            const PrefillExpertUse use[] = {a, b};
            iq_outputs<Kind, Bytes, FusedGate, 2, Outputs, false, false, Narrow, ScalarOffset>(src, pair.up,
                inputs, output, use, rows, columns, row_id, lane, 2, nullptr, 0, !FusedGate);
        } else {
            const PrefillExpertUse use[] = {a};
            iq_outputs<Kind, Bytes, FusedGate, 1, Outputs, false, false, Narrow, ScalarOffset>(src, pair.up,
                inputs, output, use, rows, columns, row_id, lane, 1, nullptr, 0, !FusedGate);
        }
    } else {
        apply_expert_q8_pair<Kind, Elements, Bytes, FusedGate, !Batch::merged>(FusedGate ? pair.gate : pair.down,
            pair.up, inputs, output, rows, columns, row_id, lane, paired, a, b);
    }
}
} // namespace
