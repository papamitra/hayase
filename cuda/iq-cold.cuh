#pragma once
// GB10 cold 5120 x 2304 MoE blocks. Each tile has 32 groups
// of eight neurons. Keep 4*k groups. k=1 keeps 32 and k=2
// keeps 64. Kept groups retain the original quantized codes.
// Zero gate/up scales mask omitted lanes regardless of the Down code.
namespace iq_cold {
// Each matrix has (5120 * 2304) / 256 blocks.
constexpr unsigned Blocks = 46080;
constexpr unsigned Header = 512;
constexpr unsigned Tiles = 9;
constexpr unsigned Groups = Tiles * 32;
template <int Bytes> __device__ inline float sq8(const uint8_t *p, unsigned g) {
    auto v = expert_weight_group<(Bytes == 50 ? 19 : 16)>(p, g);
    int dot = dot_four_bytes(v.low, v.low, dot_four_bytes(v.high, v.high, 0));
    return float(dot) * v.scale * v.scale;
}
template <int G, int D>
__global__ void score(const uint8_t *gate, const uint8_t *up, const uint8_t *down, float *stats) {
    // One warp per neuron, 32x8 values per iteration. Sum the gate/up
    // squared norms row-wise and the down norm over each group of 8.
    unsigned row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float a = 0, b = 0, c = 0;
    for (int i = 0; i < 20; ++i) {
        unsigned o = (row * 20 + i) * G;
        a += sq8<G>(gate + o, lane);
        b += sq8<G>(up + o, lane);
        unsigned j = (row % 8) * 32 + lane + i * 256;
        c += sq8<D>(down + (j * 9 + row / 256) * D, (row % 256 / 8));
    }
    for (int i = 16; i; i >>= 1) {
        a += __shfl_xor_sync(0xffffffff, a, i);
        b += __shfl_xor_sync(0xffffffff, b, i);
        c += __shfl_xor_sync(0xffffffff, c, i);
    }
    if (lane == 0) {
        stats[row] = a * b;
        stats[row + 2304] = c;
    }
}
__global__ void select8(float *raw, uint8_t *order, uint8_t *inverse, unsigned k) {
    unsigned h = blockIdx.x * 256 + threadIdx.x;
    float s = raw[h], t = raw[h + 2304];
    for (int i = 4; i; i >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, i);
        t += __shfl_xor_sync(0xffffffffu, t, i);
    }
    __shared__ float mag[32];
    if (threadIdx.x % 8 == 0)
        mag[threadIdx.x / 8] = s * t;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned n = 0;
        for (int j = 0; j < 32; ++j) {
            int rank = 0;
            for (int a = 0; a < 32; ++a)
                rank += mag[a] > mag[j] || (mag[a] == mag[j] && a < j);
            inverse[blockIdx.x * 32 + j] = rank < 4 * k ? n : 255;
            if (rank < 4 * k)
                order[blockIdx.x * 32 + n++] = j;
        }
    }
}
// Down stores an inverse permutation in the first 288 bytes of
// its header (255 means absent). Follow it by 46080 block scales
// interleaved with 4*k pairs (IQ1_S) or triples (IQ2_XXS). Each
// retained group carries the shared scale bits of its original quartet.
template <int G, int D>
__global__ void pack(const uint8_t *gate, const uint8_t *up, const uint8_t *down, uint8_t *gout,
                     uint8_t *uout, uint8_t *dout, const uint8_t *order, unsigned k) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr unsigned words = 8 * 20 * G / 16;
    constexpr unsigned W = D == 50 ? 2 : 3;
    if (i < words * 4 * k * Tiles) {
        unsigned tile = i / (words * 4 * k),
                 from = tile * 32 + order[tile * 32 + (i / words) % (4 * k)];
        unsigned orig = from * words + i % words;
        reinterpret_cast<uint4 *>(gout)[i] = reinterpret_cast<const uint4 *>(gate)[orig];
        reinterpret_cast<uint4 *>(uout)[i] = reinterpret_cast<const uint4 *>(up)[orig];
    }
    if (i >= Blocks)
        return;
    auto *p = down + i * D;
    auto *q = dout + Header + i * (2 + 4 * k * W);
    q[0] = p[0];
    q[1] = p[1];
    for (unsigned j = 0; j < 4 * k; ++j) {
        unsigned o = order[(i % Tiles) * 32 + j], a = o / 4, b = o % 4;
        if constexpr (D == 50) {
            unsigned h = le(p + 34 + a * 2, 2);
            q[2 + j * W] = p[2 + o];
            q[3 + j * W] = ((h >> (b * 3)) & 7) | ((h >> 12) << 3);
        } else {
            unsigned h = le(p + 6 + a * 8, 4);
            q[2 + j * W] = p[2 + a * 8 + b];
            q[3 + j * W] = ((h >> (b * 7)) & 127);
            q[4 + j * W] = h >> 28;
        }
    }
}
template <int G, int D>
__global__ void restore(const uint8_t *gate, const uint8_t *up, const uint8_t *down, uint8_t *gout,
                        uint8_t *uout, uint8_t *dout, unsigned k) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr unsigned words = 8 * 20 * G / 16;
    constexpr unsigned W = D == 50 ? 2 : 3;
    if (i < words * Groups) {
        unsigned tile = i / (words * 32), group = down[i / words];
        unsigned src = (tile * 4 * k + group) * words + i % words;
        auto zero = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4 *>(gout)[i] =
            group < 4 * k ? reinterpret_cast<const uint4 *>(gate)[src] : zero;
        reinterpret_cast<uint4 *>(uout)[i] =
            group < 4 * k ? reinterpret_cast<const uint4 *>(up)[src] : zero;
    }
    // Decode one quartet per thread. Adjacent lanes own consecutive
    // fields of one Down block, including its shared scale bits.
    unsigned block = i / 8;
    if (block >= Blocks)
        return;
    unsigned a = i % 8;
    auto *q = reinterpret_cast<uint16_t *>(dout + block * D);
    auto *p = down + Header + block * (2 + 4 * k * W);
    if (a == 0)
        q[0] = *reinterpret_cast<const uint16_t *>(p);
    unsigned aux = 0, codes = 0;
#pragma unroll
    for (unsigned b = 0; b < 4; ++b) {
        unsigned j = down[(block % Tiles) * 32 + a * 4 + b];
        if (j < 4 * k) {
            codes |= unsigned(p[2 + j * W]) << (8 * b);
            if constexpr (D == 50) {
                unsigned h = p[3 + j * W];
                aux |= ((h & 7) << (3 * b)) | ((h >> 3) << 12);
            } else {
                aux |= (unsigned(p[3 + j * W]) << (7 * b)) | (unsigned(p[4 + j * W]) << 28);
            }
        }
    }
    unsigned pos = 1 + a * (D == 50 ? 2 : 4);
    q[pos] = codes;
    q[pos + 1] = codes >> 16;
    if constexpr (D == 50)
        q[17 + a] = aux;
    else {
        q[pos + 2] = aux;
        q[pos + 3] = aux >> 16;
    }
}
template <int G, int D>
static int invoke(uint8_t *const *a, uint8_t *const *b, uint8_t *tmp, unsigned k) {
    if (tmp) {
        auto *order = tmp + 2 * 2304 * 4;
        score<G, D><<<Groups, 256>>>(a[0], a[1], a[2], reinterpret_cast<float *>(tmp));
        if (auto e = cudaGetLastError(); e != cudaSuccess)
            return e;
        select8<<<Tiles, 256>>>(reinterpret_cast<float *>(tmp), order, b[2], k);
        if (auto e = cudaGetLastError(); e != cudaSuccess)
            return e;
        const unsigned words = (G * Blocks / 16 / 8) * k;
        const unsigned n = words > Blocks ? words : Blocks;
        pack<G, D><<<(n + 255) / 256, 256>>>(a[0], a[1], a[2], b[0], b[1], b[2], order, k);
    } else {
        restore<G, D><<<(8 * Blocks + 255) / 256, 256>>>(a[0], a[1], a[2], b[0], b[1], b[2], k);
    }
    return cudaGetLastError();
}
} // namespace iq_cold
extern "C" int ds_gpu_cold_iq(uint8_t *const *a, uint8_t *const *b, uint8_t *tmp, unsigned g,
                              unsigned d, unsigned k) {
    using namespace iq_cold;
    if (!a || !b || (k != 1 && k != 2))
        return cudaErrorInvalidValue;
    if (g == 50 && d == 50)
        return invoke<50, 50>(a, b, tmp, k);
    if (g == 50 && d == 66)
        return invoke<50, 66>(a, b, tmp, k);
    if (g == 66 && d == 66)
        return invoke<66, 66>(a, b, tmp, k);
    return cudaErrorInvalidValue;
}
