// nvcc -O3 -std=c++17 -arch=sm_121 tools/gb10_iq1.cu -o /tmp/iq1 && /tmp/iq1
// Synthetic decode microbenchmark. No GGUF files or model buffers are modified.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "../gpu/quant-kernel.h"
#include "../gpu/attention-kernel.h"
#include "../gpu/expert-q8-kernel.h"
#include "../cuda/iq1-short.cuh"

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)

namespace {
constexpr unsigned Blocks = 5120 * 2304 / 256;
constexpr unsigned Matrix = Blocks * 50;
constexpr unsigned Split = 119; // Test-only template tag, never a GGUF type.
template <> constexpr unsigned BatchRows<Split, false> = 2;

template<unsigned Span>
__device__ __forceinline__ ExpertWeightGroup read_planes(const uint8_t* tile, unsigned i, unsigned group) {
    const float base = half_value(tile + Span * 48 + i * 2);
    const unsigned high = le(tile + Span * 32 + i * 16 + group / 4 * 2, 2);
    const unsigned code = tile[i * 32 + group] | (((high >> (3 * (group % 4))) & 7) << 8);
    const unsigned idx = iq1s_grid[code].selectors;
    const unsigned table = (high & 0x8000) ? 0x0007fff7u : 0x000901f9u;
    return {__byte_perm(table, 0, idx), __byte_perm(table, 0, idx >> 16),
            base * (2 * ((high >> 12) & 7) + 1) * 0.125f};
}

// A tile of 16 blocks occupies 800 bytes. Matrix bases and tiles must be
// 32-byte aligned. The inverse of 50/2 modulo 16 is 9.
__device__ __forceinline__ ExpertWeightGroup split_group(const uint8_t* block, unsigned group) {
    const unsigned i = ((uintptr_t(block) >> 1) * 9) & 15;
    const auto* tile = block - i * 50;
    return read_planes<16>(tile, i, group);
}
template <> __device__ __forceinline__ ExpertWeightGroup
expert_weight_group<Split, false, false>(const uint8_t* block, unsigned g) { return split_group(block, g); }
template <> __device__ __forceinline__ ExpertWeightGroup
expert_weight_group<Split, false, true>(const uint8_t* block, unsigned g) { return split_group(block, g); }

template<bool Reverse, unsigned Span = 16>
__global__ void transpose_iq1(const uint8_t* src, uint8_t* dst) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = j % Span, tile = (j / Span) * (Span * 50);
    for (unsigned k = 0; k < 50; ++k) {
        unsigned a = j * 50 + k;
        unsigned b = tile + (k < 2 ? Span * 48 + i * 2 + k :
                             k < 34 ? i * 32 + k - 2 : Span * 32 + i * 16 + k - 34);
        dst[Reverse ? a : b] = src[Reverse ? b : a];
    }
}

// Fixed-shape control isolates the layout change from loop specialization.
template<bool Planes, bool Gate, unsigned Uses>
__global__ void fixed(const __grid_constant__ Q8ExpertBatch batch, ExpertQ8Block* input, float* out) {
    constexpr unsigned rows = Gate ? 2304 : 5120, cols = Gate ? 5120 : 2304;
    const auto& p = batch.pairs[blockIdx.y];
    unsigned lane = threadIdx.x % 32;
    unsigned row = (blockIdx.x * Q8Waves + threadIdx.x / 32) * (Gate ? 1 : 2);
    float sums[2][Uses]{};
#pragma unroll 1
    for (unsigned j = 0; j < cols / 256; ++j) {
        for (unsigned m = 0; m < 2; ++m) {
            unsigned i = (row + (Gate ? 0 : m)) * (cols / 256) + j;
            auto src = Gate ? (m ? p.up : p.gate) : p.down;
            auto w = Planes ? read_planes<Blocks>(src, i, lane)
                            : expert_weight_group<19>(src + i * 50, lane);
            for (unsigned u = 0; u < Uses; ++u) {
                unsigned t = Gate ? p.uses[u].token : p.hidden_slot + u;
                sums[m][u] = q8_partial(w, input + t * (cols / 32), j * 32 + lane, sums[m][u]);
            }
        }
    }
    for (unsigned d = 16; d; d /= 2)
        for (auto& v : sums) for (float& a : v) a += q8_xor(a, d);
    if (!lane) for (unsigned u = 0; u < Uses; ++u) {
        unsigned slot = Gate ? p.hidden_slot + u : p.uses[u].slot;
        auto dst = out + slot * rows + row;
        if constexpr (Gate) dst[0] = expert_activation(sums[0][u], sums[1][u], p.uses[u].scale);
        else { dst[0] = sums[0][u]; dst[1] = sums[1][u]; }
    }
}

template<bool Planes, bool Gate>
void launch_fixed(Q8ExpertBatch b, unsigned n, unsigned uses, ExpertQ8Block* x, float* y) {
    dim3 grid((Gate ? 2304 : 2560) / Q8Waves, n);
    if (uses == 1) fixed<Planes,Gate,1><<<grid, Threads>>>(b, x, y);
    else fixed<Planes,Gate,2><<<grid, Threads>>>(b, x, y);
}

template<typename T> T* allocate(size_t n) {
    T* p;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template<unsigned Kind, bool Gate>
void launch(Q8ExpertBatch batch, unsigned count, ExpertQ8Block* x, float* out) {
    constexpr unsigned rows = Gate ? 2304 : 5120;
    dim3 grid(rows / (BatchRows<Kind, Gate> * Q8Waves), count);
    batched_expert_q8<Kind, 256, 50, Gate><<<grid, Threads>>>(batch, x, out, rows, Gate ? 5120 : 2304);
}

template<unsigned Variants, typename Run>
void measure(Run run, unsigned repetitions, cudaEvent_t start, cudaEvent_t end) {
    float us[Variants][11];
    for (unsigned j = 0; j < 11; ++j) for (unsigned z = 0; z < Variants; ++z) {
        unsigned k = (j + z) % Variants;
        run(k);
        CHECK(cudaEventRecord(start));
        for (unsigned i = 0; i < repetitions; ++i) run(k);
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, end));
        us[k][j] = ms * 1000 / repetitions;
    }
    for (auto& t : us) {
        std::sort(t, t + 11);
        printf(" %.2f", t[5]);
    }
}
}
int main() {
    std::mt19937 rng(42);
    constexpr unsigned bytes = Matrix * 36;
    static_assert(bytes % (256 * 50) == 0);
    std::vector<uint8_t> w(bytes), back(bytes);
    for (auto& b : w) b = rng();
    for (unsigned i = 1; i < bytes; i += 50) w[i] = 0x1c;
    auto raw = allocate<uint8_t>(bytes), split = allocate<uint8_t>(bytes), tmp = allocate<uint8_t>(bytes);
    CHECK(cudaMemcpy(raw, w.data(), bytes, cudaMemcpyHostToDevice));
    transpose_iq1<false><<<bytes / (256 * 50), 256>>>(raw, split);
    transpose_iq1<true><<<bytes / (256 * 50), 256>>>(split, tmp);
    CHECK(cudaMemcpy(back.data(), tmp, bytes, cudaMemcpyDeviceToHost));
    if (back != w) return 2;
    auto planes = allocate<uint8_t>(bytes);
    transpose_iq1<false,Blocks><<<bytes / (256 * 50), 256>>>(raw, planes);
    transpose_iq1<true,Blocks><<<bytes / (256 * 50), 256>>>(planes, tmp);
    CHECK(cudaMemcpy(back.data(), tmp, bytes, cudaMemcpyDeviceToHost));
    if (back != w) return 2;
    CHECK(cudaFree(tmp));
    std::vector<ExpertQ8Block> x(5120 / 32 * 36);
    for (auto& q : x) {
        q.scale = 0.0007f;
        for (auto& i : q.values) i = rng();
    }
    auto input = allocate<ExpertQ8Block>(x.size());
    CHECK(cudaMemcpy(input, x.data(), x.size() * sizeof(x[0]), cudaMemcpyHostToDevice));
    auto out = allocate<float>(5120 * 36);
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    puts("pairs pattern(0=mixed) generic_us short_us");
    for (unsigned n = 1; n <= 6; ++n) for (unsigned pattern : {0, 1, 2}) {
        Q8ExpertBatch batch{};
        unsigned slots = 0;
        for (unsigned j = 0; j < n; ++j) {
            auto& p = batch.pairs[j];
            p.gate = raw + j * 2 * Matrix;
            p.up = p.gate + Matrix;
            p.hidden_slot = slots;
            p.count = pattern ? pattern : 2 - j % 2;
            for (unsigned i = 0; i < p.count; ++i)
                p.uses[i] = {(slots + i + 3) % 6, 35 - slots - i, 0.13f * (j + 1 + i)};
            slots += p.count;
        }
        auto run = [&](bool fast) {
            if (fast && launch_iq1_short_gate(batch, n, input, out)) return;
            launch<19,true>(batch, n, input, out);
        };
        size_t size = slots * 2304 * sizeof(float);
        std::vector<uint8_t> bits[2];
        for (unsigned k : {0, 1}) {
            bits[k].resize(size);
            CHECK(cudaMemset(out, k + 1, size));
            run(k);
            CHECK(cudaMemcpy(bits[k].data(), out, size, cudaMemcpyDeviceToHost));
        }
        if (bits[0] != bits[1]) return 4;
        printf("%u %u", n, pattern);
        measure<2>(run, 32, start, end);
        puts("");
    }
    puts("projection experts uses raw_us tile_us fixed_raw_us planes_us");
    for (bool gate : {true, false}) for (unsigned n : {6, 12, 18}) for (unsigned uses : {1, 2}) {
        Q8ExpertBatch batches[4]{};
        for (unsigned k : {0, 1, 2, 3}) for (unsigned t = 0; t < n; ++t) {
            auto& p = batches[k].pairs[t];
            p.gate = (k == 3 ? planes : k == 1 ? split : raw) + t * 2 * Matrix;
            p.up = p.gate + Matrix;
            p.down = p.gate;
            p.count = uses;
            p.hidden_slot = t * uses;
            for (unsigned i = 0; i < uses; ++i) p.uses[i] = {i, t * uses + i, 0.32f};
        }
        auto run = [&](unsigned k) {
            if (k >= 2) {
                if (gate && k == 3) launch_fixed<true,true>(batches[k], n, uses, input, out);
                else if (gate) launch_fixed<false,true>(batches[k], n, uses, input, out);
                else if (k == 3) launch_fixed<true,false>(batches[k], n, uses, input, out);
                else launch_fixed<false,false>(batches[k], n, uses, input, out);
            } else if (gate) {
                if (k) launch<Split,true>(batches[k], n, input, out);
                else launch<19,true>(batches[k], n, input, out);
            } else {
                if (k) launch<Split,false>(batches[k], n, input, out);
                else launch<19,false>(batches[k], n, input, out);
            }
        };
        size_t size = (gate ? 2304 : 5120) * n * uses * sizeof(float);
        std::vector<uint8_t> results[4];
        for (unsigned k : {0, 1, 2, 3}) {
            results[k].resize(size);
            CHECK(cudaMemset(out, k + 1, size));
            run(k);
            CHECK(cudaMemcpy(results[k].data(), out, size, cudaMemcpyDeviceToHost));
        }
        for (unsigned k : {1, 2, 3}) if (results[0] != results[k]) return 3;
        printf("%s %u %u", gate ? "gate" : "down", n, uses);
        measure<4>(run, 16, start, end);
        puts("");
    }
}
