// Shared synthetic data and deterministic routing for GB10 benchmarks.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <type_traits>
#include "../gpu/quant-kernel.h"
#include "../gpu/attention-kernel.h"
#include "../gpu/expert-q8-kernel.h"

#define CHECK(call) do { auto e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

namespace {
constexpr unsigned Experts = 384, Top = 6, Window = 6;
constexpr unsigned Matrix = 5120 * 2304 / 256 * 50;
struct Choice { unsigned id; float logit; };
struct Resident { const uint8_t *gate, *up, *down; };
struct Plan {
    unsigned fallback;
    Q8ExpertPair pairs[Window * Top];
};

// Index every binary32 magnitude in [1/8,16). Only the transcendental part
// depends on host libm. Outside the table we replay the entire MoE on CPU.
constexpr unsigned First = 0x3e000000, End = 0x41800000;
float correction(float x) { return std::log1p(std::exp(-std::abs(x))); }

template<bool Lookup>
__global__ void plan_routes(const Choice* choices, const Resident* resident, const float* lut,
                            unsigned limit, Plan* plan) {
    unsigned token = threadIdx.x / 32, rank = threadIdx.x % 32;
    unsigned index = token * Top + rank;
    float score = 0;
    unsigned id = 0;
    // A tie sentinel in slot zero invalidates the other choices in the row.
    if (choices[token * Top].id >= Experts) {
        if (!rank) atomicOr(&plan->fallback, 1u);
        return;
    }
    if (rank < Top) {
        auto c = choices[index];
        if (c.id >= Experts || !resident[c.id].gate || !resident[c.id].up || !resident[c.id].down) {
            atomicOr(&plan->fallback, 2u);
        } else {
            id = c.id;
            unsigned key = __float_as_uint(fabsf(c.logit)) - First;
            if (Lookup && key >= End - First) atomicOr(&plan->fallback, 4u);
            else {
                float tail = Lookup ? lut[key] : log1pf(expf(-fabsf(c.logit)));
                score = sqrtf(fmaxf(0.f, c.logit) + tail);
            }
        }
    }
    float sum = 0;
    for (unsigned k = 0; k < Top; ++k) sum += __shfl_sync(0xffffffff, score, k);
    float scale = 1.5f * score / (sum + 1e-20f);
    unsigned stronger = 0;
    for (unsigned k = 0; k < Top; ++k) {
        float other = __shfl_sync(0xffffffff, scale, k);
        stronger += other > scale || (other == scale && k > rank);
    }
    if (rank >= Top) return;
    // Keep original output slots. Equal weakest scales are removed first
    // in rank order, as in cap_ranked_routes. Shared occupies slot zero.
    auto r = resident[id];
    auto& pair = plan->pairs[index];
    pair.gate = r.gate;
    pair.up = r.up;
    pair.down = r.down;
    pair.uses[0] = {token, token * (Top + 1) + rank + 1, scale};
    pair.hidden_slot = index;
    pair.count = stronger < limit;
}

// No choice download or host launch decision between top-k and the real
// fused IQ1_S gate/up. Invalid windows leave the entire output untouched.
template<unsigned Rows, typename Source>
__global__ void consume(const __grid_constant__ Source source, const ExpertQ8Block* input, float* out) {
    if constexpr (std::is_pointer_v<Source>) {
        if (source->fallback) return;
    }
    const auto& p = [&]() -> const Q8ExpertPair& {
        if constexpr (std::is_pointer_v<Source>) return source->pairs[blockIdx.y];
        else return source.pairs[blockIdx.y];
    }();
    if (!p.count) return;
    unsigned row = blockIdx.x * Q8Waves + threadIdx.x / 32;
    auto use = p.uses[0];
    use.slot = p.hidden_slot;
    if constexpr (Rows > 1) {
        PrefillExpertUse uses[] = {use};
        iq_outputs<19,50,true,1,Rows,false,false>(p.gate, p.up, input, out, uses, 2304, 5120,
                                                   row * Rows, threadIdx.x % 32, 1, nullptr, 0, false);
    } else apply_expert_q8_pair<19,256,50,true>(p.gate, p.up, input, out, 2304, 5120,
                                         row, threadIdx.x % 32, false, use, use);
}

Plan reference(const Choice* c, const Resident* resident, unsigned tokens, unsigned limit) {
    Plan host{};
    for (unsigned t = 0; t < tokens; ++t) {
        float scores[Top], sum = 0;
        for (unsigned i = 0; i < Top; ++i) {
            float x = c[t * Top + i].logit;
            scores[i] = std::sqrt(std::max(0.f, x) + correction(x));
            sum += scores[i];
        }
        auto p = host.pairs + t * Top;
        for (unsigned i = 0; i < Top; ++i) {
            auto id = c[t * Top + i].id;
            if (id >= Experts) exit(2);
            auto r = resident[id];
            p[i].gate = r.gate;
            p[i].up = r.up;
            p[i].down = r.down;
            p[i].uses[0] = {t, t * (Top + 1) + i + 1, 1.5f * scores[i] / (sum + 1e-20f)};
            p[i].hidden_slot = t * Top + i;
            p[i].count = 1;
        }
        for (unsigned n = Top; n > limit; --n) {
            unsigned weakest = Top;
            for (unsigned i = 0; i < Top; ++i)
                if (p[i].count && (weakest == Top || p[i].uses[0].scale < p[weakest].uses[0].scale))
                    weakest = i;
            p[weakest].count = 0;
        }
    }
    return host;
}

template<typename T> T* upload(const std::vector<T>& v) {
    T* d;
    CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}
}
