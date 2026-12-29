// Sort once to apply exact top-k, min-p and nucleus truncation in that order.
// The radix sort is stable, so equal logits retain ascending vocabulary IDs.
#if defined(__HIP__)
#include <hipcub/device/device_radix_sort.hpp>
namespace sample_sort = hipcub;
#else
#include <cub/device/device_radix_sort.cuh>
namespace sample_sort = cub;
#endif

namespace sampling {
constexpr unsigned Tile = 256;
constexpr unsigned Prompt = 1u << 31;
struct Options {
    uint64_t seed, position;
    unsigned top_k;
    float temperature, top_p, min_p, repetition, frequency, presence;
};

// Counts, result + padding, two ID arrays and two score arrays.
inline size_t mass_offset(unsigned n) {
    return ((size_t(n) * 5 + 3) / 2) * sizeof(double);
}
inline size_t sort_offset(unsigned n) {
    return (mass_offset(n) + ((n + Tile - 1) / Tile) * sizeof(double) + 255) & ~size_t(255);
}

struct Scratch {
    unsigned *counts, *result, *ids, *order;
    float *scores, *sorted;
    double *mass;
    size_t offset;
    Scratch(unsigned* data, unsigned n) {
        counts = data;
        result = counts + n;
        ids = result + 2;
        order = ids + n;
        scores = reinterpret_cast<float*>(order + n);
        sorted = scores + n;
        // Round up for double alignment and the sort library's temporary storage.
        mass = reinterpret_cast<double*>(data + mass_offset(n) / sizeof(unsigned));
        offset = sort_offset(n);
    }
};

__global__ void prepare(const float* logits, Scratch s, unsigned n, Options opt, const float* bias) {
    unsigned i = blockIdx.x * Tile + threadIdx.x;
    if (i >= n) return;
    unsigned seen = s.counts[i], count = seen & ~Prompt;
    float score = logits[i];
    if (bias) score += bias[i];
    if (seen) score = score < 0 ? score * opt.repetition : score / opt.repetition;
    if (count) score -= opt.frequency * count + opt.presence;
    s.scores[i] = isfinite(score) ? score : INFINITY;
    s.ids[i] = i;
}

__global__ void weights(Scratch s, unsigned limit, Options opt) {
    __shared__ double sums[Tile];
    unsigned t = threadIdx.x, i = blockIdx.x * Tile + t;
    float w = 0;
    if (i < limit) {
        w = opt.temperature == 0 ? float(i == 0) : expf((s.sorted[i] - s.sorted[0]) / opt.temperature);
        if (w < opt.min_p) w = 0;
        s.scores[i] = w;
    }
    sums[t] = w;
    for (unsigned stride = Tile / 2; stride; stride >>= 1) {
        __syncthreads();
        if (t < stride) sums[t] += sums[t + stride];
    }
    if (!t) s.mass[blockIdx.x] = sums[0];
}

// Counter-based SplitMix64. Only tokens selected by the target consume a position.
__device__ double uniform(uint64_t seed, uint64_t position) {
    uint64_t z = seed + (position + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return double((z ^ (z >> 31)) >> 12) * (1.0 / 4503599627370496.0);
}

// Resolve a CDF boundary from tile masses, then scan only its last tile.
__device__ unsigned locate(Scratch s, unsigned limit, double threshold, double& sum, bool inclusive) {
    sum = 0;
    unsigned i = 0;
    for (; i + Tile < limit; i += Tile) {
        double next = sum + s.mass[i / Tile];
        if (inclusive ? next >= threshold : next > threshold) break;
        sum = next;
    }
    for (; i < limit; ++i) {
        sum += s.scores[i];
        if (inclusive ? sum >= threshold : sum > threshold) return i;
    }
    return limit - 1;
}

__global__ void draw(Scratch s, unsigned limit, Options opt) {
    if (!isfinite(s.sorted[0])) {
        *s.result = ~0u;
        return;
    }
    double total = 0;
    for (unsigned i = 0; i < limit; i += Tile) total += s.mass[i / Tile];
    if (opt.top_p < 1)
        limit = locate(s, limit, total * opt.top_p, total, true) + 1;
    double unused;
    unsigned id = s.order[locate(s, limit, total * uniform(opt.seed, opt.position), unused, false)];
    ++s.counts[id];
    *s.result = id;
}
} // namespace sampling

extern "C" int ds_gpu_sample_workspace(unsigned n, size_t* bytes) {
    using namespace sampling;
    size_t tmp = 0;
    float *a = nullptr, *b = nullptr;
    unsigned *c = nullptr, *d = nullptr;
    auto status = sample_sort::DeviceRadixSort::SortPairsDescending(nullptr, tmp, a,b,c,d,int(n));
    *bytes = sort_offset(n) + tmp;
    return status;
}

static int sample_with_bias(const float* logits, unsigned* data, size_t bytes, unsigned n,
                             const sampling::Options* opts, const float* bias) {
    using namespace sampling;
    Scratch s(data,n);
    if (s.offset >= bytes) return RUNTIME(ErrorInvalidValue);
    prepare<<<(n+Tile-1)/Tile,Tile>>>(logits,s,n,*opts,bias);
    auto status = RUNTIME(GetLastError)();
    if (status != RUNTIME(Success)) return status;
    size_t tmp = bytes - s.offset;
    status = sample_sort::DeviceRadixSort::SortPairsDescending(data + s.offset/4, tmp,
        s.scores,s.sorted,s.ids,s.order,int(n));
    if (status != RUNTIME(Success)) return status;
    unsigned limit = opts->top_k && opts->top_k < n ? opts->top_k : n;
    weights<<<(limit+Tile-1)/Tile,Tile>>>(s,limit,*opts);
    status = RUNTIME(GetLastError)();
    if (status != RUNTIME(Success)) return status;
    draw<<<1,1>>>(s,limit,*opts);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_sample(const float* logits, unsigned* data, size_t bytes, unsigned n,
                             const sampling::Options* opts) {
    return sample_with_bias(logits, data, bytes, n, opts, nullptr);
}

// Nano aliases the original entry point and has its own sampler.
#ifndef ds_gpu_sample
extern "C" int ds_gpu_sample_biased(const float* logits, unsigned* data, size_t bytes, unsigned n,
                                    const sampling::Options* opts, const float* bias) {
    return sample_with_bias(logits, data, bytes, n, opts, bias);
}
#endif
#include "gumbel.h"
