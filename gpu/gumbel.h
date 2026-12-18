// Shared Gumbel-Max coupling from Daliri, Musco and Suresh:
// https://arxiv.org/abs/2408.07978
// Only the sampler is coupled. Window-dependent expert pruning can still
// change target logits, so drafter invariance is not guaranteed.
// For unfiltered temperature-one requests, share a Gumbel variate per
// (position, vocabulary ID) between proposal and target. Neither the draft
// width nor a rejected suffix consumes random numbers for future positions.
namespace sampling {
__device__ void warp_max(float& score, unsigned& id) {
    for (int d = 16; d; d >>= 1) {
#if defined(__HIP__)
        float other = __shfl_down(score, d);
        unsigned key = __shfl_down(id, d);
#else
        float other = __shfl_down_sync(~0u, score, d);
        unsigned key = __shfl_down_sync(~0u, id, d);
#endif
        if (other > score || (other == score && key < id)) {
            score = other;
            id = key;
        }
    }
}

template<bool Final>
__global__ void gumbel_max(Scratch s, const float* logits, const float* bias,
                           unsigned n, uint64_t seed, uint64_t position) {
    constexpr unsigned Warps = Tile / 32;
    __shared__ float scores[Warps];
    __shared__ unsigned ids[Warps];
    unsigned t = threadIdx.x;
    float best = -INFINITY;
    unsigned id = ~0u;
    for (unsigned i = t + blockIdx.x * Tile; i < n; i += gridDim.x * Tile) {
        unsigned key = i;
        float score;
        if constexpr (Final) {
            score = s.scores[i];
            key = s.ids[i];
        } else {
            // Move each of the 2^52 uniform bins to its midpoint so neither
            // endpoint can cause a singularity in the double logarithm.
            double u = uniform(seed, position * 262144ULL + i) + 0x1p-53;
            score = logits[i] + (bias ? bias[i] : 0.f) - float(log(-log(u)));
            if (!isfinite(score)) score = INFINITY;
        }
        if (score > best || (score == best && key < id)) {
            best = score;
            id = key;
        }
    }
    warp_max(best, id);
    if (!(t & 31)) {
        scores[t / 32] = best;
        ids[t / 32] = id;
    }
    __syncthreads();
    if (t < 32) {
        best = t < Warps ? scores[t] : -INFINITY;
        id = t < Warps ? ids[t] : ~0u;
        warp_max(best, id);
        if (!t) {
            if constexpr (Final) {
                // Penalties are disabled for the entire request.
                *s.result = isfinite(best) ? id : ~0u;
            } else {
                s.scores[blockIdx.x] = best;
                s.ids[blockIdx.x] = id;
            }
        }
    }
}
} // namespace sampling

extern "C" int ds_gpu_gumbel(const float* logits, const float* bias, unsigned* data,
                               unsigned n, uint64_t seed, uint64_t position) {
    using namespace sampling;
    if (!n || n > 262144) return RUNTIME(ErrorInvalidValue);
    Scratch s(data, n);
    unsigned blocks = (n + Tile - 1) / Tile;
    gumbel_max<false><<<blocks, Tile>>>(s, logits, bias, n, seed, position);
    auto status = RUNTIME(GetLastError)();
    if (status != RUNTIME(Success)) return status;
    gumbel_max<true><<<1, Tile>>>(s, nullptr, nullptr, blocks, seed, position);
    return RUNTIME(GetLastError)();
}
