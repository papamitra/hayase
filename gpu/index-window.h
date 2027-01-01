#pragma once

// Select the 512th score in four radix passes. Equal scores prefer earlier
// positions. A second scan emits winners in causal order, not score order.
__device__ inline unsigned index_rank(float x) {
    unsigned b = __float_as_uint(x);
    return (b >> 31) ? b : ~(b ^ 0x80000000u);
}

// Layer 20 ranks blocks by their maximum. The newest partial block
// receives the same positive infinity used by the reference selector.
__global__ void index_block_max(const float* scores, unsigned width, unsigned start,
                                float* maxima, unsigned stride) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned n = start + blockIdx.y + 1;
    if (j * 8 >= n) return;
    scores += blockIdx.y * width + j * 8;
    float best = -INFINITY;
    if ((j+1)*8 >= n) best = INFINITY;
    else for (unsigned k = 0; k < 8; ++k) best = fmaxf(best, scores[k]);
    maxima[blockIdx.y * stride + j] = best;
}

template<unsigned Limit = 512, bool Compact = false>
__global__ void index_top(const float* scores, unsigned stride, unsigned start,
                          unsigned ratio, unsigned* rows, const unsigned* map) {
    const unsigned pos = start + blockIdx.x;
    unsigned n = (pos + 1) / ratio;
    if constexpr (Limit == 2048) n = (n + 7) / 8;
    if constexpr (Compact) {
        map += blockIdx.x * 2048;
        n = 2047 * 8 + min(8u, n - map[2047]*8);
    }
    if (n < Limit) return;
    scores += blockIdx.x * stride;
    rows += (pos % 128) * Limit;
    const unsigned t = threadIdx.x;
    __shared__ unsigned hist[256], cutoff, needed, base, scan[8];
    if (!t) { cutoff = 0; needed = Limit; base = 0; }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        for (unsigned i = t; i < n; i += 256) {
            unsigned key = index_rank(scores[i]);
            if ((key & mask) == cutoff) atomicAdd(hist + ((key >> shift) & 255), 1u);
        }
        __syncthreads();
        if (!t) {
            unsigned k = needed, j = 0;
            while (j < 255 && k > hist[j]) k -= hist[j++];
            cutoff |= j << shift;
            needed = k;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned lane = t % 32, wave = t / 32;
    const unsigned before = (1u << lane) - 1;
    for (unsigned i = 0; i < n; i += 256) {
        unsigned key = i+t < n ? index_rank(scores[i+t]) : ~0u;
        bool tie = i+t < n && key == cutoff;
        unsigned equal = unsigned(__ballot(tie));
        if (!lane) scan[wave] = __popc(equal);
        __syncthreads();
        unsigned rank = __popc(equal & before);
        for (unsigned j = 0; j < wave; ++j) rank += scan[j];
        bool keep = key < cutoff || (tie && rank < needed);
        __syncthreads();
        if (!t) {
            unsigned num = 0;
            for (unsigned j = 0; j < 8; ++j) num += scan[j];
            needed -= min(needed,num);
        }
        __syncthreads();
        unsigned votes = unsigned(__ballot(keep));
        if (!lane) scan[wave] = __popc(votes);
        __syncthreads();
        unsigned offset = base + __popc(votes & before);
        for (unsigned j = 0; j < wave; ++j) offset += scan[j];
        if (keep) rows[offset] = Compact ? map[(i+t)/8]*8 + (i+t)%8 : i+t;
        __syncthreads();
        if (!t) for (unsigned j = 0; j < 8; ++j) base += scan[j];
        __syncthreads();
    }
}
extern "C" int ds_gpu_index_blocks(const float* scores, unsigned start, unsigned n,
                                     unsigned* blocks, float* scratch) {
    if (!n || n>6 || start < 16384 || start%128+n>128) return hipErrorInvalidValue;
    const unsigned stride = (start+n+7)/8;
    index_block_max<<<dim3((stride+127)/128,n),128>>>(scores,start+n,start,scratch,stride);
    auto status=hipGetLastError();
    if (status != hipSuccess) return status;
    index_top<2048><<<n,256>>>(scratch,stride,start,1,blocks,nullptr);
    return hipGetLastError();
}
extern "C" int ds_gpu_index_compact(const float* scores, unsigned start, unsigned n,
                                     unsigned* rows, const unsigned* map) {
    if (!n || n>6 || start < 16384 || start%128+n>128) return hipErrorInvalidValue;
    index_top<512,true><<<n,256>>>(scores,16384,start,1,rows,map);
    return hipGetLastError();
}
extern "C" int ds_gpu_index_top(const float* scores, unsigned stride, unsigned start,
                               unsigned ratio, unsigned n, unsigned* rows) {
    if (!n || n > 6 || !ratio || (start+n)/ratio > stride) return hipErrorInvalidValue;
    index_top<><<<n,256>>>(scores,stride,start,ratio,rows,nullptr);
    return hipGetLastError();
}
// Each even position has a private slot until the speculative window commits.
// An odd start may refer to the preceding window, never to a newly written slot.
__global__ void compress_window(float* out, float* journal, const float* v, const float* g,
                               unsigned start, const float* norm, float epsilon) {
#pragma clang fp contract(off)
    const unsigned i = blockIdx.x;
    const unsigned pos = start + i;
    const unsigned t = threadIdx.x;
    const bool paired = g != nullptr;
    if (paired && !(pos & 1)) {
        auto* dst = journal + (pos / 2 % 8) * 1024;
        for (unsigned j = t; j < 512; j += blockDim.x) {
            dst[j] = v[i * 512 + j];
            dst[j + 512] = g[i * 512 + j];
        }
        return;
    }
    __shared__ float squares[512], scale;
    float x[2];
    for (unsigned k = 0; k < 2; ++k) {
        const unsigned j = t + k * 256;
        const unsigned at = i * 512 + j;
        x[k] = v[at];
        if (paired) {
            const auto* prev = journal + (pos / 2 % 8) * 1024;
            const float left = i ? v[at - 512] : prev[j];
            const float gate = i ? g[at - 512] : prev[512 + j];
            const float weight = 1.f / (1.f + float(exp(double(-(g[at] - gate)))));
            x[k] = left * (1.f - weight) + x[k] * weight;
        }
        squares[j] = x[k] * x[k];
    }
    __syncthreads();
    if (!t) scale = rms_inverse_scale(squares, 512, epsilon);
    __syncthreads();
    const unsigned row = paired ? pos / 2 - start / 2 : i;
    for (unsigned k = 0; k < 2; ++k) {
        const unsigned j = t + k * 256;
        out[row * 512 + j] = x[k] * (norm[j] * scale);
    }
}

template<bool Chain>
__global__ void finish_window(float* values, float* keys, void* bank, bool half_keys,
                              const float* norm, float epsilon, ShortIndexPhases phases, PairTarget target = {}) {
#pragma clang fp contract(off)
    if constexpr (Chain) await_row(target, blockIdx.x);
    const unsigned i = blockIdx.x, t = threadIdx.x;
    __shared__ float tmp[128], squares[128], scale;
    const float key = keys[i * 128 + t];
    squares[t] = key * key;
    __syncthreads();
    if (!t) scale = rms_inverse_scale(squares, 128, epsilon);
    __syncthreads();
    tmp[t] = key * (norm[t] * scale);
    __syncthreads();
    if (t < 32) {
        const float s = phases[i].val[2*t], c = phases[i].val[2*t+1];
        for (unsigned k = 0; k < 2; ++k) {
            float* row = k ? tmp + 64 : values + i * 512 + 448;
            const float a = row[2*t], b = row[2*t+1];
            row[2*t] = a*c - b*s;
            row[2*t+1] = a*s + b*c;
        }
    }
    __syncthreads();
    if (half_keys) static_cast<__half*>(bank)[i*128+t] = __float2half(tmp[t]);
    else static_cast<float*>(bank)[i*128+t] = tmp[t];
}

extern "C" int ds_gpu_compress_window(float* out, float* journal, const float* v, const float* g,
    unsigned start, unsigned n, const float* norm, float epsilon) {
    if (!n || n > 6) return hipErrorInvalidValue;
    compress_window<<<n,256>>>(out,journal,v,g,start,norm,epsilon);
    return hipGetLastError();
}
extern "C" int ds_gpu_finish_window(float* values, float* keys, void* bank, bool half_keys,
    const float* norm, float epsilon, const float* host, unsigned n, AqlPair pair, const uint8_t* weights) {
    if (!n || n > 6) return hipErrorInvalidValue;
    ShortIndexPhases phases{};
    std::memcpy(phases.data, host, n * sizeof(RotaryPairs));
    if (weights) {
        if (!pair.device || n > 4) return hipErrorInvalidValue;
        publish_bf16<<<dim3(128, n), Threads>>>(weights, values, keys, 512, pair.device);
        return launch_consumer(pair, n, 128, nullptr, finish_window<true>, dim3(n), 128,
            values, keys, bank, half_keys, norm, epsilon, phases);
    }
    finish_window<false><<<n,128>>>(values,keys,bank,half_keys,norm,epsilon,phases);
    return hipGetLastError();
}
