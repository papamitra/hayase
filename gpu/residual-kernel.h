#pragma once

namespace {
constexpr unsigned ResidualThreads = 256;
constexpr unsigned ResidualStreams = 4;
constexpr unsigned ResidualCoefficients = 24;

__global__ void residual_stream_mean(const float* streams, float* output, unsigned width) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        streams += size_t(blockIdx.y) * width * ResidualStreams;
        output += size_t(blockIdx.y) * width;
        output[i] = 0.25f * (streams[i] + streams[width + i] + streams[2 * width + i] + streams[3 * width + i]);
    }
}

// Keep each direction's accumulation order the same as the CPU's.
template <bool StageProducts>
__global__ void remove_projection_directions(float* values, const float* basis,
    unsigned width, unsigned row_stride, unsigned rank, float strength) {
#if defined(__HIP__)
#pragma clang fp contract(off)
#endif
    __shared__ float coefficients[4];
    float* row = values + blockIdx.x * row_stride;
    const unsigned lane = threadIdx.x;
    if constexpr (!StageProducts) {
        if (lane < rank) {
            // Load independent products before the ordered adds, keeping this
            // small group in registers rather than synchronizing through LDS.
            constexpr unsigned Group = 8;
            float dot = 0.0f;
            unsigned i = 0;
            for (; i + Group <= width; i += Group) {
                float products[Group];
#pragma unroll
                for (unsigned j = 0; j < Group; ++j) {
                    products[j] = basis[(i + j) * rank + lane] * row[i + j];
                }
#pragma unroll
                for (unsigned j = 0; j < Group; ++j) dot += products[j];
            }
            for (; i < width; ++i) dot += basis[i * rank + lane] * row[i];
            coefficients[lane] = dot;
        }
    } else {
        constexpr unsigned Tile = 1024;
        __shared__ float products[4 * Tile];
        float dot = 0.0f;
        for (unsigned base = 0; base < width; base += Tile) {
            const unsigned length = min(Tile, width - base);
            for (unsigned i = lane; i < length; i += blockDim.x) {
                const float value = row[base + i];
                for (unsigned j = 0; j < rank; ++j) {
                    products[j * Tile + i] = __fmul_rn(basis[(base + i) * rank + j], value);
                }
            }
            __syncthreads();
            if (lane < rank) {
                unsigned i = 0;
                // Load ahead from shared memory, keeping the sequence
                // of FP32 additions identical to the CPU on both backends.
                for (; i + 64 <= length; i += 64) {
                    float p[64];
#pragma unroll
                    for (unsigned j = 0; j < 64; ++j) p[j] = products[lane * Tile + i + j];
#pragma unroll
                    for (unsigned j = 0; j < 64; ++j) dot += p[j];
                }
                for (; i < length; ++i) {
                    dot = __fadd_rn(dot, products[lane * Tile + i]);
                }
            }
            __syncthreads();
        }
        if (lane < rank) coefficients[lane] = dot;
    }
    __syncthreads();
    for (unsigned i = lane; i < width; i += blockDim.x) {
        float component = -0.0f;
        for (unsigned j = 0; j < rank; ++j) {
#if defined(__HIP__)
            component += basis[i * rank + j] * coefficients[j];
#else
            component = __fadd_rn(component, __fmul_rn(basis[i * rank + j], coefficients[j]));
#endif
        }
#if defined(__HIP__)
        row[i] -= strength * component;
#else
        row[i] = __fsub_rn(row[i], __fmul_rn(strength, component));
#endif
    }
}

__global__ void collapse_residual(const float* streams, const float* weights, float* output,
                                  unsigned width) {
#if defined(__HIP__)
    // Keep the separately rounded multiplies and adds used by the CPU.
#pragma clang fp contract(off)
#endif
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    streams += size_t(blockIdx.y) * width * ResidualStreams;
    weights += blockIdx.y * 2 * ResidualCoefficients;
    output += size_t(blockIdx.y) * width;
    float value = 0.0f;
    for (unsigned stream = 0; stream < ResidualStreams; ++stream) {
        const float source = streams[stream * width + i];
        const float weight = weights[stream];
#if defined(__HIP__)
        value += source * weight;
#else
        value = __fadd_rn(value, __fmul_rn(source, weight));
#endif
    }
    output[i] = value;
}

__device__ __forceinline__ float normalize_residual(const float* streams, const float* previous,
    const float* parameters, float* hidden, unsigned width, float norm_epsilon) {
    __shared__ float stream_squares[ResidualThreads], hidden_squares[ResidualThreads];
    const unsigned lane = threadIdx.x;
    float stream_sum = 0.0f, hidden_sum = 0.0f;
    for (unsigned i = lane; i < width; i += ResidualThreads) {
        float value = 0.0f;
        for (unsigned row = 0; row < ResidualStreams; ++row) {
            const float source = streams[row * width + i];
            stream_sum = fmaf(source, source, stream_sum);
            value = __fadd_rn(value, __fmul_rn(source, previous[row]));
        }
        hidden[i] = value;
        hidden_sum = fmaf(value, value, hidden_sum);
    }
    stream_squares[lane] = stream_sum;
    hidden_squares[lane] = hidden_sum;
    __syncthreads();
#if defined(__HIP__) && defined(__gfx1201__)
    // Finish the same 256-way tree inside the first wave (Plasm
    // k_hc_comb_norm.asm). The other waves only need the final sums.
    if (lane < 32) {
        static_assert(ResidualThreads == 256);
        auto reduce = [lane](const float* v) {
            float a = (v[lane] + v[lane + 128]) + (v[lane + 64] + v[lane + 192]);
            float b = (v[lane + 32] + v[lane + 160]) + (v[lane + 96] + v[lane + 224]);
            return reduce_wave32(a + b, lane);
        };
        float a = reduce(stream_squares);
        float b = reduce(hidden_squares);
        if (!lane) {
            stream_squares[0] = a;
            hidden_squares[0] = b;
        }
    }
    __syncthreads();
#else
    for (unsigned stride = ResidualThreads / 2; stride; stride /= 2) {
        if (lane < stride) {
            stream_squares[lane] += stream_squares[lane + stride];
            hidden_squares[lane] += hidden_squares[lane + stride];
        }
        __syncthreads();
    }
#endif

    const float hidden_inv = 1.0f / sqrtf(hidden_squares[0] / width + norm_epsilon);
    for (unsigned i = lane; i < width; i += ResidualThreads) {
        hidden[i] *= parameters[i] * hidden_inv;
    }
    return stream_squares[0];
}

__device__ __forceinline__ void finish_residual_mix(const float* parameters, const float* scores,
    float* coefficients, unsigned width, float stream_sum, float norm_epsilon, float mix_epsilon) {
    const unsigned lane = threadIdx.x;
    if (lane >= ResidualStreams * ResidualStreams) return;
    const auto* base = parameters + width;
    const auto* scale = base + ResidualCoefficients;
    const float stream_inv =
        1.0f / sqrtf(stream_sum / (ResidualStreams * width) + norm_epsilon);
    const auto adjusted = [&](unsigned i, unsigned group) {
        return __fadd_rn(__fmul_rn(scores[i] * stream_inv, scale[group]), base[i]);
    };
    if (lane < ResidualStreams) {
        coefficients[lane] = 1.0f / (1.0f + expf(-adjusted(lane, 0))) + mix_epsilon;
        coefficients[lane + ResidualStreams] =
            2.0f / (1.0f + expf(-adjusted(lane + ResidualStreams, 1)));
    }

    // Each lane owns one coefficient. Gather the four terms of a row or column
    // in the same order as the scalar calculation.
    const unsigned row = lane / ResidualStreams;
    const unsigned col = lane % ResidualStreams;
    const auto gather = [](float value, unsigned source) {
#if defined(__HIP__)
        return __shfl(value, source, 32);
#else
        return __shfl_sync(0xffffu, value, source, 32);
#endif
    };
    const auto ordered_sum = [&](float value, unsigned first, unsigned stride) {
        float sum = 0.0f;
        for (unsigned k = 0; k < ResidualStreams; ++k) {
            sum += gather(value, first + k * stride);
        }
        return sum;
    };
    float residual = adjusted(2 * ResidualStreams + lane, 2);
    float maximum = -INFINITY;
    for (unsigned k = 0; k < ResidualStreams; ++k) {
        maximum = fmaxf(maximum, gather(residual, row * ResidualStreams + k));
    }
    residual = expf(residual - maximum);
    residual = residual / ordered_sum(residual, row * ResidualStreams, 1) + mix_epsilon;
    for (unsigned round = 0; round < 20; ++round) {
        if (round > 0) {
            residual /= ordered_sum(residual, row * ResidualStreams, 1) + mix_epsilon;
        }
        residual /= ordered_sum(residual, col, ResidualStreams) + mix_epsilon;
    }
    coefficients[2 * ResidualStreams + lane] = residual;
}

// Produce the sublayer input from the previous mix, and prepare the current mix
// for the update that will arrive after the sublayer.
__global__ void prepare_residual(const float* streams, const float* previous,
    const float* parameters, const float* scores, float* hidden, float* coefficients,
    unsigned width, float norm_epsilon, float mix_epsilon) {
    const unsigned row_index = blockIdx.x;
    streams += row_index * ResidualStreams * width;
    previous += 2 * row_index * ResidualCoefficients;
    scores += row_index * ResidualCoefficients;
    hidden += row_index * width;
    coefficients += 2 * row_index * ResidualCoefficients;
    float sum = normalize_residual(streams, previous, parameters, hidden, width, norm_epsilon);
    finish_residual_mix(parameters, scores, coefficients, width, sum, norm_epsilon, mix_epsilon);
}

#if defined(__HIP__)
// One block normalizes the input while the other 24 compute independent scores.
// Only lane zero of each block publishes a result. The last publisher acquires
// all 25 results before handing them to its block. No block waits for another
// block to be scheduled, even if the grid exceeds the resident block count.
__global__ void project_and_prepare_residual(const uint16_t* weights, const float* streams,
    const float* previous, const float* parameters, float* scratch, unsigned* arrivals,
    float* hidden, float* coefficients, float norm_epsilon, float mix_epsilon) {
    constexpr unsigned width = 5120, columns = ResidualStreams * width;
    const unsigned row = blockIdx.y, score = blockIdx.x, lane = threadIdx.x;
    streams += row * columns;
    scratch += row * (ResidualCoefficients + 1);
    if (score == ResidualCoefficients) {
        float sum = normalize_residual(streams, previous + 2 * row * ResidualCoefficients,
            parameters, hidden + row * width, width, norm_epsilon);
        if (!lane) scratch[score] = sum;
    } else {
        // Match the 128 FMA chains and reduction tree of residual_scores<20>.
        __shared__ float partial[Threads];
        if (lane < Threads) {
            float sum = 0;
            const auto* w = weights + score * columns;
#pragma unroll 20
            for (unsigned i = lane; i < columns; i += Threads) {
                float value = __uint_as_float(uint32_t(w[i]) << 16);
                sum = fmaf(value, streams[i], sum);
            }
            partial[lane] = sum;
        }
        __syncthreads();
        if (lane < WaveLanes) {
            float sum = (partial[lane] + partial[lane + 64])
                      + (partial[lane + 32] + partial[lane + 96]);
            sum = reduce_wave32(sum, lane);
            if (!lane) scratch[score] = sum;
        }
    }

    __shared__ unsigned ticket;
    if (!lane) {
        ticket = __hip_atomic_fetch_add(arrivals + row, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (ticket != ResidualCoefficients) return;
    // The next launch reuses this workspace on the same stream.
    if (!lane) __hip_atomic_store(arrivals + row, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    finish_residual_mix(parameters, scratch, coefficients + 2 * row * ResidualCoefficients,
        width, scratch[ResidualCoefficients], norm_epsilon, mix_epsilon);
}
#endif

// A thread reads and updates the same feature in every stream.
// https://arxiv.org/abs/2505.22758 (FlashFormer). Fuse just the
// short expert reduction and residual update, preserving router order.
template <bool Ordered, bool Reduce = false>
__global__ void expand_residual(float* streams, const float* update,
    const float* coefficients, unsigned width, unsigned routes, uint64_t active) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const unsigned token = blockIdx.y;
    streams += token * ResidualStreams * width;
    update += token * (Reduce ? routes : 1) * width;
    coefficients += token * 2 * ResidualStreams * (ResidualStreams + 2);
    float original[ResidualStreams];
    for (unsigned src = 0; src < ResidualStreams; ++src) original[src] = streams[src * width + i];
    float delta;
    if constexpr (Reduce) {
        active >>= token * routes;
        delta = (active & 1) ? update[i] : 0.f;
        for (unsigned r = 1; r < routes; ++r)
            delta += (active & (1ull << r)) ? update[r * width + i] : 0.f;
    } else {
        delta = update[i];
    }
    for (unsigned dst = 0; dst < ResidualStreams; ++dst) {
        float value = __fmul_rn(delta, coefficients[ResidualStreams + dst]);
        for (unsigned src = 0; src < ResidualStreams; ++src) {
            const unsigned index = 2 * ResidualStreams + src * ResidualStreams + dst;
#if defined(__HIP__)
            if constexpr (Ordered) {
#pragma clang fp contract(off)
                value += coefficients[index] * original[src];
            } else
#endif
            {
                value = __fadd_rn(value, __fmul_rn(coefficients[index], original[src]));
            }
        }
        streams[dst * width + i] = value;
    }
}
} // namespace

// Expand token embeddings directly in device memory. The first residual
// mix reads only the four coefficients in the second slot of each row.
__global__ void start_embedding_streams(const float* hidden, float* streams,
                                        float* coefficients, unsigned width) {
    const unsigned row = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const float x = hidden[row * width + i];
#pragma unroll
    for (unsigned s = 0; s < ResidualStreams; ++s)
        streams[(row * ResidualStreams + s) * width + i] = x;
    if (i < ResidualStreams)
        coefficients[2 * row * ResidualCoefficients + i] = (i == 0) ? 1.f : 0.f;
}
#if defined(__HIP__)

// A lane owns one position and keeps both RMS sums in host order.
// Read consecutive features in groups so independent loads can overlap.
__global__ void ordered_mix_input(const float* streams, const float* previous,
                                 const float* scores, float* hidden, float* stats,
                                 unsigned width, unsigned rows) {
#pragma clang fp contract(off)
    const unsigned row = blockIdx.x * 32 + threadIdx.x;
    if (row >= rows) return;
    streams += row * 4 * width;
    previous += row * 48;
    hidden += row * width;
    stats += row * 26;
    float sum = -0.0f, collapsed = -0.0f;
    // Apply Plasm's B128 GEMV loads to all four residual streams. Keep the
    // original sequential FP32 additions for the two RMS statistics.
    using Four = float __attribute__((ext_vector_type(4)));
    const auto load = [](const float* p) {
        Four x;
        __builtin_memcpy(&x, p, sizeof(x));
        return x;
    };
    const Four coeff = load(previous);
    constexpr unsigned Group = 16;
    for (unsigned i = 0; i < width; i += Group) {
        Four x[Group / 4]{};
#pragma unroll
        for (unsigned s = 0; s < 4; ++s) {
#pragma unroll
            for (unsigned j = 0; j < Group / 4; ++j) {
                Four v = load(streams + s * width + i + j * 4);
                x[j] += v * coeff[s];
                if (!s) {
#pragma unroll
                    for (unsigned k = 0; k < 4; ++k) sum += v[k] * v[k];
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < Group / 4; ++j) {
            __builtin_memcpy(hidden + i + j * 4, &x[j], sizeof(Four));
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) collapsed += x[j][k] * x[j][k];
        }
    }
    for (unsigned i = width; i < 4 * width; i += 64) {
#pragma unroll
        for (unsigned j = 0; j < 64; j += 4) {
            Four v = load(streams + i + j);
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) sum += v[k] * v[k];
        }
    }
    for (unsigned j = 0; j < 24; ++j) stats[j] = scores[row * 24 + j];
    stats[24] = sum;
    stats[25] = collapsed;
}

#else
// Load each position cooperatively, but sum its squares in host order.
__global__ void ordered_mix_input(const float* streams, const float* previous,
                                 const float* scores, float* hidden, float* stats,
                                 unsigned width, unsigned rows) {
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    streams += row * 4 * width;
    previous += row * 48;
    hidden += row * width;
    stats += row * 26;
    constexpr unsigned Tile = 1024;
    __shared__ float squares[4 * Tile];
    float sum = -0.f, collapsed = -0.f;
    for (unsigned base = 0; base < width; base += Tile) {
        for (unsigned j = lane; j < Tile; j += blockDim.x) {
            float x = 0.f;
#pragma unroll
            for (unsigned s = 0; s < 4; ++s) {
                const float v = streams[s * width + base + j];
                x = __fadd_rn(x, __fmul_rn(v, previous[s]));
            }
            hidden[base + j] = x;
            squares[j] = __fmul_rn(x, x);
        }
        __syncthreads();
        if (lane == 0) {
#pragma unroll 32
            for (unsigned j = 0; j < Tile; ++j)
                collapsed = __fadd_rn(collapsed, squares[j]);
        }
        __syncthreads();
    }
    for (unsigned base = 0; base < 4 * width; base += 4 * Tile) {
        for (unsigned j = lane; j < 4 * Tile; j += blockDim.x) {
            const float v = streams[base + j];
            squares[j] = __fmul_rn(v, v);
        }
        __syncthreads();
        if (lane == 0) {
#pragma unroll 32
            for (unsigned j = 0; j < 4 * Tile; ++j)
                sum = __fadd_rn(sum, squares[j]);
        }
        __syncthreads();
    }
    if (lane < 24) stats[lane] = scores[row * 24 + lane];
    if (lane == 0) { stats[24] = sum; stats[25] = collapsed; }
}
#endif

__global__ void apply_ordered_mix(float* hidden, const float* norm, const float* mix,
                                  float* coefficients, unsigned width) {
    const unsigned row = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    mix += 26 * row;
    if (i < 24) coefficients[48 * row + i] = mix[i];
    if (i < width) hidden[row * width + i] *= norm[i] * mix[25];
}
