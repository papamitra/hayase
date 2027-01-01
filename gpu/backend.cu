// The shared kernel only depends on GPU language primitives; this file selects the runtime.
#include <cstring>
#include <cstdlib>
#include <type_traits>
#if defined(__HIP__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "aql-pair.h"
#define RUNTIME(name) hip##name
#define GPU_OUT_OF_MEMORY hipErrorOutOfMemory
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define RUNTIME(name) cuda##name
#define GPU_OUT_OF_MEMORY cudaErrorMemoryAllocation
#endif

#include "sampling.h"
#include "quant-kernel.h"
#include "attention-kernel.h"
#include "expert-q8-kernel.h"
#include "dense-q8-kernel.h"
#if !defined(__HIP__)
#include "../cuda/q8-tensor.cuh"
#include "../cuda/q8-window.cuh"
#include "../cuda/q6-prefill.cuh"
#include "../cuda/compact-q4.cuh"
#include "../cuda/output-q6.cuh"
#include "../cuda/iq1-short.cuh"
#include "../cuda/iq-prefill.cuh"
#include "../cuda/iq-cold.cuh"
#endif
#include "tiled-attention-kernel.h"
#if !defined(__HIP__)
#include "../cuda/attention-prefill.cuh"
#endif
// The compact grid contains sorted eight-key blocks for each query.
// Clamp padding in a partial block to that query's last committed key.
__device__ inline unsigned index_key(unsigned row, unsigned rows,
                                     const unsigned* blocks, unsigned visible) {
    if (!blocks) return row;
    unsigned block = blocks[blockIdx.y * (rows / 8) + row / 8];
    return min(block * 8 + row % 8, visible - gridDim.y + blockIdx.y);
}
#if !defined(__HIP__)
#include "../cuda/index-prefill.cuh"
#endif
#include "wmma.h"
#include "score.h"
#include "residual-kernel.h"

extern "C" int ds_gpu_remove_projection_directions(float* values, const float* basis,
                                                   unsigned width, unsigned row_stride,
                                                   unsigned rows, unsigned rank, float strength) {
    if (width == 0 || row_stride < width || rows == 0 || rank == 0 || rank > 4)
        return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    // Wide prefill has enough rows to hide the latency of the scalar loads.
    if (rows > 8) {
        remove_projection_directions<false><<<rows, ResidualThreads>>>(
            values, basis, width, row_stride, rank, strength);
        return hipGetLastError();
    }
#endif
    remove_projection_directions<true><<<rows, ResidualThreads>>>(
        values, basis, width, row_stride, rank, strength);
    return RUNTIME(GetLastError)();
}

#if defined(__HIP__)
extern "C" int ds_gpu_project_and_prepare_residual(const uint16_t* weights, const float* streams,
    const float* previous, const float* parameters, float* scratch, unsigned* arrivals,
    float* hidden, float* coefficients, unsigned rows, float norm_epsilon, float mix_epsilon) {
    project_and_prepare_residual<<<dim3(ResidualCoefficients + 1, rows), ResidualThreads>>>(
        weights, streams, previous, parameters, scratch, arrivals, hidden, coefficients,
        norm_epsilon, mix_epsilon);
    return hipGetLastError();
}
#endif

extern "C" int ds_gpu_prepare_residual(const float* streams, const float* previous,
                                      const float* parameters, const float* scores,
                                      float* hidden, float* coefficients, unsigned width, unsigned rows,
                                      float norm_epsilon, float mix_epsilon) {
    if (width == 0 || rows == 0) return RUNTIME(ErrorInvalidValue);
    prepare_residual<<<rows, ResidualThreads>>>(streams, previous, parameters, scores, hidden,
                                                coefficients, width, norm_epsilon, mix_epsilon);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_expand_residual(float* streams, const float* update,
                                     const float* coefficients, unsigned width, unsigned rows, bool ordered) {
    const dim3 blocks((width + ResidualThreads - 1) / ResidualThreads, rows);
#if defined(__HIP__)
    // Wide prompt batches must match the host expansion. Keep the decode
    // and draft verification arithmetic unchanged.
    if (ordered)
        expand_residual<true><<<blocks, ResidualThreads>>>(streams, update, coefficients, width, 0, 0);
    else
#endif
        expand_residual<false><<<blocks, ResidualThreads>>>(streams, update, coefficients, width, 0, 0);
    return RUNTIME(GetLastError)();
}

#if defined(__HIP__)
extern "C" int ds_gpu_expand_routes(float* streams, const float* parts, const float* coefficients,
                                   unsigned width, unsigned rows, unsigned routes, uint64_t active) {
    if (!width || !rows || !routes || uint64_t(rows) * routes > 64) return RUNTIME(ErrorInvalidValue);
    const dim3 blocks((width - 1) / ResidualThreads + 1, rows);
    expand_residual<false, true><<<blocks, ResidualThreads>>>(
        streams, parts, coefficients, width, routes, active);
    return RUNTIME(GetLastError)();
}
#endif

extern "C" int ds_gpu_residual_stream_mean(const float* streams, float* output, unsigned width, unsigned rows) {
    if (!width || !rows || rows > 65535) return RUNTIME(ErrorInvalidValue);
    const dim3 blocks((width - 1) / ResidualThreads + 1, rows);
    residual_stream_mean<<<blocks, ResidualThreads>>>(streams, output, width);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_collapse_residual(const float* streams, const float* weights,
                                        float* output, unsigned width, unsigned rows) {
    if (!width || !rows || rows > 65535) return RUNTIME(ErrorInvalidValue);
    const dim3 blocks((width - 1) / ResidualThreads + 1, rows);
    collapse_residual<<<blocks, ResidualThreads>>>(streams, weights, output, width);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_alloc(void** ptr, size_t bytes) {
    const auto status = RUNTIME(Malloc)(ptr, bytes);
    return status == GPU_OUT_OF_MEMORY ? -1 : static_cast<int>(status);
}

extern "C" int ds_gpu_memory_info(size_t* free_bytes, size_t* total_bytes) {
    return RUNTIME(MemGetInfo)(free_bytes, total_bytes);
}

extern "C" int ds_gpu_host_alloc(void** ptr, size_t bytes) {
#if defined(__HIP__)
    const auto status = hipHostMalloc(ptr, bytes);
#else
    const auto status = cudaMallocHost(ptr, bytes);
#endif
    return status == GPU_OUT_OF_MEMORY ? -1 : static_cast<int>(status);
}

extern "C" void ds_gpu_host_free(void* ptr) {
#if defined(__HIP__)
    (void)hipHostFree(ptr);
#else
    (void)cudaFreeHost(ptr);
#endif
}

#if defined(__HIP__)
extern "C" int ds_gpu_host_register_file(void* pages, size_t bytes) {
    const auto status = hipHostRegister(pages, bytes, hipHostRegisterDefault);
    return status == GPU_OUT_OF_MEMORY ? -1 : static_cast<int>(status);
}

extern "C" void ds_gpu_host_unregister_file(void* pages) {
    (void)hipHostUnregister(pages);
}
#endif

extern "C" int ds_gpu_upload_async(void* dst, const void* src, size_t bytes) {
    return RUNTIME(MemcpyAsync)(dst, src, bytes, RUNTIME(MemcpyHostToDevice), 0);
}

extern "C" int ds_gpu_stream_create(void** ptr) {
    RUNTIME(Stream_t) stream{};
    int status = RUNTIME(StreamCreateWithFlags)(&stream, RUNTIME(StreamNonBlocking));
    if (status == RUNTIME(Success)) *ptr = stream;
    return status;
}

extern "C" int ds_gpu_stream_sync(void* stream) {
    return RUNTIME(StreamSynchronize)(static_cast<RUNTIME(Stream_t)>(stream));
}

extern "C" void ds_gpu_stream_destroy(void* stream) {
    (void)RUNTIME(StreamDestroy)(static_cast<RUNTIME(Stream_t)>(stream));
}

extern "C" int ds_gpu_copy_to_cache(void* dst, const void* src, size_t bytes,
                                    void* stream_ptr, void* ready_ptr) {
    auto stream = static_cast<RUNTIME(Stream_t)>(stream_ptr);
    auto ready = static_cast<RUNTIME(Event_t)>(ready_ptr);
    auto status = RUNTIME(MemcpyAsync)(dst, src, bytes, RUNTIME(MemcpyHostToDevice), stream);
    if (status == RUNTIME(Success)) status = RUNTIME(EventRecord)(ready, stream);
    if (status == RUNTIME(Success) && stream) status = RUNTIME(StreamWaitEvent)(0, ready, 0);
    if (status != RUNTIME(Success)) (void)RUNTIME(StreamSynchronize)(stream);
    return status;
}

static int upload_expert_parts(const uint8_t* const* sources, void* const* destinations,
                               const size_t* sizes, void* stream_ptr, void* const* events) {
    auto stream = static_cast<RUNTIME(Stream_t)>(stream_ptr);
    auto status = RUNTIME(Success);
    for (unsigned i = 0; i < 3 && status == RUNTIME(Success); ++i) {
        status = RUNTIME(MemcpyAsync)(destinations[i], sources[i], sizes[i], RUNTIME(MemcpyHostToDevice), stream);
        // When consecutive parts share an event, signal it after the last part.
        if (status == RUNTIME(Success) && (i == 2 || (stream && events[i] != events[i + 1]))) {
            status = RUNTIME(EventRecord)(static_cast<RUNTIME(Event_t)>(events[i]), stream);
        }
    }
    if (status != RUNTIME(Success)) (void)RUNTIME(StreamSynchronize)(stream);
    return status;
}

extern "C" int ds_gpu_upload_expert(const uint8_t* src, void* const* destinations,
                                    const size_t* sizes, void* stream_ptr, void* const* events) {
    const uint8_t* sources[] = {src, src + sizes[0], src + sizes[0] + sizes[1]};
    return upload_expert_parts(sources, destinations, sizes, stream_ptr, events);
}

#if defined(__HIP__)
extern "C" int ds_gpu_upload_file_expert(const uint8_t* const* sources, void* const* destinations,
                                         const size_t* sizes, void* stream_ptr, void* const* events) {
    return upload_expert_parts(sources, destinations, sizes, stream_ptr, events);
}

struct FileExpertTransfer {
    const uint8_t* sources[3];
    void* destinations[3];
    size_t sizes[3];
    uint8_t copy_safe;
};
static_assert(sizeof(FileExpertTransfer) == 80);

extern "C" int ds_gpu_upload_file_experts(const FileExpertTransfer* transfers, unsigned count,
                                         void* copy, void* ready_ptr, void* gate_ready_ptr) {
    const auto copy_stream = static_cast<RUNTIME(Stream_t)>(copy);
    const auto ready = static_cast<RUNTIME(Event_t)>(ready_ptr);
    auto status = RUNTIME(Success);
    // Only split mixed decode batches. All gate/up copies precede the first
    // event. Slots still in use always stay on the compute stream.
    const bool split = gate_ready_ptr && copy_stream;
    bool used_copy_stream = false;
    for (unsigned pass = 0; pass < (split ? 2u : 1u) && status == RUNTIME(Success); ++pass) {
        for (unsigned expert = 0; expert < count && status == RUNTIME(Success); ++expert) {
            const auto& transfer = transfers[expert];
            const auto stream = transfer.copy_safe ? copy_stream : nullptr;
            used_copy_stream |= stream != nullptr;
            const unsigned end = split && pass == 0 ? 2 : 3;
            for (unsigned part = pass * 2; part < end && status == RUNTIME(Success); ++part) {
                if (!transfer.sizes[part]) continue;
                status = RUNTIME(MemcpyAsync)(transfer.destinations[part], transfer.sources[part],
                                             transfer.sizes[part], RUNTIME(MemcpyHostToDevice), stream);
            }
        }
        if (split && pass == 0 && status == RUNTIME(Success)) {
            status = RUNTIME(EventRecord)(static_cast<RUNTIME(Event_t)>(gate_ready_ptr), copy_stream);
        }
    }
    if (status == RUNTIME(Success) && used_copy_stream) {
        status = RUNTIME(EventRecord)(ready, copy_stream);
        if (!split && status == RUNTIME(Success)) status = RUNTIME(StreamWaitEvent)(0, ready, 0);
    }
    if (status != RUNTIME(Success)) {
        if (used_copy_stream) (void)RUNTIME(StreamSynchronize)(copy_stream);
        (void)RUNTIME(StreamSynchronize)(0);
    }
    return status;
}
#endif

extern "C" int ds_gpu_wait_for_weight_copy(void* ready) {
    return RUNTIME(StreamWaitEvent)(0, static_cast<RUNTIME(Event_t)>(ready), 0);
}

extern "C" int ds_gpu_event_wait(void* event) {
    return RUNTIME(EventSynchronize)(static_cast<RUNTIME(Event_t)>(event));
}

extern "C" int ds_gpu_event_query(void* event, bool* ready) {
    const auto status = RUNTIME(EventQuery)(static_cast<RUNTIME(Event_t)>(event));
    *ready = status == RUNTIME(Success);
    return status == RUNTIME(ErrorNotReady) ? RUNTIME(Success) : status;
}

#if defined(__HIP__)
extern "C" int ds_gpu_loan_fence() {
    return hipDeviceSynchronize();
}
#endif

extern "C" int ds_gpu_default_stream_wait() {
    return RUNTIME(StreamSynchronize)(0);
}

extern "C" void ds_gpu_free(void* ptr) {
    (void)RUNTIME(Free)(ptr);
}

extern "C" int ds_gpu_move_left(void* dst, size_t skip, size_t remaining) {
    if (!skip) return RUNTIME(ErrorInvalidValue);
    auto* p = static_cast<uint8_t*>(dst);
    while (remaining) {
        const size_t n = remaining < skip ? remaining : skip;
        const int error = RUNTIME(MemcpyAsync)(p, p + skip, n, RUNTIME(MemcpyDeviceToDevice), 0);
        if (error) return error;
        remaining -= n;
        p += n;
    }
    return 0;
}

extern "C" int ds_gpu_zero(void* dst, size_t bytes) {
    return RUNTIME(MemsetAsync)(dst, 0, bytes, 0);
}

extern "C" int ds_gpu_upload(void* dst, const void* src, size_t bytes) {
    return RUNTIME(Memcpy)(dst, src, bytes, RUNTIME(MemcpyHostToDevice));
}

extern "C" int ds_gpu_download(void* dst, const void* src, size_t bytes) {
    return RUNTIME(Memcpy)(dst, src, bytes, RUNTIME(MemcpyDeviceToHost));
}

extern "C" int ds_gpu_event_create(void** ptr) {
    RUNTIME(Event_t) event{};
    int status = RUNTIME(EventCreate)(&event);
    if (status == RUNTIME(Success)) *ptr = event;
    return status;
}

extern "C" void ds_gpu_event_destroy(void* event) {
    (void)RUNTIME(EventDestroy)(static_cast<RUNTIME(Event_t)>(event));
}

extern "C" int ds_gpu_event_record(void* event) {
    return RUNTIME(EventRecord)(static_cast<RUNTIME(Event_t)>(event), 0);
}

extern "C" int ds_gpu_event_elapsed(float* ms, void* start, void* stop) {
    return RUNTIME(EventElapsedTime)(ms, static_cast<RUNTIME(Event_t)>(start),
                                    static_cast<RUNTIME(Event_t)>(stop));
}

#define QUANT_TYPES(M) \
    M(0, 1, 4); M(1, 1, 2); M(8, 32, 34); M(10, 256, 84); M(12, 256, 144); M(13, 256, 176); M(14, 256, 210); \
    M(16, 256, 66); M(17, 256, 74); M(18, 256, 98); M(19, 256, 50); M(22, 256, 82); M(29, 256, 56); M(30, 1, 2); M(39, 32, 17)

#if defined(__HIP__)
// Plasm OPT-SPEC-04: keep draft projections queued behind the output head.
// HIP copies the short host activation into the launch arguments immediately.
extern "C" int ds_gpu_inline_f16_256(const uint16_t* weights, const float* input,
                                     float* output, unsigned rows) {
    if (!rows || rows % WavesPerBlock || uintptr_t(weights) % alignof(uint16_t))
        return hipErrorInvalidValue;
    InlineRow256 row;
    std::memcpy(row.values, input, sizeof(row.values));
    half_matvec_256<<<rows / WavesPerBlock, Threads>>>(weights, row, output);
    return hipGetLastError();
}
#endif

static int launch_matvec(unsigned kind, const uint8_t* weights, const float* input,
                         float* output, unsigned rows, unsigned columns, bool accumulate) {
#if defined(__HIP__)
    if (kind == 1 && columns == 256 && !accumulate && rows % WavesPerBlock == 0
        && reinterpret_cast<uintptr_t>(weights) % alignof(uint16_t) == 0) {
        half_matvec_256<<<rows / WavesPerBlock, Threads>>>(
            reinterpret_cast<const uint16_t*>(weights), input, output);
        return hipGetLastError();
    }
    if (columns != 0 && columns % (4 * Threads) == 0) {
        if (kind == 0 && reinterpret_cast<uintptr_t>(weights) % alignof(float) == 0) {
            packed_matvec<0, 1, 4, false, true><<<rows, Threads>>>(weights, input, output,
                columns, accumulate);
            return hipGetLastError();
        }
        if (kind == 30 && reinterpret_cast<uintptr_t>(weights) % alignof(uint16_t) == 0) {
            packed_matvec<30, 1, 2, false, true><<<rows, Threads>>>(weights, input, output,
                columns, accumulate);
            return hipGetLastError();
        }
    }
#endif
#define LAUNCH(id, elements, bytes) \
    case id: packed_matvec<id, elements, bytes><<<rows, Threads>>>(weights, input, output, columns, accumulate); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_matvec(unsigned kind, const uint8_t* weights, const float* input,
                             float* output, unsigned rows, unsigned columns) {
    return launch_matvec(kind, weights, input, output, rows, columns, false);
}

extern "C" int ds_gpu_batched_bf16_matvec(const uint8_t* weights, const float* input,
                                         float* output, unsigned rows, unsigned columns,
                                         unsigned batch) {
    if (rows == 0 || columns == 0 || batch == 0 || batch > 65535)
        return RUNTIME(ErrorInvalidValue);
    const dim3 grid(rows, batch);
#if defined(__HIP__)
    // Reuse weights across queries without changing the per-column
    // FMA chains. Small head projections need more queries to fill a tile.
    const bool aligned = reinterpret_cast<uintptr_t>(weights) % alignof(uint16_t) == 0;
    if (aligned && rows == 24 && columns == 20480 && batch <= 48) {
        if (batch <= 12)
            residual_scores<20><<<grid, Threads>>>(weights, input, output);
        else
            residual_scores<8><<<grid, Threads>>>(weights, input, output);
        return hipGetLastError();
    }
    const bool index_tile = (rows == 4096 && columns == 1280 && batch >= 4)
                         || (rows == 512 && columns == 5120 && batch >= 4)
                         || (rows == 32 && columns == 5120 && batch >= 16);
    if (aligned && rows == 512 && columns == 5120 && batch >= 32) {
        const dim3 tiles(rows / 4, (batch + 7) / 8);
        dense_projection_tile<8, 0, 4><<<tiles, Threads>>>(reinterpret_cast<const uint16_t*>(weights),
            input, output, columns, batch);
        return hipGetLastError();
    }
    const bool router_tile = rows == 384 && columns == 5120 && batch >= 128;
    if (aligned && (router_tile || index_tile || (rows == 24 && batch >= 32 && columns % (4 * Threads) == 0))) {
        const dim3 tiles(rows / 4, (batch + 3) / 4);
        dense_projection_tile<4><<<tiles, Threads>>>(reinterpret_cast<const uint16_t*>(weights),
            input, output, columns, batch);
        return hipGetLastError();
    }
    if (aligned && columns % (4 * Threads) == 0) {
        packed_matvec<30, 1, 2, false, true, true><<<grid, Threads>>>(weights, input, output, columns, false);
        return hipGetLastError();
    }
#else
    const bool index_tile = batch >= 8 && ((rows == 4096 && columns == 1280)
                                         || (rows == 512 && columns == 5120));
    if (((rows == 24 && batch >= 128) || index_tile) && columns % Threads == 0
        && uintptr_t(weights) % alignof(uint16_t) == 0) {
        const dim3 tiles(rows / 8, (batch - 1) / 8 + 1);
        dense_projection_tile<8><<<tiles, Threads>>>(reinterpret_cast<const uint16_t*>(weights),
            input, output, columns, batch);
        return cudaGetLastError();
    }
#endif
    packed_matvec<30, 1, 2, false, false, true><<<grid, Threads>>>(weights, input, output, columns, false);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_matvec_accumulate(unsigned kind, const uint8_t* weights, const float* input,
                                        float* output, unsigned rows, unsigned columns) {
    return launch_matvec(kind, weights, input, output, rows, columns, true);
}

extern "C" int ds_gpu_paired_matvec(unsigned kind, const uint8_t* first_weights,
                                    const uint8_t* second_weights, const float* input,
                                    float* first_output, float* second_output,
                                    unsigned first_rows, unsigned second_rows, unsigned columns) {
    if (first_rows == 0 || second_rows == 0 || columns == 0 || first_rows > ~0u - second_rows)
        return RUNTIME(ErrorInvalidValue);
    const unsigned blocks = first_rows + second_rows;
#define LAUNCH(id, elements, bytes) \
    case id: packed_paired_matvec<id, elements, bytes><<<blocks, Threads>>>(first_weights, second_weights, input, first_output, second_output, first_rows, columns); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_grouped_matvec(unsigned kind, const uint8_t* weights, const float* input,
                                     float* output, unsigned rows_per_group, unsigned columns,
                                     unsigned groups, bool wave32) {
    if (!rows_per_group || !columns || !groups) return RUNTIME(ErrorInvalidValue);
    if (wave32) {
#if defined(__HIP__)
        if (kind == 14 && columns % 256 == 0) {
            const dim3 blocks((rows_per_group - 1) / WavesPerBlock + 1, groups);
            packed_matvec_wave32<14, 256, 210, true><<<blocks, Threads>>>(
                weights, input, output, rows_per_group, columns, false);
            return hipGetLastError();
        }
#endif
        return RUNTIME(ErrorInvalidValue);
    }
    const dim3 blocks(rows_per_group, groups);
#define LAUNCH(id, elements, bytes) \
    case id: packed_matvec<id, elements, bytes, true><<<blocks, Threads>>>(weights, input, output, columns, false); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_projection_pair(unsigned kind, const uint8_t* weights,
    const float* left, const float* right, float* out_left, float* out_right,
    unsigned rows_per_group, unsigned columns, unsigned groups) {
    const dim3 blocks(rows_per_group, groups);
#define LAUNCH(id, elements, bytes) \
    case id: packed_projection_pair<id, elements, bytes><<<blocks, Threads>>>(weights, left, right, out_left, out_right, columns); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

constexpr unsigned RmsMaxWidth = 2048;

template <bool PackQ8, bool Batched = false>
__global__ void rms_norm(float* values, const float* weights, unsigned width, float epsilon,
                         DenseQ8Block* packed) {
    if constexpr (Batched) {
        values += uint64_t(blockIdx.x) * width;
        if constexpr (PackQ8) packed += uint64_t(blockIdx.x) * (width / Q8Width);
    }
    __shared__ float squares[RmsMaxWidth];
    __shared__ float scale;
    for (unsigned i = threadIdx.x; i < width; i += Threads) {
        squares[i] = __fmul_rn(values[i], values[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) scale = rms_inverse_scale(squares, width, epsilon);
    __syncthreads();
    for (unsigned i = threadIdx.x; i < width; i += Threads) {
        const float value = __fmul_rn(values[i], __fmul_rn(weights[i], scale));
        if constexpr (PackQ8) store_dense_q8(value, packed[i / Q8Width], i % Q8Width);
        else values[i] = value;
    }
}

extern "C" int ds_gpu_index_rms(float* values, const float* weights, unsigned width,
                                float epsilon, unsigned tokens) {
    if (!tokens || !width || width > RmsMaxWidth) return RUNTIME(ErrorInvalidValue);
    rms_norm<false, true><<<tokens, Threads>>>(values, weights, width, epsilon, nullptr);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_rms_norm(float* values, const float* weights, unsigned width, float epsilon) {
    if (width == 0 || width > RmsMaxWidth) return RUNTIME(ErrorInvalidValue);
    rms_norm<false><<<1, Threads>>>(values, weights, width, epsilon, nullptr);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_rms_pack_dense_q8(float* values, const float* weights, unsigned width, float epsilon,
    void* packed) {
    if (!width || width > RmsMaxWidth || width % Q8Width) return RUNTIME(ErrorInvalidValue);
    rms_norm<true><<<1, Threads>>>(values, weights, width, epsilon, static_cast<DenseQ8Block*>(packed));
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_rms_pack_batch(float* values, const float* weights, unsigned width,
    float epsilon, void* packed, unsigned tokens) {
    if (!tokens || !width || width > RmsMaxWidth || width % Q8Width) return RUNTIME(ErrorInvalidValue);
    rms_norm<true, true><<<tokens, Threads>>>(values, weights, width, epsilon,
                                             static_cast<DenseQ8Block*>(packed));
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_query_kv(const void* packed, unsigned query_kind, unsigned kv_kind,
    const uint8_t* query_weights, const uint8_t* kv_weights, float* query, float* kv,
    unsigned query_rows, unsigned kv_rows, unsigned columns, unsigned tokens) {
    if ((query_kind != 8 && query_kind != 14) || (kv_kind != 8 && kv_kind != 14) ||
        !query_rows || !kv_rows || !columns || columns % 256 ||
        query_rows % Q8Waves || kv_rows % Q8Waves) return RUNTIME(ErrorInvalidValue);
    const auto* input = static_cast<const DenseQ8Block*>(packed);
    const unsigned blocks = (query_rows + kv_rows) / Q8Waves;
#define QUERY_KV(n) query_kv_window<n><<<blocks, Threads>>>(input, query_kind, kv_kind, \
    query_weights, kv_weights, query, kv, query_rows, kv_rows, columns)
    switch (tokens) {
    case 2: QUERY_KV(2); break;
    case 3: QUERY_KV(3); break;
    case 4: QUERY_KV(4); break;
    case 5: QUERY_KV(5); break;
    case 6: QUERY_KV(6); break;
    default: return RUNTIME(ErrorInvalidValue);
    }
#undef QUERY_KV
    return RUNTIME(GetLastError)();
}

#if defined(__HIP__)
// Q_A and KV are independent after their shared projection. Interleave
// workgroups so the two ordered RMS reductions can proceed concurrently.
__global__ void normalize_query_kv(const float* query, const float* norm, unsigned width,
    DenseQ8Block* packed, __half* keys, __half* values, const float* kv, unsigned capacity,
    unsigned start, RotaryBatch phases, const float* weights, float epsilon) {
    const unsigned row = blockIdx.x / 2;
    if (blockIdx.x % 2) {
        store_attention_value<true>(keys, values, kv + row * AttentionWidth, capacity, start + row,
                                    phases.rows[row], true, weights, epsilon);
        return;
    }
    __shared__ float squares[RmsMaxWidth], scale;
    query += row * width;
    packed += row * (width / Q8Width);
    for (unsigned j = threadIdx.x; j < width; j += AttentionThreads)
        squares[j] = __fmul_rn(query[j], query[j]);
    __syncthreads();
    if (!threadIdx.x) scale = rms_inverse_scale(squares, width, epsilon);
    __syncthreads();
    for (unsigned j = threadIdx.x; j < width; j += AttentionThreads) {
        const float v = __fmul_rn(query[j], __fmul_rn(norm[j], scale));
        store_dense_q8(v, packed[j / Q8Width], j % Q8Width);
    }
}

extern "C" int ds_gpu_hip_normalize_query_kv(const float* query, const float* norm, unsigned width,
    DenseQ8Block* packed, __half* keys, __half* values, const float* kv, unsigned capacity,
    unsigned start, unsigned n, const float* rotary, const float* weights, float epsilon) {
    if (!width || width > RmsMaxWidth || width % Q8Width || !n || n > AttentionStoreRows ||
        start > capacity || n > capacity - start || !rotary || !weights) return hipErrorInvalidValue;
    RotaryBatch phases{};
    std::memcpy(phases.rows, rotary, n * AttentionRotaryWidth * sizeof(float));
    normalize_query_kv<<<2 * n, AttentionThreads>>>(query, norm, width, packed, keys, values,
        kv, capacity, start, phases, weights, epsilon);
    return hipGetLastError();
}

// Match short verification windows exactly. Large projections have enough
// rows to keep the GPU occupied while sharing input loads across four rows.
template <unsigned Kind, unsigned Outputs, bool Pack = false>
static void short_projection(const uint8_t* weights, const DenseQ8Block* input, float* output,
                             unsigned rows, unsigned columns, unsigned groups, unsigned tokens) {
    constexpr unsigned Elements = Kind == 8 ? 32 : 256;
    constexpr unsigned Bytes = Kind == 8 ? 34 : (Kind == 13 ? 176 : 210);
    constexpr unsigned waves = Pack ? Q8Width / Outputs : Q8Waves;
    const dim3 grid((rows - 1) / (Outputs * waves) + 1, groups);
#define SHORT_WINDOW(n) window_dense_q8<Kind, Elements, Bytes, Outputs, n, Pack><<<grid, waves * Q8Width>>>(weights, input, output, rows, columns, tokens)
    switch (tokens) {
    case 3: SHORT_WINDOW(3); break;
    case 4: SHORT_WINDOW(4); break;
    case 5: SHORT_WINDOW(5); break;
    case 6: SHORT_WINDOW(6); break;
    default: SHORT_WINDOW(2); break;
    }
#undef SHORT_WINDOW
}

extern "C" int ds_gpu_hip_project_pack_q8(unsigned kind, const uint8_t* weights,
    const DenseQ8Block* input, float* output, unsigned rows, unsigned columns, unsigned groups,
    unsigned tokens) {
    if (!rows || rows % Q8Width || !columns || columns % 256 || !groups || tokens < 2 || tokens > 5)
        return hipErrorInvalidValue;
    if (kind == 8)
        short_projection<8, 2, true>(weights, input, output, rows, columns, groups, tokens);
    else if (kind == 13)
        short_projection<13, 2, true>(weights, input, output, rows, columns, groups, tokens);
    else if (kind == 14)
        short_projection<14, 2, true>(weights, input, output, rows, columns, groups, tokens);
    else
        return hipErrorInvalidValue;
    return hipGetLastError();
}

template <unsigned Kind, unsigned Columns>
static void launch_short_dense(const uint8_t* weights, const DenseQ8Block* input, float* output,
                               unsigned tokens) {
    constexpr unsigned Rows = Columns == 1280 ? 32768 : 5120;
#define PROJECT(n) case n: { \
    constexpr unsigned blocks = Rows / (ProjectionOutputs<Kind, Columns, n> * Q8Waves); \
    short_dense_projection<Kind, Columns, n><<<blocks, Threads>>>(weights, input, output); \
    break; \
}
    switch (tokens) {
        PROJECT(2)
        PROJECT(3)
        PROJECT(4)
        PROJECT(5)
        PROJECT(6)
    }
#undef PROJECT
}

extern "C" int ds_gpu_hip_batch_q8(unsigned kind, const uint8_t* weights, const void* packed,
    float* output, unsigned rows, unsigned columns, unsigned groups, unsigned tokens, bool wmma) {
    if (!rows || !groups || !columns || !tokens) return hipErrorInvalidValue;
    auto* x = static_cast<const DenseQ8Block*>(packed);
    if (groups == 1 && tokens >= 2 && tokens <= 6 && (kind == 13 || kind == 14)) {
        if (rows == 32768 && columns == 1280) {
            if (kind == 13) launch_short_dense<13, 1280>(weights, x, output, tokens);
            else launch_short_dense<14, 1280>(weights, x, output, tokens);
            return hipGetLastError();
        }
        if (rows == 5120 && columns == 8192) {
            if (kind == 13) launch_short_dense<13, 8192>(weights, x, output, tokens);
            else launch_short_dense<14, 8192>(weights, x, output, tokens);
            return hipGetLastError();
        }
    }
    if (wmma && kind == 13 && tokens % 16 == 0 && rows % 16 == 0 && columns % 256 == 0) {
        const auto grid = [&](unsigned span) { return dim3(rows / 16, groups, tokens / span); };
        // 64-token tiles use half the shared
        // memory per block and reduce register pressure on gfx1201.
        if (tokens % 64 == 0)
            matrix_dense_q8<13,8,4><<<grid(64),256>>>(weights,x,output,rows,columns);
        else if (tokens % 32 == 0)
            matrix_dense_q8<13,8,2><<<grid(32),256>>>(weights,x,output,rows,columns);
        else
            matrix_dense_q8<13,8><<<grid(16),256>>>(weights,x,output,rows,columns);
        return hipGetLastError();
    }
    if (wmma && tokens % 16 == 0 && rows % 16 == 0 && columns % 256 == 0 && (kind==8 || kind==14)) {
        // A 512-token batch supplies enough blocks even for 512-row KV.
        // Keep four tiles for short Q8_0 dot products.
        const auto grid = [&](unsigned span) { return dim3(rows / 16, groups, tokens / span); };
        const bool wide = rows >= 512 && tokens >= 512 && tokens % 128 == 0;
        if (wide && kind == 8 && columns >= 4096)
            matrix_dense_q8<8,8,8><<<grid(128),256>>>(weights,x,output,rows,columns);
        else if ((rows >= 1024 || wide) && tokens % 128 == 0 && kind == 14)
            matrix_dense_q8<14,8,8><<<grid(128),256>>>(weights,x,output,rows,columns);
        else if (rows >= 1024 && tokens % 64 == 0 && kind == 8)
            matrix_dense_q8<8,8,4><<<grid(64),256>>>(weights,x,output,rows,columns);
        else if (rows >= 1024 && tokens % 64 == 0)
            matrix_dense_q8<14,8,4><<<grid(64),256>>>(weights,x,output,rows,columns);
        else if (tokens % 32 == 0 && kind == 8)
            matrix_dense_q8<8,8,2><<<grid(32),256>>>(weights,x,output,rows,columns);
        else if (tokens % 32 == 0)
            matrix_dense_q8<14,8,2><<<grid(32),256>>>(weights,x,output,rows,columns);
        else if (kind == 8)
            matrix_dense_q8<8,8><<<grid(16),256>>>(weights,x,output,rows,columns);
        else
            matrix_dense_q8<14,8><<<grid(16),256>>>(weights,x,output,rows,columns);
        return hipGetLastError();
    }
    const auto grid = [&](unsigned outputs) {
        return dim3((rows - 1) / (outputs * Q8Waves) + 1, groups, (tokens + 7) / 8);
    };
    if (kind == 13 && columns % 256 == 0) {
        // Q_B benefits from wider row reuse. The tall K dimension in O_B
        // instead favors one row per wave for the shortest windows.
        if (rows == 32768 && columns == 1280 && tokens >= 3 && tokens <= 5)
            short_projection<13, 4>(weights, x, output, rows, columns, groups, tokens);
        else if (rows == 5120 && columns == 8192 && (tokens == 2 || tokens == 3))
            short_projection<13, 1>(weights, x, output, rows, columns, groups, tokens);
        else if (tokens >= 2 && tokens <= 6 && rows % 2 == 0)
            short_projection<13, 2>(weights, x, output, rows, columns, groups, tokens);
        else if (rows % 2 == 0)
            window_dense_q8<13, 256, 176, 2><<<grid(2), Threads>>>(weights, x, output, rows, columns, tokens);
        else
            window_dense_q8<13, 256, 176, 1><<<grid(1), Threads>>>(weights, x, output, rows, columns, tokens);
        return hipGetLastError();
    }
    if (tokens <= 6 && rows % 4 == 0 && columns % 256 == 0 && (kind == 8 || kind == 14)) {
        const bool wide = tokens >= 3 && rows >= 5120;
        if (kind == 8) {
            if (wide) short_projection<8, 4>(weights, x, output, rows, columns, groups, tokens);
            else short_projection<8, 2>(weights, x, output, rows, columns, groups, tokens);
        } else {
            if (wide) short_projection<14, 4>(weights, x, output, rows, columns, groups, tokens);
            else short_projection<14, 2>(weights, x, output, rows, columns, groups, tokens);
        }
        return hipGetLastError();
    }
    if (kind == 8 && columns % 32 == 0 && rows % 4 == 0)
        window_dense_q8<8, 32, 34, 4><<<grid(4), Threads>>>(weights, x, output, rows, columns, tokens);
    else if (kind == 14 && columns % 256 == 0 && rows % 2 == 0)
        window_dense_q8<14, 256, 210, 2><<<grid(2), Threads>>>(weights, x, output, rows, columns, tokens);
    else if (kind == 8 && columns % 32 == 0)
        window_dense_q8<8, 32, 34, 1><<<grid(1), Threads>>>(weights, x, output, rows, columns, tokens);
    else if (kind == 14 && columns % 256 == 0)
        window_dense_q8<14, 256, 210, 1><<<grid(1), Threads>>>(weights, x, output, rows, columns, tokens);
    else return hipErrorInvalidValue;
    return hipGetLastError();
}
#endif

template <typename Cache>
static int store_local_attention_row(Cache* keys, Cache* values, const float* row,
    unsigned capacity, unsigned index, const float* rotary, const float* norm, float epsilon) {
    if (capacity == 0 || capacity > 262149 || index >= capacity)
        return RUNTIME(ErrorInvalidValue);
    RotaryPairs phases{};
    if (rotary != nullptr) {
        for (unsigned i = 0; i < AttentionRotaryWidth; ++i) phases.val[i] = rotary[i];
    }
    store_attention_row<true><<<1, AttentionThreads>>>(
        keys, values, row, capacity, index, phases, rotary != nullptr, norm, epsilon);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_store_compressed_rows(void* keys, void* values, const float* rows,
    unsigned capacity, unsigned start, unsigned count, bool half_kv) {
    if (!count || capacity > 262149 || start >= capacity || count > capacity - start)
        return RUNTIME(ErrorInvalidValue);
    if (half_kv) {
        store_attention_row<false><<<count, AttentionThreads>>>(static_cast<__half*>(keys),
            static_cast<__half*>(values), rows, capacity, start, RotaryPairs{}, false, nullptr, 0.0f);
    } else {
        store_attention_row<false><<<count, AttentionThreads>>>(static_cast<float*>(keys),
            static_cast<float*>(values), rows, capacity, start, RotaryPairs{}, false, nullptr, 0.0f);
    }
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_store_normalized_attention_row(void* keys, void* values, const float* row,
    unsigned capacity, unsigned index, const float* rotary, const float* weights, float epsilon,
    bool half_kv) {
    if (weights == nullptr) return RUNTIME(ErrorInvalidValue);
    if (half_kv) return store_local_attention_row(static_cast<__half*>(keys),
        static_cast<__half*>(values), row, capacity, index, rotary, weights, epsilon);
    return store_local_attention_row(static_cast<float*>(keys), static_cast<float*>(values),
        row, capacity, index, rotary, weights, epsilon);
}

extern "C" int ds_gpu_store_normalized_attention_rows(void* keys, void* values, const float* rows,
    unsigned capacity, unsigned start, unsigned count, const float* rotary,
    const float* weights, float epsilon, bool half_kv) {
    if (weights == nullptr || rotary == nullptr || count == 0 || count > AttentionStoreRows
        || start > capacity || count > capacity - start) return RUNTIME(ErrorInvalidValue);
    RotaryBatch phases{};
    for (unsigned row = 0; row < count; ++row) {
        for (unsigned i = 0; i < AttentionRotaryWidth; ++i) {
            phases.rows[row].val[i] = rotary[row * AttentionRotaryWidth + i];
        }
    }
    if (half_kv) {
        store_attention_rows<<<count, AttentionThreads>>>(static_cast<__half*>(keys),
            static_cast<__half*>(values), rows, capacity, start, phases, weights, epsilon);
    } else {
        store_attention_rows<<<count, AttentionThreads>>>(static_cast<float*>(keys),
            static_cast<float*>(values), rows, capacity, start, phases, weights, epsilon);
    }
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_attention_heads(float* output, const float* query,
    const void* keys, const void* values, const void* compressed_keys,
    const void* compressed_values, const float* sinks, unsigned heads, unsigned capacity,
    unsigned rows, unsigned compressed, const float* forward, const float* inverse, float root_width,
    bool half_kv) {
    if (heads == 0 || rows == 0 || rows > capacity || compressed > capacity
        || rows + compressed > AttentionMaxScores
        || capacity > AttentionMaxRows) return RUNTIME(ErrorInvalidValue);
    RotaryPairs fwd, inv;
    for (unsigned i = 0; i < AttentionRotaryWidth; ++i) {
        fwd.val[i] = forward[i];
        inv.val[i] = inverse[i];
    }
    const bool wide = rows + compressed > AttentionThreads;
#define LAUNCH_ATTENTION(cache_type, score_capacity) \
    attention_heads<cache_type, score_capacity><<<heads, AttentionThreads>>>(output, query, \
        static_cast<const cache_type*>(keys), static_cast<const cache_type*>(values), \
        static_cast<const cache_type*>(compressed_keys), static_cast<const cache_type*>(compressed_values), \
        sinks, rows, compressed, capacity, fwd, inv, root_width)
    if (half_kv) {
        if (wide) LAUNCH_ATTENTION(__half, AttentionMaxScores);
        else LAUNCH_ATTENTION(__half, AttentionThreads);
    } else {
        if (wide) LAUNCH_ATTENTION(float, AttentionMaxScores);
        else LAUNCH_ATTENTION(float, AttentionThreads);
    }
#undef LAUNCH_ATTENTION
    return RUNTIME(GetLastError)();
}

extern "C" size_t ds_gpu_tiled_attention_bytes(unsigned heads, unsigned capacity) {
    if (!heads || heads % HeadsPerTile || !capacity || capacity > AttentionMaxRows) return 0;
    const unsigned scores = 2 * capacity < AttentionMaxScores ? 2 * capacity : AttentionMaxScores;
    const unsigned tiles = (scores - 1) / KeysPerTile + 1;
    return size_t(tiles) * heads * PartialStride * sizeof(float);
}

struct QueryWindow {
    const float* forward;
    const float* inverse;
    const unsigned* selected;
    const unsigned* device;
    unsigned start, rows, compressed;
};

#if defined(__HIP__)
template<unsigned H>
__global__ void publish_scores(float* partials, const float* query, const __half2* raw,
    const __half2* extra, unsigned heads, float scale, TileQueries batch, unsigned* done) {
    unsigned i = blockIdx.z;
    const auto& p = batch.row[i];
    if (blockIdx.y * KeysPerTile >= p.total) return;
    score_tile<H, true, AttentionThreads, false>(
        partials + i * gridDim.y * heads * PartialStride,
        query + i * heads * AttentionWidth, raw + p.start * AttentionPairs,
        extra, heads, p.rows, p.total, p.forward, scale, p.slots);
    // Every wave writes partials. Publish only after the whole block is done.
    __threadfence();
    __syncthreads();
    publish_row(done, i);
}
__global__ void consume_scores(float* output, const float* partials, const float* sinks,
                              unsigned heads, unsigned stride, TileResults batch, PairTarget target) {
    const unsigned i = blockIdx.y;
    await_row(target, i);
    merge_tiles(output + i * heads * AttentionWidth, partials + i * stride * heads * PartialStride,
                sinks, heads, batch.tiles[i], batch.inverse[i]);
}
#endif

extern "C" int ds_gpu_attention_queries(float* output, const float* queries, const void* values,
    const void* extra, const float* sinks, float* scratch, size_t bytes, unsigned heads,
    const QueryWindow* windows, unsigned count, float root_width, bool matrix_scores
#if defined(__HIP__)
    , AqlPair pair
#endif
    ) {
    constexpr unsigned waves = AttentionThreads / Q8Width;
#if defined(__HIP__)
    constexpr unsigned alignment = 2 * waves;
#else
    constexpr unsigned alignment = HeadsPerTile;
#endif
    if (!count || count > QueryBatch || !heads || heads % alignment || !scratch || !values)
        return RUNTIME(ErrorInvalidValue);
    TileQueries batch{};
    TileResults results{};
    unsigned tiles = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto& w = windows[i];
        if (!w.rows || w.rows > AttentionMaxRows || w.start > AttentionMaxRows - w.rows ||
            w.compressed > 512 || (w.compressed && !extra) || w.rows + w.compressed > AttentionMaxScores)
            return RUNTIME(ErrorInvalidValue);
        auto& p = batch.row[i];
        p.start = w.start;
        p.rows = w.rows;
        p.total = w.rows + w.compressed;
        std::memcpy(p.forward.val, w.forward, sizeof(p.forward.val));
        std::memcpy(results.inverse[i].val, w.inverse, sizeof(results.inverse[i].val));
        if (w.device) p.slots.device = w.device;
        else if (w.selected) std::memcpy(p.slots.rows, w.selected, w.compressed * sizeof(unsigned));
        else for (unsigned j = 0; j < w.compressed; ++j) p.slots.rows[j] = j;
        results.tiles[i] = (p.total + KeysPerTile - 1) / KeysPerTile;
        if (tiles < results.tiles[i]) tiles = results.tiles[i];
    }
    if (size_t(tiles) * count * heads * PartialStride * sizeof(float) > bytes)
        return RUNTIME(ErrorInvalidValue);
    const auto* raw = static_cast<const __half2*>(values);
    const auto* compressed = static_cast<const __half2*>(extra);
#if defined(__HIP__)
    // Four heads reuse each KV load and conversion. Small batches need
    // the extra independent blocks of the two-head kernel instead.
    unsigned active_tiles = 0;
    for (unsigned i = 0; i < count; ++i) active_tiles += results.tiles[i];
    // A complete batch can store weights in place of partial value vectors.
    bool full = heads == 64 && (count == 8 || count == QueryBatch) && tiles == 640 / KeysPerTile;
    for (unsigned i = 0; i < count; ++i) full &= batch.row[i].total == 640;
    if (pair.device && heads == 64 && count <= 6 && !full) {
        const unsigned blocks = heads / (waves * (active_tiles >= 64 ? 4 : 2));
        const dim3 grid(blocks, tiles, count);
        if (active_tiles >= 64)
            publish_scores<4><<<grid, AttentionThreads>>>(scratch, queries, raw, compressed,
                heads, 1.0f / root_width, batch, pair.device);
        else
            publish_scores<2><<<grid, AttentionThreads>>>(scratch, queries, raw, compressed,
                heads, 1.0f / root_width, batch, pair.device);
        return launch_consumer(pair, count, blocks, results.tiles, consume_scores,
            dim3(heads, count), AttentionThreads, output, scratch, sinks, heads, tiles, results);
    }
    if (full) {
        static const bool share = [] {
            const char* flag = std::getenv("HAYASE_SHARE_KV");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        bool pairs = share;
        for (unsigned i = 0; i < count; ++i) pairs &= batch.row[i].rows == 128;
        if (matrix_scores) {
            score_matrix<<<dim3(2, 5, count), 128>>>(
                scratch, queries, raw, compressed, heads, 1.0f / root_width, batch);
        } else if (pairs) {
            score_query_pairs<<<dim3(heads / (4 * waves), tiles, count / 2), 2 * AttentionThreads>>>(
                scratch, queries, raw, compressed, heads, 1.0f / root_width, batch);
        } else {
            score_queries<4, AttentionThreads, true><<<dim3(heads / (4 * waves), tiles, count), AttentionThreads>>>(
                scratch, queries, raw, compressed, heads, 1.0f / root_width, batch);
        }
        const auto status = RUNTIME(GetLastError)();
        if (status != RUNTIME(Success)) return status;
        merge_weighted_values<<<dim3(heads / ValueHeads, count), ValueThreads>>>(
            output, scratch, sinks, raw, compressed, heads, batch, results);
        return RUNTIME(GetLastError)();
    } else if (heads == 64 && active_tiles >= 64) {
        score_queries<4><<<dim3(heads / (4 * waves), tiles, count), AttentionThreads>>>(
            scratch, queries, raw, compressed, heads, 1.0f / root_width, batch);
    } else
#else
    // Half keys, queries and probabilities plus FP32 scores share the tile scratch.
    const auto width = tiles * KeysPerTile;
    const size_t tensor_bytes = count * (sizeof(__half) * (width * 512 + 64 * 512 + 64 * width)
                                         + sizeof(float) * 64 * width);
    if (matrix_scores && heads == 64 && count == QueryBatch && tiles >= 4 && bytes >= tensor_bytes)
        return tensor_attention(output, queries, raw, compressed, sinks, scratch, count, width,
                                1.0f / root_width, batch, results);
    // For full query batches with short KV histories, share each half2
    // conversion across four heads while retaining 16 heads per block.
    if (heads == 64 && count == QueryBatch && tiles >= 2 && tiles <= 8) {
        constexpr unsigned block = 128;
        score_queries<4, block><<<dim3(heads / (4 * (block / Q8Width)), tiles, count), block>>>(
            scratch, queries, raw, compressed, heads, 1.0f / root_width, batch);
    } else
#endif
    if (heads % (2 * waves) == 0) {
        score_queries<2><<<dim3(heads / (2 * waves), tiles, count), AttentionThreads>>>(
            scratch, queries, raw, compressed, heads, 1.0f / root_width, batch);
    } else {
        score_queries<1><<<dim3((heads + waves - 1) / waves, tiles, count), AttentionThreads>>>(
            scratch, queries, raw, compressed, heads, 1.0f / root_width, batch);
    }
    const auto status = RUNTIME(GetLastError)();
    if (status != RUNTIME(Success)) return status;
    merge_queries<<<dim3(heads, count), AttentionThreads>>>(output, scratch, sinks, heads, tiles, results);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_attention_tiled(float* output, const float* query, const void* values,
    const void* compressed_values, const float* sinks, float* scratch, unsigned heads,
    unsigned rows, unsigned compressed, const float* forward, const float* inverse, float root_width,
    const unsigned* selected, bool device_selected, bool matrix) {
    if (!heads || heads % HeadsPerTile || !rows || rows > AttentionMaxRows || compressed > AttentionMaxRows
        || rows + compressed > AttentionMaxScores || values == nullptr
        || (compressed && compressed_values == nullptr) || scratch == nullptr)
        return RUNTIME(ErrorInvalidValue);
    RotaryPairs fwd, inv;
    for (unsigned i = 0; i < AttentionRotaryWidth; ++i) {
        fwd.val[i] = forward[i];
        inv.val[i] = inverse[i];
    }
    const unsigned total = rows + compressed;
    const unsigned tiles = (total - 1) / KeysPerTile + 1;
    constexpr unsigned waves = AttentionThreads / Q8Width;
    const unsigned blocks = (heads + waves - 1) / waves;
    const auto launch = [&](auto selection) {
#if defined(__HIP__)
        if (matrix && heads % 16 == 0) {
            matrix_attention<<<dim3(heads/16,tiles),512>>>(scratch,query,
                static_cast<const __half2*>(values),static_cast<const __half2*>(compressed_values),
                heads,rows,total,fwd,1.0f/root_width,selection);
            return;
        }
#endif
        if (total >= 352 && heads % (2 * waves) == 0) {
            attention_tile<2><<<dim3(blocks / 2, tiles), AttentionThreads>>>(scratch, query,
                static_cast<const __half2*>(values), static_cast<const __half2*>(compressed_values),
                heads, rows, total, fwd, 1.0f / root_width, selection);
        } else {
            attention_tile<<<dim3(blocks, tiles), AttentionThreads>>>(scratch, query,
                static_cast<const __half2*>(values), static_cast<const __half2*>(compressed_values),
                heads, rows, total, fwd, 1.0f / root_width, selection);
        }
    };
    if (selected) {
        if (compressed > 512) return RUNTIME(ErrorInvalidValue);
        AttentionSelection selection{};
        if (device_selected) selection.device = selected;
        else std::memcpy(selection.rows, selected, compressed * sizeof(unsigned));
        launch(selection);
    } else {
        launch(LinearSelection{});
    }
    const auto status = RUNTIME(GetLastError)();
    if (status != RUNTIME(Success)) return status;
    combine_attention_tiles<<<heads, AttentionThreads>>>(output, scratch, sinks, heads, tiles, inv);
    return RUNTIME(GetLastError)();
}

#if defined(__HIP__)
extern "C" bool ds_gpu_wave32_supported() {
    int device;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess
        || hipGetDeviceProperties(&properties, device) != hipSuccess) return false;
    const auto* name = properties.gcnArchName;
    return properties.warpSize == WaveLanes && std::strncmp(name, "gfx1201", 7) == 0
        && (name[7] == '\0' || name[7] == ':');
}

extern "C" int ds_gpu_matvec_wave32(unsigned kind, const uint8_t* weights, const float* input,
                                    float* output, unsigned rows, unsigned columns, bool accumulate) {
    if (rows == 0 || columns == 0) return hipErrorInvalidValue;
    const auto blocks = (rows - 1) / WavesPerBlock + 1;
#define LAUNCH(id, elements, bytes) \
    case id: \
        if (columns % elements != 0) return hipErrorInvalidValue; \
        packed_matvec_wave32<id, elements, bytes><<<blocks, Threads>>>(weights, input, output, rows, columns, accumulate); \
        break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return hipErrorInvalidValue;
    }
#undef LAUNCH
    return hipGetLastError();
}
#endif

extern "C" int ds_gpu_unpack_rows(unsigned kind, const uint8_t* weights, float* output,
                                  unsigned columns, unsigned rows) {
    if (!columns || !rows) return RUNTIME(ErrorInvalidValue);
    const dim3 blocks((columns - 1) / Threads + 1, rows);
#define LAUNCH(id, elements, bytes) \
    case id: \
        if (columns % elements != 0) return RUNTIME(ErrorInvalidValue); \
        unpack_rows<id, elements, bytes><<<blocks, Threads>>>(weights, output, columns); break
    switch (kind) {
        LAUNCH(20, 32, 18);
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_unpack_row(unsigned kind, const uint8_t* weights, float* output,
                                 unsigned columns) {
    return ds_gpu_unpack_rows(kind, weights, output, columns, 1);
}

__global__ void gated_activation(float* gate, const float* up, unsigned width, float scale) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        gate[i] = expert_activation(gate[i], up[i], scale);
    }
}

extern "C" int ds_gpu_gated_activation(float* gate, const float* up, unsigned width, float scale) {
    gated_activation<<<(width - 1) / Threads + 1, Threads>>>(gate, up, width, scale);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_prefill_matvec(unsigned kind, const uint8_t* weights, const float* input,
    float* output, const PrefillExpertUse* uses, unsigned rows, unsigned columns, unsigned tokens,
    bool down, bool wave32, bool tensor) {
    if (rows == 0 || columns == 0 || tokens == 0) return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    const bool shared = wave32;
#else
    const bool shared = true;
    if (down && kind == 14 && columns % 256 == 0 && rows % 2 == 0 && tokens >= 3 && tokens <= 6) {
        shared_k_projection<6, 2, false, 14><<<dim3(rows / 2, 1), Threads>>>(
            weights, nullptr, input, output, uses, columns, tokens);
        return RUNTIME(GetLastError)();
    }
    if (tensor && down && kind == 14 && columns % 256 == 0 && rows % 64 == 0 && tokens >= 32) {
        shared_mma<false><<<dim3(rows / 64, (tokens + 31) / 32), Threads>>>(
            weights, nullptr, input, output, uses, rows, columns, tokens);
        return cudaGetLastError();
    }
    if (down && kind == 14 && columns % 256 == 0 && rows % 4 == 0 && tokens >= 16) {
        shared_k_projection<16, 4, false, 14><<<dim3(rows / 4, (tokens + 15) / 16), Threads>>>(
            weights, nullptr, input, output, uses, columns, tokens);
        return RUNTIME(GetLastError)();
    }
#endif
    if (down && shared && kind == 13 && columns % 256 == 0 && rows % 2 == 0 && tokens >= 16) {
#if !defined(__HIP__)
        if (rows % 4 == 0) {
            shared_k_projection<16, 4, false><<<dim3(rows / 4, (tokens + 15) / 16), Threads>>>(
                weights, nullptr, input, output, uses, columns, tokens);
            return RUNTIME(GetLastError)();
        }
#endif
        shared_k_projection<16, 2, false><<<dim3(rows / 2, (tokens + 15) / 16), Threads>>>(
            weights, nullptr, input, output, uses, columns, tokens);
        return RUNTIME(GetLastError)();
    }
#if defined(__HIP__)
    if (down && wave32) {
        const dim3 blocks((rows - 1) / WavesPerBlock + 1, (tokens + 1) / 2);
#define LAUNCH(id, elements, bytes) \
        case id: \
            if (columns % elements != 0) return hipErrorInvalidValue; \
            packed_prefill_down_wave32<id, elements, bytes><<<blocks, Threads>>>(weights, input, output, uses, rows, columns, tokens); \
            break
        switch (kind) {
            QUANT_TYPES(LAUNCH);
            default: return RUNTIME(ErrorInvalidValue);
        }
#undef LAUNCH
        return RUNTIME(GetLastError)();
    }
#endif
    if (tokens > 1) {
        const dim3 blocks(rows, (tokens + 1) / 2);
#define LAUNCH(id, elements, bytes) \
        case id: packed_prefill_pair<id, elements, bytes><<<blocks, Threads>>>(weights, input, output, uses, columns, tokens, down); break
        switch (kind) {
            QUANT_TYPES(LAUNCH);
            default: return RUNTIME(ErrorInvalidValue);
        }
#undef LAUNCH
        return RUNTIME(GetLastError)();
    }
    const dim3 blocks(rows, tokens);
#define LAUNCH(id, elements, bytes) \
    case id: packed_prefill_matvec<id, elements, bytes><<<blocks, Threads>>>(weights, input, output, uses, columns, down); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_quantize_routed_q8_1(
    const float* input, void* packed, unsigned columns, unsigned tokens,
    PrefillExpertUse* dst, const PrefillExpertUse* uses, unsigned count) {
    ShortRoutes routes{};
    if (!columns || columns % Q8Width || !tokens || !count || count > sizeof(routes.rows)/sizeof(*uses))
        return RUNTIME(ErrorInvalidValue);
    std::memcpy(routes.rows, uses, count * sizeof(*uses));
    const unsigned blocks = columns / Q8Width;
    const dim3 grid((blocks - 1) / Q8Waves + 1, tokens);
    quantize_routed_q8_1<<<grid, Threads>>>(input, static_cast<ExpertQ8Block*>(packed), blocks, dst, routes, count);
    return RUNTIME(GetLastError)();
}

static int launch_quantize_expert_q8(
    const float* input, void* packed, unsigned columns, unsigned tokens, bool q8_1) {
    if (columns == 0 || columns % Q8Width != 0 || tokens == 0) return RUNTIME(ErrorInvalidValue);
    const unsigned blocks = columns / Q8Width;
    const dim3 grid((blocks - 1) / Q8Waves + 1, tokens);
    auto* output = static_cast<ExpertQ8Block*>(packed);
    if (q8_1) quantize_expert_q8<true><<<grid, Threads>>>(input, output, blocks);
    else quantize_expert_q8<false><<<grid, Threads>>>(input, output, blocks);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_quantize_expert_q8(
    const float* input, void* packed, unsigned columns, unsigned tokens) {
    return launch_quantize_expert_q8(input, packed, columns, tokens, false);
}

extern "C" int ds_gpu_quantize_expert_q8_1(
    const float* input, void* packed, unsigned columns, unsigned tokens) {
    return launch_quantize_expert_q8(input, packed, columns, tokens, true);
}

extern "C" int ds_gpu_pack_dense_q8(const float* input, void* packed, unsigned columns) {
    if (!columns || columns % Q8Width) return RUNTIME(ErrorInvalidValue);
    const unsigned blocks = columns / Q8Width;
    pack_dense_q8<<<(blocks - 1) / Q8Waves + 1, Threads>>>(input,
        static_cast<DenseQ8Block*>(packed), blocks);
    return RUNTIME(GetLastError)();
}

template <bool SharedWeights>
static int launch_grouped_dense_q8(unsigned kind, const uint8_t* weights, const void* packed,
    float* output, unsigned rows, unsigned columns, unsigned groups) {
    if (!rows || !columns || !groups) return RUNTIME(ErrorInvalidValue);
    const auto* input = static_cast<const DenseQ8Block*>(packed);
    const dim3 grid((rows - 1) / Q8Waves + 1, groups);
    if (kind == 8 && columns % 32 == 0)
        grouped_dense_q8<8, 32, 34, false, SharedWeights><<<grid, Threads>>>(weights, input, output, rows, columns);
    else if (kind == 12 && columns % 256 == 0)
        grouped_dense_q8<12, 256, 144, false, SharedWeights><<<grid, Threads>>>(weights, input, output, rows, columns);
    else if (kind == 13 && columns % 256 == 0)
        grouped_dense_q8<13, 256, 176, false, SharedWeights><<<grid, Threads>>>(weights, input, output, rows, columns);
    else if (kind == 14 && columns % 256 == 0)
        grouped_dense_q8<14, 256, 210, false, SharedWeights><<<grid, Threads>>>(weights, input, output, rows, columns);
    else
        return RUNTIME(ErrorInvalidValue);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_grouped_dense_q8(unsigned kind, const uint8_t* weights, const void* packed,
    float* output, unsigned rows, unsigned columns, unsigned groups) {
    return launch_grouped_dense_q8<false>(kind, weights, packed, output, rows, columns, groups);
}

extern "C" int ds_gpu_shared_dense_q8(unsigned kind, const uint8_t* weights, const void* packed,
    float* output, unsigned rows, unsigned columns, unsigned groups) {
    // Small KV projections need all the independent workgroups for occupancy.
    if (groups >= 2 && rows >= 2048 && columns &&
        ((kind == 12 && columns % 256 == 0) || (kind == 8 && columns % 32 == 0))) {
        const unsigned pairs = (groups - 1) / 2 + 1;
        const dim3 grid((rows - 1) / Q8Waves + 1, pairs);
        const auto* input = static_cast<const DenseQ8Block*>(packed);
        auto* second = output + uint64_t(pairs) * rows;
        if (kind == 12)
            two_input_dense_q8<12, 256, 144, true><<<grid, Threads>>>(weights, input, output, second, rows, columns, groups);
        else
            two_input_dense_q8<8, 32, 34, true><<<grid, Threads>>>(weights, input, output, second, rows, columns, groups);
        return RUNTIME(GetLastError)();
    }
    return launch_grouped_dense_q8<true>(kind, weights, packed, output, rows, columns, groups);
}

extern "C" int ds_gpu_two_input_dense_q8(unsigned kind, const uint8_t* weights, const void* packed,
    float* first, float* second, unsigned rows, unsigned columns, unsigned groups) {
    if (!rows || !columns || !groups) return RUNTIME(ErrorInvalidValue);
    const dim3 grid((rows - 1) / Q8Waves + 1, groups);
    const auto* input = static_cast<const DenseQ8Block*>(packed);
    if (kind == 8 && columns % 32 == 0)
        two_input_dense_q8<8, 32, 34><<<grid, Threads>>>(weights, input, first, second, rows, columns);
    else if (kind == 12 && columns % 256 == 0)
        two_input_dense_q8<12, 256, 144><<<grid, Threads>>>(weights, input, first, second, rows, columns);
    else if (kind == 13 && columns % 256 == 0)
        two_input_dense_q8<13, 256, 176><<<grid, Threads>>>(weights, input, first, second, rows, columns);
    else if (kind == 14 && columns % 256 == 0)
        two_input_dense_q8<14, 256, 210><<<grid, Threads>>>(weights, input, first, second, rows, columns);
    else
        return RUNTIME(ErrorInvalidValue);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_dense_q8_pair(unsigned kind, const uint8_t* first_weights, const uint8_t* second_weights,
    const void* packed, float* first, float* second, unsigned first_rows, unsigned second_rows, unsigned columns) {
    if (!first_rows || !second_rows || !columns) return RUNTIME(ErrorInvalidValue);
    const unsigned grid = (first_rows - 1) / Q8Waves + (second_rows - 1) / Q8Waves + 2;
    const auto* input = static_cast<const DenseQ8Block*>(packed);
    if (kind == 8 && columns % 32 == 0)
        grouped_dense_q8<8, 32, 34, true><<<grid, Threads>>>(first_weights, input, first, first_rows, columns,
            second_weights, second, second_rows);
    else if (kind == 12 && columns % 256 == 0)
        grouped_dense_q8<12, 256, 144, true><<<grid, Threads>>>(first_weights, input, first, first_rows, columns,
            second_weights, second, second_rows);
    else if (kind == 13 && columns % 256 == 0)
        grouped_dense_q8<13, 256, 176, true><<<grid, Threads>>>(first_weights, input, first, first_rows, columns,
            second_weights, second, second_rows);
    else if (kind == 14 && columns % 256 == 0)
        grouped_dense_q8<14, 256, 210, true><<<grid, Threads>>>(first_weights, input, first, first_rows, columns,
            second_weights, second, second_rows);
    else
        return RUNTIME(ErrorInvalidValue);
    return RUNTIME(GetLastError)();
}

#define Q8_EXPERT_TYPES(M) \
    M(8, 32, 34); M(10, 256, 84); M(12, 256, 144); M(16, 256, 66); M(17, 256, 74); M(18, 256, 98); M(19, 256, 50); M(22, 256, 82); M(29, 256, 56); M(39, 32, 17)

template <unsigned Tile, typename Submit>
static void short_q8_expert(unsigned blocks, unsigned tokens, bool fused, Submit submit) {
    const unsigned outputs = fused ? PackedRows<8, true, Tile> : PackedRows<8, false, Tile>;
    const dim3 grid((blocks + outputs - 1) / outputs, (tokens + Tile - 1) / Tile);
    if (fused)
        submit(packed_iq_rows<8, 34, true, Tile>, grid);
    else
        submit(packed_iq_rows<8, 34, false, Tile>, grid);
}

#if defined(__HIP__)
// Only the ordered down path consumes this layout. A scratch miss must
// leave the caller free to use the ordinary quantizer and fallback kernel.
extern "C" int ds_gpu_try_ordered_down(unsigned kind, const uint8_t* weights, const float* input,
    float* output, const PrefillExpertUse* uses, unsigned rows, unsigned columns, unsigned tokens,
    void* scratch, size_t bytes, bool* used) {
    *used = false;
    if ((kind != 17 && kind != 22) || tokens <= 128 || !rows || rows % 32 ||
        !columns || columns % 256 || !scratch) return hipSuccess;
    const unsigned groups = columns / 8;
    const uint64_t tiles = (uint64_t(tokens) + 15) / 16;
    const uint64_t needed = (rows + tiles * 16) * groups;
    if (needed > 0x7fffffff || needed * sizeof(ExpertWeightGroup) > bytes) return hipSuccess;
    *used = true;
    const unsigned count = rows * groups;
    auto* decoded = static_cast<ExpertWeightGroup*>(scratch);
    auto* packed = decoded + count;
    const dim3 grid(groups / 32, rows / 8);
    if (kind == 17)
        pack_ordered_weights<17, 74><<<grid, 256>>>(weights, nullptr, decoded, groups, count);
    else
        pack_ordered_weights<22, 82><<<grid, 256>>>(weights, nullptr, decoded, groups, count);
    quantize_ordered_down<<<dim3(groups / 4, tiles), 512>>>(input, packed, groups, tokens);
    ordered_expert<true><<<dim3(tiles, rows / 32), 256>>>(decoded, packed, output, uses, rows, groups, tokens);
    return hipGetLastError();
}
#endif

template <unsigned Kind, unsigned Elements, unsigned Bytes, typename Submit>
static void dispatch_prefill_expert(const uint8_t* weights, const uint8_t* up, const ExpertQ8Block* input,
    float* output, const PrefillExpertUse* uses, unsigned rows, unsigned columns, unsigned tokens, bool down,
    void* scratch, size_t scratch_bytes, Submit submit, bool wmma = false, bool reuse = false, bool wide_gate = false) {
#if !defined(__HIP__)
    if constexpr (Kind == 19 || Kind == 16 || Kind == 8) {
        if (wmma && tokens >= 16 && rows % (16 * Q8Waves) == 0 && (up || down)) {
            // Longer tiles amortize IQ1_S decoding. Short expert groups
            // need the extra independent warps of a 32-position tile.
            if constexpr (Kind == 19) {
                if (up && tokens > 64) {
                    if (tokens >= 192)
                        submit(route_mma<Kind, Bytes, true, 8, 2>,
                               dim3(rows / (16 * Q8Waves), (tokens + 63) / 64));
                    else
                        submit(route_mma<Kind, Bytes, true, 4, 2>,
                               dim3(rows / (16 * Q8Waves), (tokens + 31) / 32));
                    return;
                }
                if (!up && tokens > 32 && rows % (32 * Q8Waves) == 0) {
                    if (tokens >= 128)
                        submit(route_mma<Kind, Bytes, false, 8, 2>,
                               dim3(rows / (32 * Q8Waves), (tokens + 63) / 64));
                    else
                        submit(route_mma<Kind, Bytes, false, 4, 2>,
                               dim3(rows / (32 * Q8Waves), (tokens + 31) / 32));
                    return;
                }
            }
            if (up) {
                submit(route_mma<Kind, Bytes, true, 4>,
                       dim3(rows / (8 * Q8Waves), (tokens + 31) / 32));
            } else {
                submit(route_mma<Kind, Bytes, false, 4>,
                       dim3(rows / (16 * Q8Waves), (tokens + 31) / 32));
            }
            return;
        }
    }
#endif
#if defined(__HIP__)
    if constexpr (Kind == 10) {
        if (down && tokens >= 8 && rows % 4 == 0) {
            const dim3 grid((tokens - 1) / 8 + 1, (rows / 4 - 1) / Q8Waves + 1);
            tiled_q2_down<<<grid, Threads>>>(weights, input, output, uses, rows, columns, tokens);
            return;
        }
    }
    if constexpr (Kind == 8 || Kind == 16 || Kind == 17 || Kind == 18 || Kind == 19 || Kind == 22 || Kind == 29) {
        // Large IQ2_XS, IQ2_S and IQ1_M batches use eight-element dots instead
        // of the 16-element dots used for short batches.
        constexpr bool fine = Kind == 17 || Kind == 22 || Kind == 29;
        const unsigned limit = fine ? (up ? 48 : 128) : 128;
        // Large fused gates normally use the expanded 8-element dot product.
        // Switching to 32-element integer dots changes FP32 rounding.
        if constexpr (Kind == 16 || Kind == 19) {
            if (wide_gate && wmma && up && tokens > 128 && rows % 16 == 0 && columns % 256 == 0) {
                matrix_expert<Kind, Bytes, true, 4, 3><<<dim3(rows / 16, (tokens + 47) / 48), 128>>>(
                    weights, up, input, output, uses, rows, columns, tokens, false);
                return;
            }
        }
        if constexpr (Kind == 16 || Kind == 19 || fine) {
            // Reuse the idle up buffer for expanded weights and padded inputs.
            // Above 128 positions these gates and fine down projections
            // use eight-element dots even on the fallback path.
            const bool eligible = down ? (fine && !up) : up != nullptr;
            const unsigned tile_rows = down ? 32 : 16;
            if (wmma && eligible && tokens > 128 && rows % tile_rows == 0 && columns % 256 == 0 && scratch) {
                const unsigned projections = down ? 1 : 2;
                const unsigned groups = columns / 8;
                const uint64_t needed = (uint64_t(projections) * rows + ((uint64_t(tokens) + 15) / 16) * 16) * groups;
                if (needed <= 0x7fffffff && needed * sizeof(ExpertWeightGroup) <= scratch_bytes) {
                    const unsigned count = rows * groups;
                    auto* decoded = static_cast<ExpertWeightGroup*>(scratch);
                    auto* packed = decoded + projections * count;
                    const dim3 weight_grid(groups / 32, rows / 8, projections);
                    const dim3 input_grid(groups / 8, (tokens + 15) / 16);
                    pack_ordered_weights<Kind, Bytes><<<weight_grid, 256>>>(weights, up, decoded, groups, count);
                    const dim3 grid(input_grid.y, rows / tile_rows);
                    if (down) {
                        pack_ordered_inputs<true><<<input_grid, 128>>>(input, packed, uses, groups, tokens);
                        ordered_expert<true><<<grid, 256>>>(decoded, packed, output, uses, rows, groups, tokens);
                    } else {
                        pack_ordered_inputs<false><<<input_grid, 128>>>(input, packed, uses, groups, tokens);
                        if constexpr (Kind == 16 || Kind == 19) {
                            // Schedule two adjacent 16-row tiles per input tile.
                            if (rows % 32 == 0) {
                                ordered_gate32<<<dim3(grid.x * 2, grid.y / 2), 512>>>(
                                    decoded, packed, output, uses, rows, groups, tokens);
                                return;
                            }
                        }
                        ordered_expert<false><<<grid, 512>>>(decoded, packed, output, uses, rows, groups, tokens);
                    }
                    return;
                }
            }
        }
        if (wmma && rows % 16 == 0 && columns % 256 == 0 && tokens >= 16 &&
            (Kind == 8 || (!fine && down) || tokens <= limit)) {
            // Keep the four-wave reduction intact. A fused gate has twice
            // as many accumulators as down, so use smaller IQ tiles there.
            if constexpr (Kind == 16 || fine) {
                if (up && tokens > (fine ? 16 : 32)) {
                    matrix_expert<Kind, Bytes, true, 4, 3><<<dim3(rows / 16, (tokens + 47) / 48), 128>>>(
                        weights, up, input, output, uses, rows, columns, tokens, false);
                    return;
                }
            }
            if constexpr (Kind == 8) {
                if (up && tokens >= 1024) {
                    matrix_expert<Kind, Bytes, true, 4, 4><<<dim3(rows / 16, (tokens + 63) / 64), 128>>>(
                        weights, up, input, output, uses, rows, columns, tokens, false);
                    return;
                }
            }
            const bool pair_gate = Kind != 16 && !fine && tokens > 16 &&
                (Kind == 19 || tokens > 48 || (tokens <= 32 && (Kind != 8 || tokens >= 24)));
            if (up && pair_gate) {
                const dim3 grid(rows / 16, (tokens + 31) / 32);
                matrix_expert<Kind, Bytes, true, 4, 2><<<grid, 128>>>(
                    weights, up, input, output, uses, rows, columns, tokens, false);
                return;
            }
            if constexpr (!fine) {
                if (down && tokens >= (Kind == 8 ? 96 : 160)) {
                    matrix_expert<Kind, Bytes, false, 4, 4><<<dim3(rows / 16, (tokens + 63) / 64), 128>>>(
                        weights, nullptr, input, output, uses, rows, columns, tokens, true);
                    return;
                }
            }
            constexpr bool reuse_down = Kind == 8 || Kind == 19 || fine;
            const bool pair = ((tokens - 1) / 16) % 2 && (tokens <= 32 || reuse_down);
            if (down && !up && pair) {
                const dim3 pair(rows / 16, (tokens + 31) / 32);
                matrix_expert<Kind, Bytes, false, 4, 2><<<pair, 128>>>(
                    weights, nullptr, input, output, uses, rows, columns, tokens, true);
                return;
            }
            const dim3 tile(rows / 16, (tokens + 15) / 16);
            if (up)
                matrix_expert<Kind, Bytes, true, 4><<<tile, 128>>>(weights, up, input, output, uses, rows, columns, tokens, down);
            else
                matrix_expert<Kind, Bytes, false, 4><<<tile, 128>>>(weights, up, input, output, uses, rows, columns, tokens, down);
            return;
        }
    }
#endif
    const unsigned blocks = (rows - 1) / Q8Waves + 1;
    // Short Q8_0 verification windows can share a weight across every
    // position. Keep the pair kernel's column order and XOR reduction.
    if constexpr (Kind == 8) {
        if (tokens >= 3 && tokens < 16) {
            if (tokens <= 4)
                short_q8_expert<4>(blocks, tokens, up != nullptr, submit);
            else if (tokens <= 6 || (tokens >= 9 && tokens <= 12))
                short_q8_expert<6>(blocks, tokens, up != nullptr, submit);
            else
                short_q8_expert<8>(blocks, tokens, up != nullptr, submit);
            return;
        }
#if !defined(__HIP__)
        if (tokens >= 16) {
            const dim3 grid((blocks + 1) / 2, (tokens - 1) / 10 + 1);
            if (up)
                submit(packed_iq_rows<Kind, Bytes, true, 10>, grid);
            else
                submit(packed_iq_rows<Kind, Bytes, false, 10>, grid);
            return;
        }
#endif
    }
    if constexpr (Kind == 16 || Kind == 17 || Kind == 18 || Kind == 19 || Kind == 22 || Kind == 29) {
#if defined(__HIP__)
        const uint64_t groups = uint64_t(rows) * (columns / 8);
        // The idle up buffer is available after activation or for a fused gate.
        if (tokens >= 64 && scratch && groups <= 0x7fffffff &&
            groups * sizeof(ExpertWeightGroup) * (up ? 2 : 1) <= scratch_bytes) {
            auto* decoded = static_cast<ExpertWeightGroup*>(scratch);
            const auto* codes = reinterpret_cast<const uint8_t*>(decoded);
            // Reuse each expanded group across six positions in both passes.
            // Each accumulator keeps the original lane and K order.
            constexpr unsigned tile = 6;
            const dim3 grid((tokens - 1) / tile + 1, (blocks + 7) / 8);
            const unsigned chunks = (groups + Threads - 1) / Threads;
            if (up) {
                expand_iq<Kind, Bytes, true><<<chunks, Threads>>>(weights, up, decoded, groups);
                packed_iq_rows<Kind, Bytes, true, tile, true><<<grid, Threads>>>(
                    codes, reinterpret_cast<const uint8_t*>(decoded + groups), input, output, uses, rows, columns, tokens, false);
            } else {
                expand_iq<Kind, Bytes, false><<<chunks, Threads>>>(weights, nullptr, decoded, groups);
                packed_iq_rows<Kind, Bytes, false, tile, true><<<grid, Threads>>>(
                    codes, nullptr, input, output, uses, rows, columns, tokens, down);
            }
            return;
        }
        // On gfx1201 a three-position tail or 5-6 positions otherwise
        // reread the same packed blocks. Fuse the gate/up pairs and keep
        // the same lane order for every dot product.
        // Low-bit tile reuse adapted for gfx1201 from https://arxiv.org/abs/2609.15627
        if (reuse && (tokens == 3 || tokens == 5 || tokens == 6 ||
                      (tokens >= 9 && tokens <= 12))) {
            auto tile = [&](auto width) {
                constexpr unsigned T = decltype(width)::value;
                if (up) {
                    constexpr unsigned R = PackedRows<Kind, true, T>;
                    submit(packed_iq_rows<Kind, Bytes, true, T>, dim3((blocks + R - 1) / R));
                } else {
                    constexpr unsigned R = PackedRows<Kind, false, T>;
                    submit(packed_iq_rows<Kind, Bytes, false, T>, dim3((blocks + R - 1) / R));
                }
            };
            if (tokens == 3) tile(std::integral_constant<unsigned, 3>{});
            else if (tokens <= 6) tile(std::integral_constant<unsigned, 6>{});
            else tile(std::integral_constant<unsigned, 12>{});
            return;
        }
        const bool use_eight = tokens == 7 || tokens == 8 || tokens >= 13;
#else
        // Three positions fit in a single pass. For two positions only
        // the down projection benefits from sharing two output rows.
        if (tokens == 3 || (tokens == 2 && !up)) {
            const dim3 grid((blocks + 1) / 2);
            if (up) submit(packed_iq_rows<Kind, Bytes, true, 3>, grid);
            else if (tokens == 2) submit(packed_iq_rows<Kind, Bytes, false, 2>, grid);
            else submit(packed_iq_rows<Kind, Bytes, false, 3>, grid);
            return;
        }
        // For short runs, reducing each position in a subgroup also frees
        // registers for direct loads instead of shared-memory staging.
        if (tokens >= 4 && tokens <= 6) {
            if constexpr (Kind == 17 || Kind == 19 || Kind == 22) {
                if (up) {
                    submit(packed_iq_rows<Kind, Bytes, true, 6>, (blocks + 1) / 2);
                    return;
                }
            }
            if constexpr (Kind == 17 || Kind == 19) {
                if (!up) {
                    submit(packed_iq_rows<Kind, Bytes, false, 6>, (blocks + 1) / 2);
                    return;
                }
            }
        }
        // Staging uses block-wide barriers and aligned 16-byte copies.
        // Only launch full blocks, with identical loop counts in every lane.
        if (rows % (2 * Q8Waves) == 0 && columns % 256 == 0 && uintptr_t(input) % 16 == 0) {
            const unsigned x = blocks / 2;
            if constexpr (Kind == 16 || Kind == 19 || Kind == 22) {
                if (Kind == 16 && up && ((tokens >= 11 && tokens <= 12) || (tokens >= 21 && tokens <= 24))) {
                    submit(packed_iq_rows<Kind, Bytes, true, 12, false, true>, dim3(x, (tokens + 11) / 12));
                    return;
                }
                if (up && ((tokens >= 13 && tokens <= 16) || tokens >= 25)) {
                    submit(packed_iq_rows<Kind, Bytes, true, 16, false, true>, dim3(x, (tokens + 15) / 16));
                    return;
                }
            }
            if constexpr (Kind == 16 || Kind == 17 || Kind == 18 || Kind == 19 || Kind == 22 || Kind == 29) {
                if (Kind == 18 && down && !up && tokens >= 7 && tokens <= 8) {
                    submit(packed_iq_rows<Kind, Bytes, false, 8, false, true>, x);
                    return;
                }
                if ((Kind == 18 || Kind == 22) && down && !up && tokens >= 9 && tokens <= 10) {
                    submit(packed_iq_rows<Kind, Bytes, false, 10, false, true>, x);
                    return;
                }
                if (Kind == 18 && down && !up && tokens >= 11 && tokens <= 12) {
                    submit(packed_iq_rows<Kind, Bytes, false, 12, false, true>, x);
                    return;
                }
                if (down && !up && tokens >= 13 && tokens <= 16) {
                    submit(packed_iq_rows<Kind, Bytes, false, 16, false, true>, x);
                    return;
                }
                if (down && !up && tokens > 16) {
                    // Prefer 32 positions unless 24 covers the run with less padding.
                    const unsigned small = (tokens - 1) / 24 + 1;
                    const unsigned large = (tokens - 1) / 32 + 1;
                    if (3 * small < 4 * large)
                        submit(packed_iq_rows<Kind, Bytes, false, 24, false, true>, dim3(x, small));
                    else
                        submit(packed_iq_rows<Kind, Bytes, false, 32, false, true>, dim3(x, large));
                    return;
                }
            }
        }
        if constexpr (Kind == 16 || Kind == 19 || Kind == 22) {
            if (up && ((tokens >= 9 && tokens <= 10) || (tokens >= 17 && tokens <= 20))) {
                const dim3 grid((blocks + 1) / 2, (tokens - 1) / 10 + 1);
                submit(packed_iq_rows<Kind, Bytes, true, 10>, grid);
                return;
            }
        }
        // Avoid rereading the weights for pairs and four-position groups
        // when a single wider group covers the short run.
        if (!up && (tokens == 5 || tokens == 6)) {
            const dim3 grid((blocks + 1) / 2, 1);
            submit(packed_iq_rows<Kind, Bytes, false, 6>, grid);
            return;
        }
        if ((tokens >= 9 && tokens <= 12) || (tokens >= 17 && (!up || tokens <= 24))) {
            const dim3 grid((blocks + 1) / 2, (tokens - 1) / 12 + 1);
            if (up)
                submit(packed_iq_rows<Kind, Bytes, true, 12>, grid);
            else
                submit(packed_iq_rows<Kind, Bytes, false, 12>, grid);
            return;
        }
        // A partially filled 16-position tile still computes every position.
        // Keep the 8-position path when it saves a half tile on short runs.
        if (up && tokens >= 13 && (tokens >= 41 || (tokens - 1) % 16 >= 8)) {
            const dim3 grid((blocks + 1) / 2, (tokens - 1) / 16 + 1);
            submit(packed_iq_rows<Kind, Bytes, true, 16>, grid);
            return;
        }
        const bool use_eight = tokens >= (up ? 4 : 7);
#endif
        // Amortize codebook loads across long runs of the same expert.
        if (use_eight) {
            const dim3 grid((blocks + 1) / 2, (tokens - 1) / 8 + 1);
            if (up == nullptr)
                submit(packed_iq_rows<Kind, Bytes, false, 8>, grid);
            else
                submit(packed_iq_rows<Kind, Bytes, true, 8>, grid);
            return;
        }
        // A pair is cheaper than a four-row tail for five or six tokens.
        if constexpr (ShortIqRows<Kind, true> > 1) {
            if (up && tokens <= 2) {
                const dim3 grid((blocks - 1) / ShortIqRows<Kind, true> + 1);
                if (tokens == 1)
                    submit(packed_iq_rows<Kind, Bytes, true, 1>, grid);
                else
                    submit(packed_iq_rows<Kind, Bytes, true, 2>, grid);
                return;
            }
            if (!up && tokens == 2) {
                submit(packed_iq_rows<Kind, Bytes, false, 2>, dim3((blocks - 1) / ShortIqRows<Kind, false> + 1));
                return;
            }
        }
        if (tokens >= 9 || tokens == 3 || tokens == 4) {
            const unsigned outputs = up ? ShortIqRows<Kind, true> : ShortIqRows<Kind, false>;
            const dim3 grid((blocks - 1) / outputs + 1, (tokens - 1) / 4 + 1);
            if (up == nullptr)
                submit(packed_iq_rows<Kind, Bytes, false, 4>, grid);
            else
                submit(packed_iq_rows<Kind, Bytes, true, 4>, grid);
            return;
        }
    }
    const dim3 grid(blocks, (tokens - 1) / 2 + 1);
    if (up == nullptr)
        submit(packed_expert_q8<Kind, Elements, Bytes, false>, grid);
    else
        submit(packed_expert_q8<Kind, Elements, Bytes, true>, grid);
}

#if !defined(__HIP__)
#include "../cuda/expert-graph.cuh"
#endif

extern "C" int ds_gpu_prefill_expert_q8(unsigned kind, const uint8_t* weights, const uint8_t* up,
    const void* packed, float* output, const PrefillExpertUse* uses,
    unsigned rows, unsigned columns, unsigned tokens, bool down, void* scratch, size_t scratch_bytes, bool wmma, bool reuse, bool wide_gate) {
    if (rows == 0 || columns == 0 || tokens == 0 || (down && up != nullptr))
        return RUNTIME(ErrorInvalidValue);
    const auto* input = static_cast<const ExpertQ8Block*>(packed);
#if defined(__HIP__)
    if (kind == 13 && wmma && !up && tokens % 64 == 0 && rows % 16 == 0 && columns % 256 == 0) {
        matrix_dense_q8<13,8,4,ExpertQ8Block><<<dim3(rows / 16, 1, tokens / 64),256>>>(
            weights, input, output, rows, columns, uses, down);
        return hipGetLastError();
    }
    if (kind == 14 && wmma && !up && tokens % 64 == 0 && rows % 16 == 0 && columns % 256 == 0) {
        matrix_dense_q8<14,8,4,ExpertQ8Block><<<dim3(rows / 16, 1, tokens / 64),256>>>(
            weights, input, output, rows, columns, uses, down);
        return hipGetLastError();
    }
#endif
    auto launch = [&](auto kernel, dim3 grid) {
        kernel<<<grid, Threads>>>(weights, up, input, output, uses, rows, columns, tokens, down);
    };
#define LAUNCH(id, elements, bytes) \
    case id: \
        if (columns % elements != 0) return RUNTIME(ErrorInvalidValue); \
        dispatch_prefill_expert<id, elements, bytes>(weights, up, input, output, uses, rows, columns, tokens, down, scratch, scratch_bytes, launch, wmma, reuse, wide_gate); \
        break
    switch (kind) {
        Q8_EXPERT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

template <unsigned Kind, unsigned Elements, unsigned Bytes, typename Batch>
static void launch_expert_batch(Batch batch, unsigned count, const ExpertQ8Block* input,
                                float* output, unsigned rows, unsigned columns, bool down, bool wide_iq_gate) {
    const unsigned outputs = down ? BatchRows<Kind, false> : BatchRows<Kind, true>;
    const dim3 grid((rows - 1) / (outputs * Q8Waves) + 1, count);
#if defined(__HIP__)
    if constexpr (Kind == 19 || Kind == 16) {
        // Select the index width once per launch, outside the IQ inner loop.
        if (uint64_t(rows) * (columns / Elements) <= UINT32_MAX / Bytes) {
            if (down)
                batched_expert_q8<Kind, Elements, Bytes, false, Batch, true>
                    <<<grid, Threads>>>(batch, input, output, rows, columns);
            else if (wide_iq_gate)
                batched_expert_q8<Kind, Elements, Bytes, true, Batch, true, true>
                    <<<grid, Threads>>>(batch, input, output, rows, columns);
            else
                batched_expert_q8<Kind, Elements, Bytes, true, Batch, true>
                    <<<grid, Threads>>>(batch, input, output, rows, columns);
            return;
        }
    }
#endif
    if (down)
        batched_expert_q8<Kind, Elements, Bytes, false><<<grid, Threads>>>(batch, input, output, rows, columns);
    else
        batched_expert_q8<Kind, Elements, Bytes, true><<<grid, Threads>>>(batch, input, output, rows, columns);
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
static void launch_expert_pairs(const Q8ExpertPair* items, unsigned count, const ExpertQ8Block* input,
                                float* output, unsigned rows, unsigned columns, bool down, bool wide_iq_gate) {
    constexpr bool merge_iq1 = Kind == 19;
#if !defined(__HIP__)
    wide_iq_gate = true;
#endif
    if ((merge_iq1 && (down || wide_iq_gate)) || Kind == 16 || Kind == 17 || Kind == 18 || Kind == 22 || Kind == 29) {
        // Only adjacent pairs of the same expert can share the unpack. Preserve
        // the hidden row numbers and the per-token output slots chosen by Rust.
        Q8MergedBatch batch{};
        unsigned groups = 0;
        for (unsigned i = 0; i < count; ++i) {
            batch.first[groups++] = i;
            const auto& a = items[i];
            batch.pairs[i] = a;
            if (a.count != 2 || i + 1 == count) continue;
            const auto& b = items[i + 1];
            if (a.gate == b.gate && a.up == b.up && a.down == b.down && a.hidden_slot + 2 == b.hidden_slot) {
                batch.pairs[i].count += b.count;
                batch.pairs[++i] = b;
            }
        }
        if (groups < count) {
            launch_expert_batch<Kind, Elements, Bytes>(batch, groups, input, output, rows, columns, down, wide_iq_gate);
            return;
        }
    }
    Q8ExpertBatch batch{};
    for (unsigned i = 0; i < count; ++i) batch.pairs[i] = items[i];
#if !defined(__HIP__)
    if constexpr (Kind == 19) {
        if (!down && count <= 6 && rows == 2304 && columns == 5120 &&
            launch_iq1_short_gate(batch, count, input, output)) return;
    }
#endif
    launch_expert_batch<Kind, Elements, Bytes>(batch, count, input, output, rows, columns, down, wide_iq_gate);
}

extern "C" int ds_gpu_batched_expert_q8(unsigned kind, const void* pairs, unsigned count,
    const void* packed, float* output, unsigned rows, unsigned columns, bool down, bool wide_iq_gate) {
    if (rows == 0 || columns == 0 || count == 0 || count > MaxQ8Pairs)
        return RUNTIME(ErrorInvalidValue);
    const auto* items = static_cast<const Q8ExpertPair*>(pairs);
    const auto* input = static_cast<const ExpertQ8Block*>(packed);
#define LAUNCH(id, elements, bytes) \
    case id: \
        if (columns % elements != 0) return RUNTIME(ErrorInvalidValue); \
        launch_expert_pairs<id, elements, bytes>(items, count, input, output, rows, columns, down, wide_iq_gate); \
        break
    switch (kind) {
        Q8_EXPERT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}
#undef Q8_EXPERT_TYPES

__global__ void prefill_activation(float* gate, const float* up, const PrefillExpertUse* uses,
                                   unsigned width) {
    const unsigned feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature < width) {
        const auto i = uint64_t(blockIdx.y) * width + feature;
        gate[i] = expert_activation(gate[i], up[i], uses[blockIdx.y].scale);
    }
}

extern "C" int ds_gpu_prefill_activation(float* gate, const float* up, const PrefillExpertUse* uses,
    unsigned width, unsigned tokens) {
    if (width == 0 || tokens == 0) return RUNTIME(ErrorInvalidValue);
    const dim3 blocks((width - 1) / Threads + 1, tokens);
    prefill_activation<<<blocks, Threads>>>(gate, up, uses, width);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_prefill_gate_up(unsigned kind, const uint8_t* gate, const uint8_t* up,
    const float* input, float* hidden, const PrefillExpertUse* uses,
    unsigned rows, unsigned columns, unsigned tokens, bool tensor) {
    if (rows == 0 || columns == 0 || tokens == 0) return RUNTIME(ErrorInvalidValue);
    if (kind == 14 && columns % 256 == 0 && tokens <= 6) {
        switch (tokens) {
        case 1: shared_q6_gate<1><<<rows, Threads>>>(gate, up, input, hidden, uses, columns); break;
        case 2: shared_q6_gate<2><<<rows, Threads>>>(gate, up, input, hidden, uses, columns); break;
        case 3: shared_q6_gate<3><<<rows, Threads>>>(gate, up, input, hidden, uses, columns); break;
        case 4: shared_q6_gate<4><<<rows, Threads>>>(gate, up, input, hidden, uses, columns); break;
        case 5: shared_q6_gate<5><<<rows, Threads>>>(gate, up, input, hidden, uses, columns); break;
        case 6: shared_q6_gate<6><<<rows, Threads>>>(gate, up, input, hidden, uses, columns); break;
        }
        return RUNTIME(GetLastError)();
    }
#if defined(__HIP__)
    // Share the decoded weights across a short verification window while
    // keeping the single-position reduction order.
    if (kind == 13 && columns % 256 == 0 && tokens >= 2 && tokens <= 6) {
        if (tokens <= 4)
            shared_k_projection<4, 1, true><<<dim3(rows, 1), Threads>>>(gate, up, input, hidden, uses, columns, tokens);
        else
            shared_k_projection<6, 1, true><<<dim3(rows, 1), Threads>>>(gate, up, input, hidden, uses, columns, tokens);
        return RUNTIME(GetLastError)();
    }
#endif
#if !defined(__HIP__)
    if (tensor && kind == 14 && columns % 256 == 0 && rows % 64 == 0 && tokens >= 32) {
        shared_mma<true><<<dim3(rows / 64, (tokens + 31) / 32), Threads>>>(
            gate, up, input, hidden, uses, rows, columns, tokens);
        return cudaGetLastError();
    }
    if (kind == 14 && columns % 256 == 0 && tokens >= 16 && rows % 2 == 0) {
        shared_k_projection<16, 2, true, 14><<<dim3(rows / 2, (tokens + 15) / 16), Threads>>>(
            gate, up, input, hidden, uses, columns, tokens);
        return RUNTIME(GetLastError)();
    }
#endif
    if (kind == 13 && columns % 256 == 0 && tokens >= 8) {
#if !defined(__HIP__)
        if (tokens >= 20 && rows % 2 == 0) {
            shared_k_projection<20, 2, true><<<dim3(rows / 2, (tokens + 19) / 20), Threads>>>(
                gate, up, input, hidden, uses, columns, tokens);
            return RUNTIME(GetLastError)();
        }
#endif
        if (tokens >= 16)
            shared_k_projection<16, 1, true><<<dim3(rows, (tokens + 15) / 16), Threads>>>(gate, up, input, hidden, uses, columns, tokens);
        else
            shared_k_projection<4, 1, true><<<dim3(rows, (tokens + 3) / 4), Threads>>>(gate, up, input, hidden, uses, columns, tokens);
        return RUNTIME(GetLastError)();
    }
    const dim3 blocks(rows, tokens);
#define LAUNCH(id, elements, bytes) \
    case id: packed_prefill_gate_up<id, elements, bytes><<<blocks, Threads>>>(gate, up, input, hidden, uses, columns); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

#if !defined(__HIP__)
// Decode masks are in output-slot order, independent of expert grouping.
// Add positive zero for holes, just like reading the cleared buffer.
__global__ void sum_short_routes(float* output, const float* parts, unsigned width,
                                 unsigned routes, uint64_t active) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const unsigned first = blockIdx.y * routes;
    const auto* row = parts + first * width + i;
    active >>= first;
    float sum = (active & 1) ? row[0] : 0.f;
    for (unsigned rank = 1; rank < routes; ++rank)
        sum += (active & (1ull << rank)) ? row[rank * width] : 0.f;
    output[blockIdx.y * width + i] = sum;
}

extern "C" int ds_gpu_sum_short_routes(float* output, const float* parts, unsigned width,
                                        unsigned tokens, unsigned routes, uint64_t active) {
    if (!width || !tokens || !routes || uint64_t(tokens) * routes > 64)
        return cudaErrorInvalidValue;
    sum_short_routes<<<dim3((width - 1) / Threads + 1, tokens), Threads>>>(
        output, parts, width, routes, active);
    return cudaGetLastError();
}
#endif

template <bool ScaleOutput>
__global__ void sum_prefill_experts(float* output, const float* parts, const float* scales, unsigned width,
                                    unsigned contributions) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const auto* token = parts + uint64_t(blockIdx.y) * contributions * width;
    float sum = 0.0f;
    if constexpr (ScaleOutput) {
        const auto* weights = scales + uint64_t(blockIdx.y) * contributions;
        for (unsigned rank = 1; rank < contributions; ++rank)
            sum = __fmaf_rn(weights[rank], token[uint64_t(rank) * width + i], sum);
        sum += token[i];
    } else {
        sum = token[i];  // The shared expert is first, followed by the router order.
        for (unsigned rank = 1; rank < contributions; ++rank)
            sum += token[uint64_t(rank) * width + i];
    }
    output[uint64_t(blockIdx.y) * width + i] = sum;
}

extern "C" int ds_gpu_sum_prefill_experts(float* output, const float* parts, const float* scales, unsigned width,
    unsigned tokens, unsigned contributions) {
    if (width == 0 || tokens == 0 || contributions == 0) return RUNTIME(ErrorInvalidValue);
    const dim3 blocks((width - 1) / Threads + 1, tokens);
    if (scales != nullptr)
        sum_prefill_experts<true><<<blocks, Threads>>>(output, parts, scales, width, contributions);
    else
        sum_prefill_experts<false><<<blocks, Threads>>>(output, parts, nullptr, width, contributions);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_fused_expert_gate_up(unsigned kind, const uint8_t* gate, const uint8_t* up,
                                            const float* input, float* hidden, unsigned rows,
                                            unsigned columns, float scale) {
    if (rows == 0 || columns == 0) return RUNTIME(ErrorInvalidValue);
#define LAUNCH(id, elements, bytes) \
    case id: packed_gate_up<id, elements, bytes><<<rows, Threads>>>(gate, up, input, hidden, columns, scale); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_batched_expert_gate_up(unsigned kind, const ExpertBatchItem* items,
                                             unsigned count, const float* input, float* hidden,
                                             unsigned rows, unsigned columns) {
    if (count == 0 || count > MaxExpertBatch || rows == 0 || columns == 0)
        return RUNTIME(ErrorInvalidValue);
    ExpertBatch batch{};
    for (unsigned i = 0; i < count; ++i) batch.items[i] = items[i];
    const dim3 blocks(rows, count);
#define LAUNCH(id, elements, bytes) \
    case id: packed_expert_gate_up<id, elements, bytes><<<blocks, Threads>>>(batch, input, hidden, columns); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_batched_expert_down(unsigned kind, const ExpertBatchItem* items,
                                          unsigned count, const float* hidden, float* output,
                                          unsigned rows, unsigned columns, bool wave32) {
    if (count == 0 || count > MaxExpertBatch || rows == 0 || columns == 0)
        return RUNTIME(ErrorInvalidValue);
    ExpertBatch batch{};
    for (unsigned i = 0; i < count; ++i) batch.items[i] = items[i];
#if defined(__HIP__)
    if (wave32) {
        const dim3 blocks((rows - 1) / WavesPerBlock + 1, count);
#define LAUNCH_WAVE(id, elements, bytes) \
        case id: \
            if (columns % elements != 0) return hipErrorInvalidValue; \
            packed_expert_down_wave32<id, elements, bytes><<<blocks, Threads>>>(batch, hidden, output, rows, columns); \
            break
        switch (kind) {
            QUANT_TYPES(LAUNCH_WAVE);
            default: return RUNTIME(ErrorInvalidValue);
        }
#undef LAUNCH_WAVE
        return RUNTIME(GetLastError)();
    }
#else
    if (wave32) return RUNTIME(ErrorInvalidValue);
#endif
    const dim3 blocks(rows, count);
#define LAUNCH(id, elements, bytes) \
    case id: packed_expert_down<id, elements, bytes><<<blocks, Threads>>>(batch, hidden, output, columns); break
    switch (kind) {
        QUANT_TYPES(LAUNCH);
        default: return RUNTIME(ErrorInvalidValue);
    }
#undef LAUNCH
    return RUNTIME(GetLastError)();
}

__global__ void sum_routed_outputs(float* output, const float* routed, unsigned rows, unsigned experts) {
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = output[row];
    for (unsigned expert = 0; expert < experts; ++expert) {
        sum += routed[size_t(expert) * rows + row];
    }
    output[row] = sum;
}

extern "C" int ds_gpu_sum_routed_outputs(float* output, const float* routed,
                                         unsigned rows, unsigned experts) {
    if (rows == 0) return RUNTIME(ErrorInvalidValue);
    sum_routed_outputs<<<(rows - 1) / Threads + 1, Threads>>>(output, routed, rows, experts);
    return RUNTIME(GetLastError)();
}

struct RouterChoice {
    unsigned id;
    float logit;
};

extern "C" int ds_gpu_f32_matvec_batch(const uint8_t* weights, const float* input,
    float* output, unsigned columns, unsigned rows, unsigned tokens) {
    if (!columns || !rows || !tokens) return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    if (rows % 4 == 0 && tokens >= 32 && columns % Threads == 0 && uintptr_t(weights) % alignof(float) == 0) {
        const dim3 tiles(rows / 4, (tokens - 1) / 4 + 1);
        dense_projection_tile<4><<<tiles, Threads>>>(reinterpret_cast<const float*>(weights),
            input, output, columns, tokens);
        return hipGetLastError();
    }
#else
    if (rows % 8 == 0 && tokens >= 128 && columns % Threads == 0 && uintptr_t(weights) % alignof(float) == 0) {
        const dim3 tiles(rows / 8, (tokens - 1) / 8 + 1);
        dense_projection_tile<8><<<tiles, Threads>>>(reinterpret_cast<const float*>(weights),
            input, output, columns, tokens);
        return cudaGetLastError();
    }
#endif
    const dim3 blocks(rows, (tokens + 1) / 2);
    f32_matvec_batch<<<blocks, Threads>>>(weights, input, output, columns, tokens);
    return RUNTIME(GetLastError)();
}

constexpr unsigned RouterThreads = 512;
constexpr unsigned NoChoice = ~0u;

struct LogitChoice {
    float score;
    unsigned id;
};

struct LogitReduction {
    // Results are contiguous in the first workspace for a single readback.
    unsigned tokens[6];
    LogitChoice partial[Threads];
};

__device__ LogitChoice higher_logit(LogitChoice a, LogitChoice b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

// Each group chooses a winner in registers. Only the first group needs
// the block result. Scores are compared, never added or rounded here.
__device__ __forceinline__ LogitChoice wave_max(LogitChoice best) {
    for (unsigned offset = 16; offset; offset >>= 1) {
        best = higher_logit(best, {q8_xor(best.score, offset), q8_xor(best.id, offset)});
    }
    return best;
}

template <unsigned Count>
__device__ __forceinline__ LogitChoice block_max(LogitChoice choice) {
    static_assert(Count % 32 == 0 && Count <= 1024);
    __shared__ LogitChoice winners[Count / 32];
    const unsigned lane = threadIdx.x;
    const auto best = wave_max(choice);
    if (lane % 32 == 0) winners[lane / 32] = best;
    __syncthreads();
    if (lane < 32) {
        return wave_max(lane < Count / 32 ? winners[lane] : LogitChoice{-INFINITY, NoChoice});
    }
    return best;
}

template <bool AddBias>
__global__ void logit_partials(const float* logits, const float* bias,
                              LogitReduction* result, unsigned count) {
    const unsigned lane = threadIdx.x;
    logits += size_t(blockIdx.y) * count;
    LogitChoice best{-INFINITY, NoChoice};
    for (uint64_t index = blockIdx.x * Threads + lane; index < count; index += Threads * Threads) {
        const float score = AddBias ? logits[index] + bias[index] : logits[index];
        // A non-finite score outranks every finite score and invalidates the result.
        best = higher_logit(best, isfinite(score) ? LogitChoice{score, static_cast<unsigned>(index)}
                                                 : LogitChoice{INFINITY, NoChoice});
    }
    const auto winner = block_max<Threads>(best);
    if (lane == 0) result[blockIdx.y].partial[blockIdx.x] = winner;
}

#if defined(__HIP__)
// Combine Plasm's two-stage k_argmax_s1/s2 scan with 128-bit loads.
// Reduce four adjacent candidates privately before the wave reduction.
template<bool AddBias>
__global__ void vector_partials(const float4* logits, const float4* bias,
                                LogitReduction* result, unsigned count) {
    const unsigned lane = threadIdx.x;
    logits += size_t(blockIdx.y) * count;
    LogitChoice best{-INFINITY, NoChoice};
#pragma unroll 2
    for (unsigned i = blockIdx.x * Threads + lane; i < count; i += Threads * Threads) {
        const float4 x = logits[i];
        const float4 b = AddBias ? bias[i] : float4{};
        const float v[4] = {x.x + b.x, x.y + b.y, x.z + b.z, x.w + b.w};
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            best = higher_logit(best, isfinite(v[j]) ? LogitChoice{v[j], 4 * i + j}
                                                     : LogitChoice{INFINITY, NoChoice});
    }
    const auto winner = block_max<Threads>(best);
    if (!lane) result[blockIdx.y].partial[blockIdx.x] = winner;
}
#endif

__global__ void select_logit(LogitReduction* result) {
    const unsigned lane = threadIdx.x;
    const auto winner = block_max<Threads>(result[blockIdx.x].partial[lane]);
    if (lane == 0) result->tokens[blockIdx.x] = winner.id;
}

extern "C" size_t ds_gpu_greedy_workspace_bytes() {
    return sizeof(LogitReduction);
}

extern "C" int ds_gpu_greedy_pick(const float* logits, const float* bias, LogitReduction* result,
                                  unsigned count, unsigned batch) {
    if (!count || !batch || batch > 6 || (bias && batch != 1)) return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    if (count % 4 == 0 && (uintptr_t(logits) | uintptr_t(bias)) % 16 == 0) {
        const auto* x = reinterpret_cast<const float4*>(logits);
        const auto* b = reinterpret_cast<const float4*>(bias);
        if (bias) vector_partials<true><<<Threads, Threads>>>(x, b, result, count / 4);
        else vector_partials<false><<<dim3(Threads, batch), Threads>>>(x, nullptr, result, count / 4);
    } else
#endif
    if (bias != nullptr) {
        logit_partials<true><<<Threads, Threads>>>(logits, bias, result, count);
    } else {
        const dim3 grid(Threads, batch);
        logit_partials<false><<<grid, Threads>>>(logits, nullptr, result, count);
    }
    const auto status = RUNTIME(GetLastError)();
    if (status != RUNTIME(Success)) return status;
    select_logit<<<batch, Threads>>>(result);
    return RUNTIME(GetLastError)();
}

#if defined(__HIP__)
// Adapt Plasm's k_moe_router.asm score/id elimination to a single Wave32.
// Every lane holds 12 strided candidates for the 384-expert DeepSeek router.
template<bool Prompt, bool Chain = false>
__global__ void wave_router(const float* logits, const float* bias, RouterChoice* choices,
                            unsigned* counts = nullptr, float* ties = nullptr,
                            PrefillExpertUse* shared = nullptr, unsigned step = 1,
                            PairTarget target = {}) {
    if constexpr (Chain) await_row(target, blockIdx.x / step);
    constexpr unsigned count = 384, top = 6;
    const unsigned lane = threadIdx.x;
    logits += size_t(blockIdx.x) * count;
    choices += size_t(blockIdx.x) * top;
    float scores[12];
    bool invalid = false;
#pragma unroll
    for (unsigned i = 0; i < 12; ++i) {
        const unsigned id = lane + i * 32;
        const float x = logits[id];
        scores[i] = sqrtf(fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)))) + bias[id];
        invalid |= !isfinite(x) || !isfinite(scores[i]);
    }
    bool uncertain = __any(invalid);
    float previous = 0;
    unsigned selected = 0;
    for (unsigned rank = 0; rank <= top && !uncertain; ++rank) {
        float best = scores[0];
#pragma unroll
        for (unsigned i = 1; i < 12; ++i)
            best = fmaxf(best, scores[i]);
        for (unsigned d = 16; d; d >>= 1)
            best = fmaxf(best, q8_xor(best, d));
        const float scale = fmaxf(1.0f, fmaxf(fabsf(previous), fabsf(best)));
        uncertain = rank && previous - best <= 0x1p-18f * scale;
        previous = best;
        if (rank == top) break;
        unsigned id = NoChoice;
#pragma unroll
        for (unsigned i = 0; i < 12; ++i) {
            if (scores[i] == best && id == NoChoice) {
                id = lane + i * 32;
                scores[i] = -INFINITY;
            }
        }
        // Cross-lane ties defer immediately. A tie in the same lane is
        // found on the next pass, including the seventh score.
        const unsigned mask = __ballot(id != NoChoice);
        const unsigned winner = __shfl(id, __ffs(mask) - 1, 32);
        if (lane == rank) selected = winner;
        uncertain |= (mask & (mask - 1)) != 0;
    }
    if (!uncertain && lane < top) choices[lane] = {selected, logits[selected]};
    if constexpr (Prompt) {
        if (!lane) shared[blockIdx.x] = {blockIdx.x, blockIdx.x * (top + 1), 1.0f};
        if (uncertain) {
            unsigned slot = 0;
            if (!lane) {
                slot = atomicAdd(counts + count, 1u);
                choices[0] = {NoChoice, float(slot)};
            }
            slot = __shfl(slot, 0, 32);
            for (unsigned i = lane; i < count; i += 32)
                ties[size_t(slot) * count + i] = logits[i];
        } else if (lane < top) {
            atomicAdd(counts + selected, 1u);
        }
    } else if (uncertain && !lane) choices[0].id = NoChoice;
}
#endif

template<bool Prompt = false>
__global__ void router_topk(const float* logits, const float* bias, RouterChoice* choices,
                            unsigned count, unsigned top, unsigned* counts = nullptr,
                            float* ties = nullptr, PrefillExpertUse* shared = nullptr) {
    logits += size_t(blockIdx.x) * count;
    choices += size_t(blockIdx.x) * top;
    __shared__ unsigned selected;
    __shared__ float previous;
    __shared__ unsigned uncertain;
    const unsigned lane = threadIdx.x;
    if (lane == 0) uncertain = 0;
    __syncthreads();
    const float x = lane < count ? logits[lane] : 0.0f;
    const float ranked = lane < count ? sqrtf(fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)))) + bias[lane] : 0.0f;
    const bool valid = lane < count && isfinite(x) && isfinite(ranked);
    if (lane < count && !valid) atomicExch(&uncertain, 1u);
    bool available = valid;

    // Select one extra expert to verify the margin at the cutoff.
    for (unsigned rank = 0; rank <= top; ++rank) {
        const auto winner = block_max<RouterThreads>(
            available ? LogitChoice{ranked, lane} : LogitChoice{-INFINITY, NoChoice});
        if (lane == 0) {
            selected = winner.id;
            if (selected == NoChoice) {
                uncertain = 1;
            } else {
                const float value = winner.score;
                // Near ties are resolved by the reference CPU score and sort.
                if (rank != 0) {
                    const float scale = fmaxf(1.0f, fmaxf(fabsf(previous), fabsf(value)));
                    if (previous - value <= 0x1p-18f * scale) uncertain = 1;
                }
                previous = value;
                if (rank < top) choices[rank] = {selected, logits[selected]};
            }
        }
        __syncthreads();
        available = available && lane != selected;
    }
    if constexpr (Prompt) {
        // Each block owns one row. Pack near ties alongside the choices so
        // the host can resolve them with its reference math in one read.
        if (lane == 0) shared[blockIdx.x] = {blockIdx.x, blockIdx.x * (top + 1), 1.0f};
        if (uncertain) {
            if (lane == 0) {
                selected = atomicAdd(counts + count, 1u);
                choices[0] = {NoChoice, float(selected)};
            }
            __syncthreads();
            if (lane < count)
                ties[size_t(selected) * count + lane] = logits[lane];
        } else if (lane < top) {
            atomicAdd(counts + choices[lane].id, 1u);
        }
    } else if (lane == 0 && uncertain) choices[0].id = NoChoice;
}

// Layout in 32-bit words: choices, per-expert counts, tie count, tie logits.
extern "C" int ds_gpu_prompt_routes(const float* logits, const float* bias,
                                     RouterChoice* choices, PrefillExpertUse* shared,
                                     unsigned count, unsigned top, unsigned tokens) {
    if (count > RouterThreads || top == 0 || top >= count || !tokens)
        return RUNTIME(ErrorInvalidValue);
    auto* counts = reinterpret_cast<unsigned*>(choices + size_t(tokens) * top);
    auto* ties = reinterpret_cast<float*>(counts + count + 1);
    auto status = RUNTIME(MemsetAsync)(counts, 0, (count + 1) * sizeof(unsigned), 0);
    if (status != RUNTIME(Success)) return status;
#if defined(__HIP__)
    if (count == 384 && top == 6) {
        wave_router<true><<<tokens, 32>>>(logits, bias, choices, counts, ties, shared);
        return hipGetLastError();
    }
#endif
    router_topk<true><<<tokens, RouterThreads>>>(logits, bias, choices, count, top, counts,
                                               ties, shared);
    return RUNTIME(GetLastError)();
}

#if defined(__HIP__)
__global__ void publish_bf16(const uint8_t* w, const float* x, float* y, unsigned columns, unsigned* done) {
    const unsigned r = blockIdx.x, t = blockIdx.y;
    matvec_row<30,1,2,true>(w + r * columns * 2, x + t * columns,
                            y + t * gridDim.x + r, columns, false);
    publish_row(done, t);
}
__global__ void publish_f32(const uint8_t* weights, const float* input, float* output,
                            unsigned columns, unsigned tokens, unsigned* done) {
    unsigned first = blockIdx.y * 2, second = first + unsigned(first + 1 < tokens);
    unsigned r = blockIdx.x;
    matvec_pair_row<0,1,4>(weights + r * columns * 4, input + first * columns,
        input + second * columns, output + first * gridDim.x + r,
        output + second * gridDim.x + r, columns, first != second);
    publish_row(done, blockIdx.y);
}

extern "C" int ds_gpu_route_pair(AqlPair pair, const uint8_t* weights, const float* input,
    float* logits, const float* bias, RouterChoice* choices, bool bf16) {
    if (!pair.device) return hipErrorInvalidValue;
    if (bf16)
        publish_bf16<<<dim3(384, 2), Threads>>>(weights, input, logits, 5120, pair.device);
    else
        publish_f32<<<384, Threads>>>(weights, input, logits, 5120, 2, pair.device);
    return launch_consumer(pair, bf16 ? 2 : 1, 384, nullptr, wave_router<false, true>,
        dim3(2), 32, logits, bias, choices, (unsigned*)nullptr, (float*)nullptr,
        (PrefillExpertUse*)nullptr, bf16 ? 1u : 2u);
}
#endif

extern "C" int ds_gpu_router_topk_batch(const float* logits, const float* bias,
                                        RouterChoice* choices,
                                        unsigned count, unsigned top, unsigned tokens) {
    if (count > RouterThreads || top == 0 || top >= count || !tokens)
        return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    if (count == 384 && top == 6) {
        wave_router<false><<<tokens, 32>>>(logits, bias, choices);
        return hipGetLastError();
    }
#endif
    router_topk<false><<<tokens, RouterThreads>>>(logits, bias, choices, count, top);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_router_topk(const float* logits, const float* bias, RouterChoice* choices,
                                  unsigned count, unsigned top) {
    return ds_gpu_router_topk_batch(logits, bias, choices, count, top, 1);
}

// Sparse attention reads only selected rows, ordered by their original positions.

__global__ void gather_attention_rows(const __half* src, __half* keys, __half* values,
    AttentionSelection selection) {
    const unsigned i = blockIdx.x, j = threadIdx.x;
    const auto pair = reinterpret_cast<const __half2*>(src)[selection.rows[i] * 256 + j];
    reinterpret_cast<__half2*>(values)[i * 256 + j] = pair;
    if (keys) {
        keys[2*j * 512 + i] = __low2half(pair);
        keys[(2*j+1) * 512 + i] = __high2half(pair);
    }
}

extern "C" int ds_gpu_gather_attention_rows(const void* src, void* keys, void* values,
    const unsigned* indices, unsigned count) {
    if (!count || count > 512) return RUNTIME(ErrorInvalidValue);
    AttentionSelection selection{};
    for (unsigned i = 0; i < count; ++i) selection.rows[i] = indices ? indices[i] : i;
    gather_attention_rows<<<count, 256>>>(static_cast<const __half*>(src),
        static_cast<__half*>(keys), static_cast<__half*>(values), selection);
    return RUNTIME(GetLastError)();
}

// Each group of four lanes scores one 128-wide query head against a shared key.
#if defined(__HIP__)
__global__ void rectified_dot_scores(const float* keys, const float* query,
    const float* weights, float* scores, const unsigned* blocks, unsigned visible) {
    query += blockIdx.y * 4096;
    weights += blockIdx.y * 32;
    scores += blockIdx.y * gridDim.x;
    __shared__ float partial[128];
    unsigned t = threadIdx.x, h = t / 4;
    float sum = 0;
    for (unsigned j = t % 4; j < 32; j += 4) {
        float4 q = reinterpret_cast<const float4*>(query)[h * 32 + j];
        float4 k = reinterpret_cast<const float4*>(keys)[index_key(blockIdx.x, gridDim.x, blocks, visible) * 32 + j];
        sum += q.x*k.x + q.y*k.y + q.z*k.z + q.w*k.w;
    }
    partial[t] = sum;
    __syncthreads();
    if (t % 4 == 0) {
        float dot = (sum + partial[t+1]) + (partial[t+2] + partial[t+3]);
        partial[t] = fmaxf(0.f, dot) * weights[h];
    }
    __syncthreads();
    if (t == 0) {
        float score = 0;
        for (unsigned i = 0; i < 128; i += 4) score += partial[i];
        scores[blockIdx.x] = score;
    }
}

#endif

// Share each 128-wide query head across several keys. The XOR reductions
// preserve (lane0 + lane1) + (lane2 + lane3), then sum heads in order.
#if defined(__HIP__)
constexpr unsigned IndexBatch = 8;
#else
constexpr unsigned IndexBatch = 4;
#endif
__global__ void store_half(__half* dst, const float* src, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

extern "C" int ds_gpu_store_half(__half* dst, const float* src, unsigned n) {
    store_half<<<(n+255)/256,256>>>(dst,src,n);
    return RUNTIME(GetLastError)();
}

template<class T>
__global__ void batched_dot_scores(const T* keys, const float* query,
                                    const float* weights, float* scores, unsigned rows, const unsigned* blocks, unsigned visible) {
    query += blockIdx.y * 4096;
    weights += blockIdx.y * 32;
    scores += size_t(blockIdx.y) * rows;
    __shared__ float partial[IndexBatch][32];
    const unsigned t = threadIdx.x, h = t / 4;
    const unsigned first = blockIdx.x * IndexBatch;
    float sums[IndexBatch]{};
    for (unsigned j = t % 4; j < 32; j += 4) {
        float4 q = reinterpret_cast<const float4*>(query)[h * 32 + j];
#pragma unroll
        for (unsigned i = 0; i < IndexBatch; ++i) {
            // Keep all lanes participating in shuffles on the final partial block.
            const unsigned row = index_key(min(first + i, rows - 1), rows, blocks, visible);
            const T* p = keys + row * 128 + j * 4;
            float4 k = make_float4(float(p[0]),float(p[1]),float(p[2]),float(p[3]));
            sums[i] += q.x*k.x + q.y*k.y + q.z*k.z + q.w*k.w;
        }
    }
#pragma unroll
    for (unsigned i = 0; i < IndexBatch; ++i) {
        float dot = sums[i];
        dot += q8_xor(dot, 1);
        dot += q8_xor(dot, 2);
        if (t % 4 == 0) partial[i][h] = fmaxf(0.f, dot) * weights[h];
    }
    __syncthreads();
    if (t < IndexBatch && first + t < rows) {
        float score = 0;
        for (unsigned i = 0; i < 32; i++) score += partial[t][i];
        scores[first + t] = score;
    }
}

#if defined(__HIP__)
// Keep a key in four lanes while walking all 32 heads in order. Each
// group reads the same query, and writes just one score without LDS.
__global__ void score_long_index(const float* keys, const float* query,
                                 const float* weights, float* scores, unsigned rows,
                                 const unsigned* blocks, unsigned visible) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = t / 4, lane = t % 4;
    if (row >= rows) return;
    const unsigned index = index_key(row, rows, blocks, visible);
    const auto* src = reinterpret_cast<const float4*>(keys) + index * 32 + lane;
    const auto* q = reinterpret_cast<const float4*>(query) + blockIdx.y * 1024 + lane;
    float4 key[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) key[i] = src[4 * i];
    float score = 0;
#pragma unroll 4
    for (unsigned h = 0; h < 32; ++h) {
        float dot = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float4 a = q[h * 32 + i * 4], b = key[i];
            dot += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        dot += attention_xor<true>(dot, 1);
        dot += attention_xor<true>(dot, 2);
        // The original kernel rounds the weighted head before storing
        // it to shared memory. Do not fuse that product into the sum.
        {
#pragma clang fp contract(off)
            score += fmaxf(0.f, dot) * weights[blockIdx.y * 32 + h];
        }
    }
    if (!lane) scores[blockIdx.y * rows + row] = score;
}
#endif

// One wave per index head. The final 64 features use the same rotary
// pairs as full attention, with separately rounded multiplies.
template<class Phases>
__global__ void rotate_index_queries(float2* queries, Phases phases) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned head = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned offset = (blockIdx.y * 32 + head) * 64 + 32 + lane;
#if defined(__HIP__)
    // HIP can contract even the round-to-nearest intrinsics in the
    // attention helper. Match the host's two separately rounded products.
    {
#pragma clang fp contract(off)
        const float2 pair = queries[offset];
        const float sine = phases[blockIdx.y].val[2 * lane];
        const float cosine = phases[blockIdx.y].val[2 * lane + 1];
        queries[offset] = make_float2(pair.x * cosine - pair.y * sine,
                                      pair.x * sine + pair.y * cosine);
    }
#else
    queries[offset] = rotate_attention_pair(queries[offset], phases[blockIdx.y],
                                           AttentionWidth - AttentionRotaryWidth + 2 * lane);
#endif
}

#if defined(__HIP__)
struct ShortIndexPhases {
    RotaryPairs data[6];
    __device__ const RotaryPairs& operator[](unsigned i) const { return data[i]; }
};

// Pass the original FP32 pairs with the launch. No separate blocking upload.
extern "C" int ds_gpu_rotate_short_index(float* queries, const float* host, unsigned n) {
    if (!n || n > 6) return hipErrorInvalidValue;
    ShortIndexPhases phases{};
    std::memcpy(phases.data, host, n * sizeof(RotaryPairs));
    rotate_index_queries<<<dim3(8, n), 128>>>(reinterpret_cast<float2*>(queries), phases);
    return hipGetLastError();
}

#include "index-window.h"
#endif

extern "C" int ds_gpu_rotate_index_queries(float* queries, const float* phases, unsigned n) {
    if (!n || n > 65535) return RUNTIME(ErrorInvalidValue);
    rotate_index_queries<<<dim3(8, n), 128>>>(reinterpret_cast<float2*>(queries),
                                               reinterpret_cast<const RotaryPairs*>(phases));
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_index_scores(const float*,const float*,const float*,float*,unsigned,unsigned,bool,bool,const unsigned*,unsigned);

extern "C" int ds_gpu_rectified_dot_scores(const float* keys, const float* query,
    const float* weights, float* scores, unsigned rows, bool half_keys, bool matrix, const unsigned* map, unsigned visible) {
    if (half_keys || matrix) return ds_gpu_index_scores(keys,query,weights,scores,rows,1,half_keys,matrix,map,visible);
    if (!rows) return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    rectified_dot_scores<<<rows, 128>>>(keys, query, weights, scores, map, visible);
#else
    const unsigned blocks = (rows - 1) / IndexBatch + 1;
    batched_dot_scores<<<blocks, 128>>>(keys, query, weights, scores, rows, map, visible);
#endif
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_start_embedding_streams(const float* hidden, float* streams,
    float* coefficients, unsigned width, unsigned rows) {
    if (width < ResidualStreams || !rows || rows > 65535) return RUNTIME(ErrorInvalidValue);
    const dim3 grid((width + ResidualThreads - 1) / ResidualThreads, rows);
    start_embedding_streams<<<grid, ResidualThreads>>>(hidden, streams, coefficients, width);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_ordered_mix(const float* streams, const float* previous,
    const float* scores, float* hidden, float* stats, unsigned width, unsigned rows) {
    if (!rows || !width || width % 1024) return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    ordered_mix_input<<<(rows + 31) / 32, 32>>>(streams, previous, scores, hidden, stats, width, rows);
#else
    ordered_mix_input<<<rows, ResidualThreads>>>(streams, previous, scores, hidden, stats, width, rows);
#endif
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_apply_ordered_mix(float* hidden, const float* norm, const float* mix,
    float* coefficients, unsigned width, unsigned rows) {
    if (!rows || !width) return RUNTIME(ErrorInvalidValue);
    const dim3 grid((width + ResidualThreads - 1) / ResidualThreads, rows);
    apply_ordered_mix<<<grid, ResidualThreads>>>(hidden, norm, mix, coefficients, width);
    return RUNTIME(GetLastError)();
}

// Same grid and reduction as launch_matvec for each individual query.
extern "C" int ds_gpu_index_projection(unsigned kind, const uint8_t* weights, const float* input,
    float* output, unsigned rows, unsigned columns, unsigned batch) {
    if (!rows || !columns || !batch || batch > 65535) return RUNTIME(ErrorInvalidValue);
    const dim3 grid(rows, batch);
    if (kind == 30)
        return ds_gpu_batched_bf16_matvec(weights, input, output, rows, columns, batch);

    if (kind == 13 && rows == 1280 && columns == 5120) {
        const dim3 tiles(rows / 4, (batch + 3) / 4);
        dense_projection_tile<4, 13><<<tiles, Threads>>>(weights, input, output, columns, batch);
        return RUNTIME(GetLastError)();
    }
    // Share each decoded weight across up to eight low-rank queries. Preserve
    // the original FP32 activations and each output's reduction order.
    if (rows == 1280 && columns == 5120 && batch >= 2 && (kind == 8 || kind == 14)) {
        if (batch >= 16 || batch == 8) {
            const dim3 tiles(rows / 4, (batch + 7) / 8);
            if (kind == 8)
                dense_projection_tile<8, 8, 4><<<tiles, Threads>>>(weights, input, output, columns, batch);
            else
                dense_projection_tile<8, 14, 4><<<tiles, Threads>>>(weights, input, output, columns, batch);
            return RUNTIME(GetLastError)();
        }
        const dim3 tiles(rows / 4, (batch + 3) / 4);
        if (kind == 8)
            dense_projection_tile<4, 8><<<tiles, Threads>>>(weights, input, output, columns, batch);
        else
            dense_projection_tile<4, 14><<<tiles, Threads>>>(weights, input, output, columns, batch);
        return RUNTIME(GetLastError)();
    }

    if (kind == 8 && columns % 32 == 0)
        packed_matvec<8, 32, 34, false, false, true><<<grid, Threads>>>(weights, input, output, columns, false);
    else if (kind == 14 && columns % 256 == 0)
        packed_matvec<14, 256, 210, false, false, true><<<grid, Threads>>>(weights, input, output, columns, false);
    else return RUNTIME(ErrorInvalidValue);
    return RUNTIME(GetLastError)();
}

extern "C" int ds_gpu_index_scores(const float* keys, const float* q, const float* w,
    float* output, unsigned rows, unsigned batch, bool half_keys, bool matrix, const unsigned* map, unsigned visible) {
    if (!rows || !batch || batch > 65535) return RUNTIME(ErrorInvalidValue);
#if defined(__HIP__)
    if (!half_keys && !matrix && rows >= 4096 && batch >= 8) {
        score_long_index<<<dim3((rows + 31) / 32, batch), 128>>>(
            keys, q, w, output, rows, map, visible);
        return hipGetLastError();
    }
#endif
    const dim3 grid((rows - 1) / IndexBatch + 1, batch);
    auto launch = [&](auto* ptr) {
#if defined(__HIP__)
        if (matrix) {
            matrix_index<<<dim3((rows+15)/16,batch),64>>>(ptr,q,w,output,rows,map,visible);
            return;
        }
#else
        if (matrix && batch >= 8) {
            prefill_index<<<dim3((rows+63)/64,batch),128>>>(ptr,q,w,output,rows,map,visible);
            return;
        }
#endif
        batched_dot_scores<<<grid, 128>>>(ptr, q, w, output, rows, map, visible);
    };
    if (half_keys) launch(reinterpret_cast<const __half*>(keys));
    else launch(keys);
    return RUNTIME(GetLastError)();
}

#if defined(__HIP__)
extern "C" int ds_gpu_expert_half(unsigned kind, const uint8_t* weights, _Float16* temp,
    const float* x, float* out, const PrefillExpertUse* uses,
    unsigned rows, unsigned cols, unsigned tokens, bool down) {
    if(!rows || rows%64 || !cols || cols%256 || !tokens) return hipErrorInvalidValue;
    unsigned n=rows*cols;
#define EXPAND(id, elements, bytes) \
    case id: expand_half_matrix<id,elements,bytes><<<n/256,256>>>(weights,temp,n); break
    switch(kind){
        EXPAND(16,256,66); EXPAND(17,256,74); EXPAND(18,256,98);
        EXPAND(19,256,50); EXPAND(22,256,82); EXPAND(29,256,56);
        default: return hipErrorInvalidValue;
    }
#undef EXPAND
    auto status=hipGetLastError();
    if(status!=hipSuccess) return status;
    expert_half_gemm<<<dim3(rows/64,(tokens+15)/16),128>>>(x,temp,out,uses,rows,cols,tokens,down);
    return hipGetLastError();
}
#endif

#if defined(__HIP__)
// Inputs and slot destinations are fixed before submission. Only the
// intermediate activation belongs to the side stream.
extern "C" int ds_gpu_shared_window(void* stream, void* ready, void* done,
    const uint8_t* gate, const uint8_t* up, const uint8_t* down, const void* input,
    float* tmp, float* out, const PrefillExpertUse* uses, unsigned width, unsigned dim,
    unsigned n, unsigned kind) {
    if (n < 2 || n > 4 || !width || !dim || (kind != 8 && kind != 13))
        return hipErrorInvalidValue;
    auto s = static_cast<hipStream_t>(stream);
    auto status = hipStreamWaitEvent(s, static_cast<hipEvent_t>(ready), 0);
    if (status != hipSuccess) return status;
    if (kind == 8) {
        auto run = [&](bool is_down, const uint8_t* a, const uint8_t* b,
                       const ExpertQ8Block* x, float* y, unsigned r, unsigned c) {
            auto submit = [&](auto kernel, dim3 grid) {
                kernel<<<grid, Threads, 0, s>>>(a, b, x, y, uses, r, c, n, is_down);
            };
            dispatch_prefill_expert<8, 32, 34>(a, b, x, y, uses, r, c, n, is_down, nullptr, 0, submit);
            return hipGetLastError();
        };
        status = run(false, gate, up, static_cast<const ExpertQ8Block*>(input), tmp, width, dim);
        if (status != hipSuccess) return status;
        auto* hidden = reinterpret_cast<ExpertQ8Block*>(tmp + 4 * width);
        const unsigned blocks = width / Q8Width;
        quantize_expert_q8<true><<<dim3((blocks - 1) / Q8Waves + 1, n), Threads, 0, s>>>(tmp, hidden, blocks);
        status = hipGetLastError();
        if (status != hipSuccess) return status;
        status = run(true, down, nullptr, hidden, out, dim, width);
    } else {
        shared_k_projection<4, 1, true><<<width, Threads, 0, s>>>(gate, up, static_cast<const float*>(input),
            tmp, uses, dim, n);
        status = hipGetLastError();
        if (status != hipSuccess) return status;
        const dim3 grid((dim - 1) / WavesPerBlock + 1, (n + 1) / 2);
        packed_prefill_down_wave32<13, 256, 176><<<grid, Threads, 0, s>>>(
            down, tmp, out, uses, dim, width, n);
        status = hipGetLastError();
    }
    if (status != hipSuccess) return status;
    return hipEventRecord(static_cast<hipEvent_t>(done), s);
}
#endif
