#pragma once

namespace {
// One warp per output row. Keep the lane assignment, FMA order and XOR
// reduction of grouped_dense_q8 while reusing each chunk across positions.
template <unsigned Kind, unsigned Elements, unsigned Bytes, unsigned Tokens>
__global__ void window_projection(const uint8_t* weights, const DenseQ8Block* input,
                                  float* output, unsigned rows, unsigned columns) {
    const unsigned row = blockIdx.x * Q8Waves + threadIdx.x / Q8Width;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % Q8Width;
    const auto index = uint64_t(blockIdx.y) * rows + row;
    const auto* w = weights + index * (columns / Elements) * Bytes;
    const auto stride = uint64_t(gridDim.y) * (columns / Q8Width);
    input += uint64_t(blockIdx.y) * (columns / Q8Width);
    float sums[Tokens]{};
    for (unsigned col = lane * 8; col < columns; col += Q8Width * 8) {
        const auto* block = w + (col / Elements) * Bytes;
        const auto chunk = dense_q8_weight_chunk<Kind, Elements>(block, col);
#pragma unroll
        for (unsigned t = 0; t < Tokens; ++t) {
            const auto& x = input[t * stride + col / Q8Width];
            sums[t] = chunk.accumulate(x, (col % Q8Width) / 4, sums[t]);
        }
    }
    for (unsigned distance = Q8Width / 2; distance; distance /= 2) {
#pragma unroll
        for (unsigned t = 0; t < Tokens; ++t) sums[t] += q8_xor(sums[t], distance);
    }
    if (lane == 0) {
#pragma unroll
        for (unsigned t = 0; t < Tokens; ++t) output[uint64_t(t) * gridDim.y * rows + index] = sums[t];
    }
}

template <unsigned Kind, unsigned Elements, unsigned Bytes>
int launch_window(const uint8_t* w, const DenseQ8Block* x, float* y, unsigned rows,
                  unsigned columns, unsigned groups, unsigned tokens) {
    const dim3 grid((rows - 1) / Q8Waves + 1, groups);
    // Reuse the short specializations for incomplete 32-position windows.
    if (tokens > 16 && tokens < 32) {
        window_projection<Kind, Elements, Bytes, 16><<<grid, Threads>>>(w, x, y, rows, columns);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        x += 16 * groups * (columns / Q8Width);
        y += 16 * groups * rows;
        tokens -= 16;
    }
#define WINDOW(n) case n: window_projection<Kind, Elements, Bytes, n><<<grid, Threads>>>(w, x, y, rows, columns); break
    switch (tokens) {
        WINDOW(1);
        WINDOW(2);
        WINDOW(3);
        WINDOW(4);
        WINDOW(5);
        WINDOW(6);
        WINDOW(7);
        WINDOW(8);
        WINDOW(9);
        WINDOW(10);
        WINDOW(11);
        WINDOW(12);
        WINDOW(13);
        WINDOW(14);
        WINDOW(15);
        WINDOW(16);
        WINDOW(32);
        default: return cudaErrorInvalidValue;
    }
#undef WINDOW
    return cudaGetLastError();
}
} // namespace

extern "C" int ds_gpu_window_q8(unsigned kind, const uint8_t* weights, const void* packed, float* output,
                                unsigned rows, unsigned columns, unsigned groups, unsigned tokens) {
    if (!rows || !columns || !groups) return cudaErrorInvalidValue;
    const auto* x = static_cast<const DenseQ8Block*>(packed);
    if (kind == 8 && columns % 32 == 0)
        return launch_window<8, 32, 34>(weights, x, output, rows, columns, groups, tokens);
    if (kind == 14 && columns % 256 == 0)
        return launch_window<14, 256, 210>(weights, x, output, rows, columns, groups, tokens);
    return cudaErrorInvalidValue;
}
