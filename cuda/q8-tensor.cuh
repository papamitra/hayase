#pragma once

namespace {
// GGUF Q8_0 keeps the half scale and 32 signed codes together. Rows are
// 2-byte aligned, so assemble the 4-byte MMA operands from two halfwords.
struct Q8RowBlock {
    __half scale;
    uint16_t words[16];

    __device__ uint32_t codes(unsigned i) const {
        return words[2*i] | (uint32_t(words[2*i + 1]) << 16);
    }
};
static_assert(sizeof(Q8RowBlock) == 34);

// A warp accumulates 16 output rows for Tiles groups of 8 tokens. Apply
// both scales after each 32-code integer dot, before the next GGUF block.
template <unsigned Tiles>
__global__ void tensor_projection(const Q8RowBlock* weights, const DenseQ8Block* input,
    float* output, unsigned rows, unsigned blocks, unsigned tokens) {
    const unsigned lane = threadIdx.x % 32, t = lane % 4;
    const unsigned row = 16 * (blockIdx.x * Q8Waves + threadIdx.x / 32) + lane / 4;
    const unsigned group = blockIdx.z;
    const unsigned stride = gridDim.z;
    weights += uint64_t(group * rows + row) * blocks;
    input += group * blocks;
    output += group * rows + row;
    float sums[Tiles][4]{};
    for (unsigned i = 0; i < blocks; ++i) {
        const auto& low = weights[i];
        const auto& high = weights[8 * blocks + i];
        const unsigned a0 = low.codes(t), a1 = high.codes(t);
        const unsigned a2 = low.codes(t + 4), a3 = high.codes(t + 4);
        const float lo = __half2float(low.scale), hi = __half2float(high.scale);
#pragma unroll
        for (unsigned j = 0; j < Tiles; ++j) {
            const unsigned first = (blockIdx.y * Tiles + j) * 8;
            const auto at = [&](unsigned col) -> const DenseQ8Block& {
                return input[min(first + col, tokens - 1) * stride * blocks + i];
            };
            const auto& x = at(lane / 4);
            int dot[4];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                         : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x.values[t]), "r"(x.values[t+4]));
            const float left = __half2float(at(2*t).scale), right = __half2float(at(2*t+1).scale);
            sums[j][0] = fmaf(float(dot[0]), lo * left, sums[j][0]);
            sums[j][1] = fmaf(float(dot[1]), lo * right, sums[j][1]);
            sums[j][2] = fmaf(float(dot[2]), hi * left, sums[j][2]);
            sums[j][3] = fmaf(float(dot[3]), hi * right, sums[j][3]);
        }
    }
#pragma unroll
    for (unsigned j = 0; j < Tiles; ++j) {
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned token = (blockIdx.y * Tiles + j) * 8 + 2*t + i;
            if (token < tokens) {
                const auto index = token * stride * rows;
                output[index] = sums[j][i];
                output[index + 8] = sums[j][i + 2];
            }
        }
    }
}
} // namespace

extern "C" int ds_gpu_tensor_q8(const void* weights, const void* packed, float* output,
    unsigned rows, unsigned columns, unsigned groups, unsigned tokens) {
    constexpr unsigned tile_rows = 16 * Q8Waves;
    if (!rows || rows % tile_rows || !columns || columns % 32 || !groups || !tokens)
        return cudaErrorInvalidValue;
    const auto* w = static_cast<const Q8RowBlock*>(weights);
    const auto* x = static_cast<const DenseQ8Block*>(packed);
    const dim3 grid(rows / tile_rows, (tokens - 1) / 64 + 1, groups);
    if (tokens <= 8)
        tensor_projection<1><<<grid, Threads>>>(w, x, output, rows, columns / 32, tokens);
    else if (tokens <= 16)
        tensor_projection<2><<<grid, Threads>>>(w, x, output, rows, columns / 32, tokens);
    else if (tokens <= 32)
        tensor_projection<4><<<grid, Threads>>>(w, x, output, rows, columns / 32, tokens);
    else
        tensor_projection<8><<<grid, Threads>>>(w, x, output, rows, columns / 32, tokens);
    return cudaGetLastError();
}
