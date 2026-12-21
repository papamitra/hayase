#if defined(__HIP__)
// One wave evaluates 32 heads against 32 selected keys. Retain the low
// part of each rotated query, and keep the original 16-key softmax tiles.
__global__ void score_matrix(float* out, const float* query, const __half2* raw, const __half2* extra,
                             unsigned heads, float scale, TileQueries batch) {
    const unsigned tid = threadIdx.x, lane = tid % 32, col = lane % 16, side = lane / 16;
    const unsigned qi = blockIdx.z, tile = 2 * (blockIdx.y * 4 + tid / 32), head = blockIdx.x * 32 + col;
    const auto& p = batch.row[qi];
    const auto* q = reinterpret_cast<const float2*>(query) + (qi * heads + head) * AttentionPairs;
    const __half2* keys[2];
#pragma unroll
    for (unsigned j = 0; j < 2; j++) {
        const unsigned i = (tile + j) * 16 + col;
        keys[j] = i < p.rows ? raw + (p.start + i) * AttentionPairs
                             : extra + p.slots.rows[i - p.rows] * AttentionPairs;
    }
    Float8 acc[2][2]{};
#pragma unroll 4
    for (unsigned k = side * 4; k < AttentionPairs; k += 8) {
        Half8 a[2];
#pragma unroll
        for (unsigned j = 0; j < 2; j++)
            __builtin_memcpy(&a[j], keys[j] + k, 16);
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            Half8 b, lo;
#pragma unroll
            for (unsigned i = 0; i < 4; i++) {
                const auto x =
                    rotate_attention_pair(q[h * 16 * AttentionPairs + k + i], p.forward, 2 * (k + i));
                b[i * 2] = x.x;
                b[i * 2 + 1] = x.y;
                lo[i * 2] = x.x - float(b[i * 2]);
                lo[i * 2 + 1] = x.y - float(b[i * 2 + 1]);
            }
#pragma unroll
            for (unsigned j = 0; j < 2; j++) {
                acc[h][j] = mma16(a[j], b, acc[h][j]);
                acc[h][j] = mma16(a[j], lo, acc[h][j]);
            }
        }
    }
#pragma unroll
    for (unsigned h = 0; h < 2; h++)
        for (unsigned j = 0; j < 2; j++) {
            auto* dst = out + ((qi * heads + head + 16 * h) * FullTiles + tile + j) * WeightStride;
            float m = -INFINITY;
#pragma unroll
            for (unsigned i = 0; i < 8; i++)
                m = fmaxf(m, acc[h][j][i] * scale);
            m = fmaxf(m, attention_xor<true>(m, 16));
            float sum = 0;
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                const float v = expf(acc[h][j][i] * scale - m);
                dst[2 + side * 8 + i] = v;
                sum += v;
            }
            sum += attention_xor<true>(sum, 16);
            if (!side) {
                dst[0] = m;
                dst[1] = sum;
            }
        }
}
#endif
