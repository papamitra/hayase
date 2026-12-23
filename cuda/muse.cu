#include <type_traits>
#include <cublas_v2.h>
// Meta Muse-Glimmer 1.5 30B NVFP4 text decoder. Layout and operation order:
// https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace muse {
constexpr int D=6656, F=19968, A=4096, V=202048;
// Preserve the lowest ID on ties. Promote a non-finite score to a sentinel
// so the host rejects the step just as it does in the reference path.
struct Best {float value; unsigned id;};
__device__ Best better(Best a, Best b) {
    return b.value>a.value || (b.value==a.value && b.id<a.id) ? b : a;
}
__device__ Best max_block(Best v){
    __shared__ Best shared[8];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(int i=16;i;i>>=1)
        v=better(v,{__shfl_down_sync(~0u,v.value,i),__shfl_down_sync(~0u,v.id,i)});
    if(lane==0)shared[warp]=v;
    __syncthreads();
    if(warp==0){
        v=lane<8?shared[lane]:Best{-CUDART_INF_F,V};
        for(int i=16;i;i>>=1)
            v=better(v,{__shfl_down_sync(~0u,v.value,i),__shfl_down_sync(~0u,v.id,i)});
    }
    return v;
}
constexpr int Groups=(V+255)/256;
__global__ void best_chunk(const float* logits,Best* partial){
    unsigned i=blockIdx.x*256+threadIdx.x;
    Best v={-CUDART_INF_F,V};
    if(i<V){
        float s=20*tanhf(logits[blockIdx.y*V+i]*0.19611613513818404f/20);
        v=isfinite(s)?Best{s,i}:Best{CUDART_INF_F,V};
    }
    v=max_block(v);
    if(threadIdx.x==0)partial[blockIdx.y*Groups+blockIdx.x]=v;
}
__global__ void best_token(const Best* partial,unsigned* ids){
    Best v={-CUDART_INF_F,V};
    for(int i=threadIdx.x;i<Groups;i+=256)v=better(v,partial[blockIdx.x*Groups+i]);
    v=max_block(v);
    if(threadIdx.x==0)ids[blockIdx.x]=v.id;
}

constexpr int Batch = 16, Prompt = 128, Window = 2048, Wide = 1024, Ring = Window + Wide - 1;
struct Matrix {const unsigned long long* w; const __nv_fp8_e4m3* scales; const float* global;};
struct Layer {
    Matrix q,k,v,gate,out,up,mul,down;
    const __nv_bfloat16 *in,*post,*pre,*end;
    float *kv;
    const float *edit;
};
struct alignas(16) Temp {
    float x[D], norm[D], q[A], gate[A], mix[A], tmp[D], up[F], mul[F], kv[512];
};
// Eight adjacent output rows share an input tile. Keep each warp's 32
// FP4 blocks contiguous within the tile, without changing their lane order.
__device__ unsigned tile_index(unsigned row, unsigned i, unsigned blocks) {
    return (row & ~7u) * blocks + (i / 32) * 256 + (row % 8) * 32 + i % 32;
}

// Each CTA owns eight of the 32 lanes in every tile of its row group.
// Both layouts preserve lane ID, so disjoint CTAs can permute in place.
__global__ void tile_rows(unsigned long long *w, __nv_fp8_e4m3 *scales, unsigned blocks) {
    extern __shared__ unsigned long long data[];
    unsigned size = 2 * blocks;
    auto scale = reinterpret_cast<unsigned char *>(data + size);
    unsigned base = blockIdx.x * 8 * blocks + blockIdx.y * 8;
    auto bytes = reinterpret_cast<unsigned char *>(scales);
    for (unsigned j = threadIdx.x; j < size; j += blockDim.x) {
        unsigned src = base + (j / 8) * 32 + j % 8;
        data[j] = w[src];
        scale[j] = bytes[src];
    }
    __syncthreads();
    for (unsigned j = threadIdx.x; j < size; j += blockDim.x) {
        unsigned i = (j / 8) * 32;
        unsigned dst = base + tile_index(i / blocks, i % blocks + j % 8, blocks);
        w[dst] = data[j];
        bytes[dst] = scale[j];
    }
}
extern "C" int muse_tile(void *w, void *scale, unsigned rows, unsigned cols) {
    if (rows % 8 || !rows || cols % 512 || !cols || cols > 5 * D)
        return cudaErrorInvalidValue;
    const unsigned blocks = cols / 16;
    tile_rows<<<dim3(rows / 8, 4), 256, 18 * blocks>>>(
        static_cast<unsigned long long *>(w), static_cast<__nv_fp8_e4m3 *>(scale), blocks);
    return cudaGetLastError();
}
// Q8_0 uses no global multiplier. Each pair of 16-element tiles
// shares the original FP16 scale. Keep signed codes intact for decode.
__global__ void tile_q8(const unsigned short *raw, unsigned short *w, half *scales, unsigned blocks, bool rope) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned row = i / blocks;
    if (rope) row = (row & ~127u) + (row % 128) / 2 + (row % 2) * 64;
    unsigned b = tile_index(row, i % blocks, blocks);
    auto p = raw + (i / 2) * 17;
    if (!(i & 1)) scales[b / 2] = __ushort_as_half(*p);
#pragma unroll
    for (int j = 0; j < 8; j++)
        w[b * 8 + j] = p[1 + 8 * (i & 1) + j];
}
extern "C" int muse_q8_tile(const unsigned short *raw, unsigned short *w, half *scales,
                             unsigned rows, unsigned cols, unsigned rope) {
    if ((rope && rows % 128) || !rows || rows % 8 || !cols || cols % 512) return cudaErrorInvalidValue;
    tile_q8<<<rows * cols / 4096, 256>>>(raw, w, scales, cols / 16, rope);
    return cudaGetLastError();
}
__device__ float q8_scale(Matrix m, unsigned b) {
    return __half2float(reinterpret_cast<const half *>(m.scales)[b / 2]);
}
__device__ float fp4(unsigned code) {
    constexpr float values[]={0,.5f,1,1.5f,2,3,4,6};
    return (code&8?-1.f:1.f)*values[code&7];
}
__device__ float sum(float v) {
    for(int s=16;s;s>>=1)v+=__shfl_down_sync(0xffffffff,v,s);
    return __shfl_sync(0xffffffff,v,0);
}
__global__ void embed(Matrix m,unsigned id,float* x,const unsigned* source=nullptr) {
    if(source)id=source[0];
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(i>=D)return;
    unsigned b=tile_index(id, i/16, D/16);
    if (!m.global) {
        x[i] = reinterpret_cast<const signed char *>(m.w)[16 * b + i % 16] * q8_scale(m, b);
        return;
    }
    x[i]=fp4(m.w[b]>>(4*(i%16)))*float(m.scales[b])*m.global[0];
}
// Put adjacent lanes' float4 loads next to each other for each FP4 quartet.
template<int B>
__global__ void pack_inputs(const float* x, float* out) {
    constexpr int stride=sizeof(Temp)/sizeof(float);
    const unsigned i=threadIdx.x, r=blockIdx.y;
    reinterpret_cast<float4*>(out)[blockIdx.x*128*B+((i%4)*B+r)*32+i/4] =
        reinterpret_cast<const float4*>(x+r*stride)[blockIdx.x*128+i];
}
// As in the Mistral 5 Nano projection, reduce 32 independent dot products
// over the same warp. Lane i receives result i without reordering its sums.
template <int Span = 16> __device__ __forceinline__ float fold(float (&v)[32]) {
    unsigned lane = threadIdx.x & 31;
    if constexpr (Span > 0) {
#pragma unroll
        for (int i = 0; i < Span; i++) {
            float x = v[i], y = v[i + Span];
            float z = __shfl_xor_sync(~0u, lane & Span ? x : y, Span);
            v[i] = (lane & Span ? y : x) + z;
        }
        return fold<Span / 2>(v);
    } else
        return v[0];
}
// Keep each row's accumulation order, sharing one activation among R rows.
template <bool Q8, int N, int B, int R, int OutStride, bool Packed, int Tiles, int Used = N>
__device__ __forceinline__ void project_format(Matrix m, const float *x, float *y, unsigned row,
                                             unsigned weight_offset = 0) {
    static_assert(Used > 0 && Used <= N && Used % 512 == 0);
    const unsigned lane = threadIdx.x % 32;
    // Each tile starts within the first quartet of a packed 512-column block.
    x += 128 * B * (blockIdx.x % Tiles);
    y += B * OutStride * (blockIdx.x % Tiles);
    float acc[R][B] = {};
    for (unsigned i = lane; i < Used / 16; i += 32) {
        using Block = std::conditional_t<Q8, uint4, unsigned long long>;
        Block weights[R];
        float scale[R], part[R][B] = {};
#pragma unroll
        for (int k = 0; k < R; k++) {
            const unsigned b = tile_index(weight_offset + row + k, i, N / 16);
            weights[k] = reinterpret_cast<const Block *>(m.w)[b];
            scale[k] = Q8 ? q8_scale(m, b) : float(m.scales[b]);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 lo[R], hi[R];
#pragma unroll
            for (int k = 0; k < R; k++) {
                if constexpr (Q8) {
                    auto q = reinterpret_cast<const signed char *>(&weights[k]) + 4 * j;
                    lo[k] = make_float2(q[0], q[1]);
                    hi[k] = make_float2(q[2], q[3]);
                } else {
                    const unsigned word = weights[k] >> (16 * j);
                    lo[k] = __half22float2(__nv_cvt_fp4x2_to_halfraw2(word, __NV_E2M1));
                    hi[k] = __half22float2(__nv_cvt_fp4x2_to_halfraw2(word >> 8, __NV_E2M1));
                }
            }
            // On wide prompt tiles, finish two output rows across all inputs
            // before advancing. Each individual accumulator keeps its original order.
            constexpr int rows = Tiles >= 4 ? 2 : (Tiles == 2 && R == 8 ? 1 : R);
            static_assert(R % rows == 0);
#pragma unroll
            for (int first = 0; first < R; first += rows) {
#pragma unroll
                for (int r = 0; r < B; r++) {
                    float4 a = Packed ? reinterpret_cast<const float4 *>(
                                            x)[(i / 32) * 128 * B * Tiles + (j * B * Tiles + r) * 32 + lane]
                                      : reinterpret_cast<const float4 *>(x)[4 * i + j];
#pragma unroll
                    for (int k = first; k < first + rows; k++) {
                        part[k][r] += lo[k].x * a.x;
                        part[k][r] += lo[k].y * a.y;
                        part[k][r] += hi[k].x * a.z;
                        part[k][r] += hi[k].y * a.w;
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < R; k++) {
#pragma unroll
            for (int r = 0; r < B; r++)
                acc[k][r] += scale[k] * part[k][r];
        }
    }
    if constexpr (Tiles > 1 || (B == 8 && R == 4)) {
        constexpr int C = 32;
        static_assert(B * R % C == 0);
#pragma unroll
        for (int group = 0; group < B * R; group += C) {
            float v[C];
#pragma unroll
            for (int i = 0; i < C; i++)
                v[i] = acc[(i + group) % R][(i + group) / R];
            float z = fold(v);
            unsigned idx = group + lane;
            y[(idx / R) * OutStride + row + idx % R] = z * (Q8 ? 1.f : m.global[0]);
        }
    } else {
#pragma unroll
        for (int k = 0; k < R; k++) {
#pragma unroll
            for (int r = 0; r < B; r++) {
                float result = sum(acc[k][r]);
                if (!lane)
                    y[r * OutStride + row + k] = result * (Q8 ? 1.f : m.global[0]);
            }
        }
    }
}

template <int N, int B, int R, int OutStride, bool Packed, int Tiles, int Used = N>
__device__ __forceinline__ void project_tile(Matrix m, const float *x, float *y, unsigned row,
                                             unsigned weight_offset = 0) {
    if (m.global)
        project_format<false, N, B, R, OutStride, Packed, Tiles, Used>(m, x, y, row, weight_offset);
    else
        project_format<true, N, B, R, OutStride, Packed, Tiles, Used>(m, x, y, row, weight_offset);
}

template <int N, int B = 1, int R = 1, int OutStride = sizeof(Temp) / sizeof(float), bool Packed = true,
          int Tiles = 1, int Used = N>
__global__ void project(Matrix m, const float *x, float *y) {
    unsigned row = ((blockIdx.x / Tiles) * (blockDim.x / 32) + threadIdx.x / 32) * R;
    project_tile<N, B, R, OutStride, Packed, Tiles, Used>(m, x, y, row);
}

// Give the small K/V matrices the same launch as the Q and gate projections.
// Each warp still computes rows of only one matrix with its own scale.
template <int R, int Tiles>
__global__ void project_attention(Matrix q, Matrix gate, Matrix k, Matrix v, const float *x, Temp *t) {
    unsigned row = ((blockIdx.x / Tiles) * (blockDim.x / 32) + threadIdx.x / 32) * R;
    Matrix m = q;
    float *y = t->q;
    if (row >= 2 * A) {
        row -= 2 * A;
        m = row < 256 ? k : v;
        y = t->kv + (row < 256 ? 0 : 256);
        row %= 256;
    } else if (row >= A) {
        row -= A;
        m = gate;
        y = t->gate;
    }
    project_tile<D, 8, R, sizeof(Temp) / sizeof(float), true, Tiles>(m, x, y, row);
}

template <int Tiles, int R>
__global__ void project_pair(Matrix up, Matrix mul, const float *x, Temp *t) {
    unsigned row = ((blockIdx.x / Tiles) * (blockDim.x / 32) + threadIdx.x / 32) * R;
    project_tile<D, 8, R, sizeof(Temp) / 4, true, Tiles>(
        blockIdx.y ? mul : up, x, blockIdx.y ? t->mul : t->up, row);
}

// Keep eight output rows per warp, but only four verification tokens
// live at once for the long Q8_0 down projection. Preserve the FP32 sum order.
__global__ void q8_down16(Matrix m, const float *x, float *y) {
    unsigned row = ((blockIdx.x / 4) * 4 + threadIdx.x / 32) * 8;
    project_format<true, F, 4, 8, sizeof(Temp) / 4, true, 4>(m, x, y, row);
}

__global__ void q8_pair16(Matrix up, Matrix mul, const float *x, Temp *t) {
    unsigned row = ((blockIdx.x / 2) * 4 + threadIdx.x / 32) * 4;
    project_format<true, D, 8, 4, sizeof(Temp) / 4, true, 2>(
        blockIdx.y ? mul : up, x, blockIdx.y ? t->mul : t->up, row);
}

template <int N, int M, int B> void project_rows(Matrix m, const float *x, float *y) {
    // Share input loads across rows. The longer down projection benefits
    // from more independent accumulators per warp on GB10.
    if constexpr (B == 16 && N == F) {
        if (!m.global)
            q8_down16<<<M / 32 * 4, 128>>>(m, x, y);
        else
            project<N, 8, 4, sizeof(Temp) / 4, true, 2><<<M / 16 * 2, 128>>>(m, x, y);
    } else if constexpr (B == 8 && (M == A || N == A)) {
        project<N, 8, 4><<<M / 8, 64>>>(m, x, y);
    } else if constexpr (B >= 16) {
        constexpr int tiles = B / 8;
        static_assert(B % 16 == 0 && M % 32 == 0);
        project<N, 8, 8, sizeof(Temp) / 4, true, tiles><<<M / 32 * tiles, 128>>>(m, x, y);
    } else if constexpr (B == 12 && N == F)
        project<N, 12, 4><<<M / 8, 64>>>(m, x, y);
    else if constexpr (B == 12 || (B == 8 && N == D && M == F))
        project<N, B, 4><<<M / 16, 128>>>(m, x, y);
    else if constexpr (B == 8 && N == F)
        project<N, B, 4><<<M / 32, 256>>>(m, x, y);
    else if constexpr (B == 4 && N == F)
        project<N, B, 2><<<M / 8, 128>>>(m, x, y);
    else
        project<N, B><<<M / 8, 256>>>(m, x, y);
}
__device__ float reduce(float v) {
    __shared__ float r[8];
    unsigned t=threadIdx.x;
    v=sum(v);
    if(!(t%32))r[t/32]=v;
    __syncthreads();
    if(t<32){
        v=sum(t<blockDim.x/32?r[t]:0.f);
        if(!t)r[0]=v;
    }
    __syncthreads();
    return r[0];
}
// Apply W' x = W x - s P P^T W x before the post-projection RMSNorm.
// https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated
__global__ void edit_writer(Temp *rows, const float *p) {
    float *x = rows[blockIdx.x].tmp;
    float a = 0, b = 0;
    for (int i = threadIdx.x; i < D; i += 256) {
        a += x[i] * p[i];
        b += x[i] * p[D+i];
    }
    a = reduce(a);
    __syncthreads();
    b = reduce(b);
    for (int i = threadIdx.x; i < D; i += 256)
        x[i] -= a * p[i] + b * p[D+i];
}

template <bool Packed = false>
__global__ void norm(const float *x, const __nv_bfloat16 *w, float *y, bool centered, bool residual) {
    const int offset = blockIdx.x * (sizeof(Temp) / sizeof(float));
    x += offset;
    if constexpr (!Packed) y += offset;
    float ss = 0;
    float values[D / 256];
#pragma unroll
    for (int j = 0; j < D / 256; j++) {
        float a = x[threadIdx.x + j * 256];
        values[j] = a;
        ss += a * a;
    }
    float inv = rsqrtf(reduce(ss) / D + (residual ? 1.e-8f : 1.e-5f));
#pragma unroll
    for (int j = 0; j < D / 256; j++) {
        int i = threadIdx.x + j * 256;
        float v = values[j] * inv * (w ? float(w[i]) + float(centered) : 1.f);
        if constexpr (Packed)
            reinterpret_cast<half *>(y)[blockIdx.x * D + i] = __float2half_rn(v);
        else
            y[i] = residual ? y[i] + v : v;
    }
}
// Physical slots follow allocation order. Positions and the visible
// attention history instead follow the path from the root to each node.
struct Tree {
    unsigned depth[Batch], parent[Batch], path[Batch][Batch], selected[Batch], count, position;
};
// The ring keeps the earliest window alive until the whole batch has read it.
template <bool Branched>
__global__ void qk(Temp *rows, float *cache, unsigned pos, bool rope, const Tree *tree) {
    if constexpr (Branched) pos = tree->position;
    auto &row = rows[blockIdx.y];
    unsigned slot = pos + blockIdx.y;
    pos += Branched ? tree->depth[blockIdx.y] : blockIdx.y;
    auto k = cache + 512 * (rope ? slot % Ring : slot);
    int h = blockIdx.x, t = threadIdx.x;
    if (h >= 34) {
        int i = 256 + (h - 34) * 64 + t;
        k[i] = row.kv[i];
        return;
    }
    float *v = h < 32 ? row.q + h * 128 : k + (h - 32) * 128;
    const float *in = h < 32 ? v : row.kv + (h - 32) * 128;
    float a = in[t], b = in[64 + t];
    float inv = rsqrtf(reduce(a * a + b * b) / 128 + 1.e-5f) * (h < 32 ? 3.87f : 1.f);
    float c = 1, s = 0;
    if (rope)
        sincosf(pos * powf(500000.f, -t / 64.f), &s, &c);
    v[t] = inv * (a * c - b * s);
    v[64 + t] = inv * (b * c + a * s);
}
// Each group reduces eight scores from four 32-element slices.
// Fold over lanes, then combine the slices
// in the original order (0 + 2) + (1 + 3).
template <int K, int H, bool Branched, bool Draft = false>
__global__ void dot8(const Temp *t, const float *kv, unsigned pos, bool local, float *out,
                     unsigned stride, const Tree *tree, unsigned offset = 0) {
    // DFlash queries share one unmasked window, including the full draft.
    // The target instead ends each window at the query's own position.
    constexpr unsigned heads = Draft ? 4 : 16;
    static_assert(heads % H == 0 && !(Draft && Branched));
    unsigned p = Draft ? stride - 1 : pos + (Branched ? tree->depth[offset + blockIdx.z] : blockIdx.z);
    unsigned n = local ? min(p + 1, unsigned(Window)) : p + 1;
    unsigned idx = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * K;
    if (idx >= n)
        return;
    t += blockIdx.z;
    unsigned h = blockIdx.y * H, i = threadIdx.x % 32, j = p + 1 - n + idx;
    auto q = t->q + h * 128;
    constexpr int groups = H * K / 8;
    static_assert(H * K % 8 == 0 && 8 % K == 0);
    float s[groups][32];
#pragma unroll
    for (int b = 0; b < K; b++) {
        unsigned key = j + min(unsigned(b), n - idx - 1);
        if constexpr (Branched)
            if (key >= pos)
                key = pos + tree->path[offset + blockIdx.z][key - pos];
        unsigned slot = Draft ? (pos + key) % Ring : (local ? key % Ring : key);
        auto k = kv + (Draft ? 2048 : 512) * slot + (h / heads) * 128;
#pragma unroll
        for (int a = 0; a < 4; a++) {
            float keypart = k[a * 32 + i];
#pragma unroll
            for (int g = 0; g < H; g++)
                s[g * K / 8][a * 8 + (g * K) % 8 + b] = q[g * 128 + a * 32 + i] * keypart;
        }
    }
#pragma unroll
    for (int group = 0; group < groups; group++) {
        float v = fold(s[group]);
        v += __shfl_xor_sync(~0u, v, 16);
        v += __shfl_xor_sync(~0u, v, 8);
        unsigned head = h + group * (8 / K) + i / K;
        if (i < 8 && idx + i % K < n)
            out[(32 * blockIdx.z + head) * stride + idx + i % K] = v * rsqrtf(128.f);
    }
}
// Each warp handles a slice of a head. The prefix maximum can be computed in parallel;
// the running normalizer and value updates retain their chronological order.
template <int R, bool Branched>
__global__ void warp_attend(Temp *t, const float *kv, unsigned pos, unsigned stride, bool local,
                            const float *dots, const Tree *tree, unsigned offset = 0) {
    unsigned h = blockIdx.x, i = threadIdx.x;
    t += blockIdx.y;
    unsigned base = pos;
    pos += Branched ? tree->depth[offset + blockIdx.y] : blockIdx.y;
    unsigned count = local ? min(pos + 1, unsigned(Window)) : pos + 1;
    unsigned start = pos + 1 - count;
    dots += (32 * blockIdx.y + h) * stride;
    float a[R] = {}, z = 0, peak = -CUDART_INF_F;
    unsigned lane = i % 32;
    for (unsigned n = 0; n < count; n += 32) {
        float score = n + lane < count ? dots[n + lane] : -CUDART_INF_F;
        float p = fmaxf(peak, score);
#pragma unroll
        for (int step = 1; step < 32; step *= 2)
            p = fmaxf(p, __shfl_up_sync(~0u, p, step));
        float prev = __shfl_up_sync(~0u, p, 1);
        if (!lane)
            prev = peak;
        float u = expf(prev - p), v = expf(score - p);
        peak = __shfl_sync(~0u, p, 31);
        // A full, contiguous history tile needs neither a tree lookup nor a ring
        // wrap per value. Expose all loads while preserving the recurrence order.
        unsigned first = local ? (start + n) % Ring : start + n;
        if (n + 32 <= count && (!Branched || start + n + 32 <= base) &&
            (!local || first + 32 <= Ring)) {
            auto values = kv + 512 * first + (h / 16) * 128 + 256 + i;
#pragma unroll
            for (int r = 0; r < 32; r++) {
                float x = __shfl_sync(~0u, u, r), y = __shfl_sync(~0u, v, r);
#pragma unroll
                for (int b = 0; b < R; b++)
                    a[b] = a[b] * x + values[512 * r + b * 128 / R] * y;
                z = z * x + y;
            }
            continue;
        }
#pragma unroll 1
        for (int r = 0; r < 32; r++) {
            if (n + r >= count)
                break;
            unsigned j = start + n + r;
            if constexpr (Branched)
                if (j >= base)
                    j = base + tree->path[offset + blockIdx.y][j - base];
            auto k = kv + 512 * (local ? j % Ring : j) + (h / 16) * 128;
            float x = __shfl_sync(~0u, u, r), y = __shfl_sync(~0u, v, r);
#pragma unroll
            for (int b = 0; b < R; b++)
                a[b] = a[b] * x + k[256 + i + b * 128 / R] * y;
            z = z * x + y;
        }
    }
#pragma unroll
    for (int b = 0; b < R; b++) {
        int idx=h*128+i+b*128/R;
        t->mix[idx]=a[b]/z/(1+expf(-t->gate[idx]));
    }
}
__global__ void swiglu(Temp* t){
    int i=blockIdx.x*256+threadIdx.x;
    t+=blockIdx.y;
    float g=t->mul[i];
    t->up[i]*=g/(1+expf(-g));
}
__global__ void cap(float* x){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<V)x[i]=20*tanhf(x[i]*0.19611613513818404f/20);
}
}
using namespace muse;
extern "C" size_t muse_local_rows(){return Ring;}
// Reuse scratch between packed activations, attention scores and logits.
constexpr unsigned MaxContext = 262144;
// Fit one full-length FP32 score row, or several short rows.
constexpr int Scratch = 32 * MaxContext;
static_assert(Prompt * F <= Scratch && V <= Scratch && MaxContext * 32 <= Scratch);
struct Workspace {
    Temp rows[Prompt];
    float scratch[Scratch];
    Best partial[Batch*Groups];
    unsigned ids[Batch], draft[Batch];
    Tree tree;
};
extern "C" size_t muse_workspace(){return sizeof(Workspace);}

// DFlash-2 pools target residuals after layers 1, 13, 25, 37 and 49.
// https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/blob/main/config.json
__global__ void capture(const Temp *t, float *dst, int tap, unsigned pos, const Tree *tree) {
    if (tree) pos = tree->position;
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    dst[(((pos + blockIdx.y) % Ring) * 5 + tap) * D + i] = t[blockIdx.y].x[i];
}

__device__ __forceinline__ unsigned half_pair(float x, float y) {
    __half2_raw v = __floats2half2_rn(x, y);
    return v.x | (unsigned(v.y) << 16);
}
__device__ __forceinline__ unsigned load_pair(const float *p) {
    float2 v = *reinterpret_cast<const float2 *>(p);
    return half_pair(v.x, v.y);
}
__device__ __forceinline__ void mma16(float *o, unsigned a, unsigned b, unsigned c, unsigned d, unsigned x,
                                      unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3])
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
}

// Reuse the exact half pairs consumed by MMA across a wide query tile.
// FP32 KV stays intact for scalar tails, prefix reuse and decode.
// FlashInfer head-group fusion (https://arxiv.org/abs/2501.01005):
// group the 16 heads per KV head and place adjacent queries side by side.
// One CTA lays out 16 positions by KV head in the order consumed by MMA.
// Each lane loads four words from the same two 8-row panels at once.
__global__ void stage_tiles(const float *kv, unsigned *tiles, unsigned rows) {
    unsigned t = threadIdx.x;
    unsigned row = min(rows - 1, blockIdx.x * 16 + (t / 64));
    unsigned head = blockIdx.y, pair = t % 64;
    unsigned k = load_pair(kv + row * 512 + head * 128 + pair * 2);
    unsigned v = load_pair(kv + row * 512 + head * 128 + 256 + pair * 2);
    unsigned tile = (blockIdx.x * 2 + head) * 2048;
    unsigned dst = tile + ((t / 64) % 8 * 4 + pair % 4) * 4 + (t / 512) * 2 + pair / 4 % 2;
    tiles[dst + (pair / 8) * 128] = k;
    // The V operand is transposed once, rather than once per query.
    __shared__ uint4 values[256];
    reinterpret_cast<unsigned *>(values)[dst - tile + (pair / 8) * 128] = v;
    __syncthreads();
    if (t < 256) {
        uint4 in = values[t];
        unsigned a[4] = {in.x, in.y, in.z, in.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
            asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(a[i]) : "r"(a[i]));
        reinterpret_cast<uint4 *>(tiles + tile + 1024)[t] = make_uint4(a[0], a[1], a[2], a[3]);
    }
}
// https://arxiv.org/abs/2205.14135 — use tiled online softmax to avoid storing
// the score matrix. Ring indexing and the warp split are specific to Muse.
// One warp shares a KV tile across 16 query heads. Split long histories
// among warps and combine their online softmax states in FP32.
template <int W, bool Branched = false, bool Draft = false, bool Grouped = false>
__global__ void tensor_attention(Temp *t, const float *kv, unsigned pos, bool local, half *out,
                                 const Tree *tree = nullptr, float *scratch = nullptr, const uint4 *tiles = nullptr,
                                 unsigned active = 0) {
    if constexpr (Branched) pos = tree->position;
    static_assert(W == 4 || W == 32);
    unsigned lane = threadIdx.x % 32, w = blockIdx.z * 4 + threadIdx.x / 32, r = lane / 4, c = lane % 4 * 2;
    // Let four warps in a CTA visit the same history tile for adjacent queries.
    // Only the KV read order changes. Per-query softmax stripes are unchanged.
    static_assert(!Grouped || !Draft);
    static_assert(32 * 132 * 32 * Batch <= Scratch);
    static_assert(32 * 4 * 132 <= F); // Temp::up holds the four softmax partials before the MLP.
    constexpr bool Sharing = W == 4 && Grouped;
    unsigned query = Grouped ? blockIdx.y * 4 + threadIdx.x / 32 : blockIdx.y;
    // A partial group still needs all four warps to copy the KV tiles.
    bool padding = Sharing && query >= active;
    if (padding) query = active - 1;
    if constexpr (Grouped)
        w = blockIdx.z;
    // The noncausal assistant shares one KV head across four heads
    // and four positions. The target shares it across sixteen heads.
    static_assert(!Draft || (W == 32 && !Branched));
    t += Draft ? query * 4 + r / 4 : query;
    unsigned end = Draft ? pos : pos + (Branched ? tree->depth[query] : query) + 1,
             count = Draft ? min(end, unsigned(Window) + gridDim.y * 4) : (local ? min(end, unsigned(Window)) : end);
    unsigned channel = (Draft ? blockIdx.x * 4 + r % 4 : blockIdx.x * 16 + r) * 128 + c;
    const float *q[2] = {t->q + channel, Draft ? t[2].q + channel : t->q + channel + 1024};
    if constexpr (!Sharing) kv += blockIdx.x * 128;
    unsigned qs[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            qs[i][j] = load_pair(q[j % 2] + 16 * i + 8 * (j / 2));
    float acc[16][4] = {}, z[2] = {}, peak[2] = {-CUDART_INF_F, -CUDART_INF_F};
    // FlashAttention-3 (https://arxiv.org/abs/2407.08608): overlap the
    // next KV transfer with this tile's math. All warps issue cp.async
    // on GB10, without a dedicated producer warp or a TMA descriptor.
    __shared__ uint4 pages[Sharing ? 1024 : 1];
    unsigned page = 0;
    auto fetch = [&](unsigned n, unsigned offset) {
#pragma unroll
        for (unsigned i = threadIdx.x; i < 512; i += 128) {
            unsigned dst = __cvta_generic_to_shared(pages + offset + i);
            const uint4 *src = tiles + (n / 16 * 2 + blockIdx.x) * 512 + i;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    unsigned limit = Sharing ? pos + min(active, (blockIdx.y + 1) * 4) : count;
    if constexpr (Sharing) fetch(w * 16, page);
    for (unsigned n = w * 16; n < limit; n += 16 * W) {
        const uint4 *tile = nullptr;
        if constexpr (Sharing) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            // Every warp must finish reading the previous page before reuse.
            __syncthreads();
            tile = pages + page + lane;
            page ^= 512;
            if (n + 16 * W < limit) fetch(n + 16 * W, page);
            if (n >= count) continue;
        }
        float score[2][4] = {};
        const float *k[2];
        if constexpr (Sharing) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                uint4 v = tile[i * 32];
                mma16(score[0], qs[i][0], qs[i][1], qs[i][2], qs[i][3], v.x, v.y);
                mma16(score[1], qs[i][0], qs[i][1], qs[i][2], qs[i][3], v.z, v.w);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                unsigned p = end - count + min(count - 1, n + r + j * 8);
                // Past tokens are contiguous. Only the path since the anchor
                // needs translation from logical depth to physical KV slots.
                if constexpr (Branched)
                    if (p >= pos)
                        p = pos + tree->path[query][p - pos];
                k[j] = kv + (Draft ? 2048 : 512) * ((Draft || local) ? p % Ring : p) + c;
            }

#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 2; j++)
                    mma16(score[j], qs[i][0], qs[i][1], qs[i][2], qs[i][3], load_pair(k[j] + i * 16),
                          load_pair(k[j] + i * 16 + 8));
        }
        // FlashAttention-3 (https://arxiv.org/abs/2407.08608), overlap only:
        // issue this tile's V loads before softmax, in the same warp.
        uint4 values[8];
        if constexpr (Sharing) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] = tile[256 + j * 32];
        }
        unsigned prob[2][2];
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float p = peak[a];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float &s = score[j / 2][2 * a + j % 2];
                s = n + c + 8 * (j / 2) + j % 2 < count ? s * rsqrtf(128.f) : -CUDART_INF_F;
                p = fmaxf(p, s);
            }
            p = fmaxf(p, __shfl_xor_sync(~0u, p, 1));
            p = fmaxf(p, __shfl_xor_sync(~0u, p, 2));
            float scale = __expf(peak[a] - p);
            peak[a] = p;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float x = __expf(score[j][2 * a] - p), y = __expf(score[j][2 * a + 1] - p);
                sum += x + y;
                prob[j][a] = half_pair(x, y);
            }
            sum += __shfl_xor_sync(~0u, sum, 1);
            sum += __shfl_xor_sync(~0u, sum, 2);
            z[a] = z[a] * scale + sum;
            // FlashAttention-4 (https://arxiv.org/abs/2603.05451), exact
            // special case: skip rescaling only for a unit multiplier.
            if constexpr (Sharing)
                if (__all_sync(~0u, scale == 1.f)) continue;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                acc[j][2 * a] *= scale;
                acc[j][2 * a + 1] *= scale;
            }
        }
        if constexpr (Sharing) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint4 v = values[j];
                mma16(acc[2 * j], prob[0][0], prob[0][1], prob[1][0], prob[1][1], v.x, v.z);
                mma16(acc[2 * j + 1], prob[0][0], prob[0][1], prob[1][0], prob[1][1], v.y, v.w);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                unsigned v[2];
#pragma unroll
                for (int b = 0; b < 2; b++)
                    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
                        : "=r"(v[b])
                        : "r"(load_pair(k[b] + (Draft ? 1024 : 256) + 8 * j)));
                mma16(acc[j], prob[0][0], prob[0][1], prob[1][0], prob[1][1], v[0], v[1]);
            }
        }
    }
    if (padding) return;
    // For small batches, expose more blocks per query. Each warp saves
    // its 128 values, peak and sum. Pad to a float4 boundary.
    if constexpr (W > 4 || Sharing) {

#pragma unroll
        for (int a = 0; a < 2; a++) {
            unsigned head = Draft ? (query * 4 + r / 4 + 2 * a) * 32 + blockIdx.x * 4 + r % 4
                                  : query * 32 + blockIdx.x * 16 + r + a * 8;
            float *row = Sharing ? t->up + ((head % 32) * W + w) * 132 : scratch + (head * W + w) * 132;
            if (!c) {
                row[128] = peak[a];
                row[129] = z[a];
            }
#pragma unroll
            for (int j = 0; j < 16; j++)
                *reinterpret_cast<float2 *>(row + j * 8 + c) =
                    make_float2(acc[j][a * 2], acc[j][a * 2 + 1]);
        }
    } else {
        __shared__ float partial[W][16][130];
#pragma unroll
        for (int a = 0; a < 2; a++) {
            auto row = partial[w][r + 8 * a];
            if (!c) {
                row[128] = peak[a];
                row[129] = z[a];
            }
#pragma unroll
            for (int j = 0; j < 32; j++)
                row[8 * (j / 2) + c + j % 2] = acc[j / 2][2 * a + j % 2];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 2048; i += 32 * W) {
            unsigned h = i / 128;
            float p = partial[0][h][128];
#pragma unroll
            for (int b = 1; b < W; b++)
                p = fmaxf(p, partial[b][h][128]);
            float v = 0, s = 0;
#pragma unroll
            for (int b = 0; b < W; b++) {
                float f = __expf(partial[b][h][128] - p);
                v += f * partial[b][h][i % 128];
                s += f * partial[b][h][129];
            }
            unsigned idx = blockIdx.x * 2048 + i;
            float value = v / s / (1 + expf(-t->gate[idx]));
            if (out)
                out[query * A + idx] = __float2half_rn(value);
            else
                t->mix[idx] = value;
        }
    }
}
template <int W, bool Draft = false> __global__ void combine_attention(Temp *t, const float *out, half *wide = nullptr) {
    unsigned h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    auto src = W == 4 ? t[r].up + h * W * 132 : out + (r * 32 + h) * W * 132;
    float p = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < W; j++)
        p = fmaxf(p, src[j * 132 + 128]);
    float s = 0, v = 0;
#pragma unroll
    for (int j = 0; j < W; j++) {
        float f = __expf(src[j * 132 + 128] - p);
        v += f * src[j * 132 + i];
        s += f * src[j * 132 + 129];
    }
    unsigned idx = h * 128 + i;
    float value = Draft ? v / s : v / s / (1 + expf(-t[r].gate[idx]));
    if constexpr (W == 4) wide[r * A + idx] = __float2half_rn(value);
    else t[r].mix[idx] = value;
}

// A group of four lanes owns four adjacent NVFP4 blocks. Interleave
// matching activation pairs so each lane can load both halves of its
// m16n8k16 B fragment together.
template <int N, int B> __global__ void half_rows(const float *x, float *scratch) {
    unsigned i = blockIdx.x * 128 + threadIdx.x, r = blockIdx.y;
    float4 f = reinterpret_cast<const float4 *>(x)[r * (sizeof(Temp) / 16) + i];
    reinterpret_cast<__half2 *>(scratch)[((i / 16 * 4 + (i % 4)) * B + r) * 8 + i / 4 % 4 * 2] =
        __floats2half2_rn(f.x, f.y);
    reinterpret_cast<__half2 *>(scratch)[((i / 16 * 4 + (i % 4)) * B + r) * 8 + i / 4 % 4 * 2 + 1] =
        __floats2half2_rn(f.z, f.w);
}
__device__ __forceinline__ unsigned scaled_pair(unsigned word, __half2 scale) {
    __half2_raw h = __hmul2(__nv_cvt_fp4x2_to_halfraw2(word, __NV_E2M1), scale);
    return h.x | (unsigned(h.y) << 16);
}
__device__ unsigned q8_pair(const signed char *q, half2 scale) {
    __half2_raw h = __hmul2(__floats2half2_rn(q[0], q[1]), scale);
    return h.x | (unsigned(h.y) << 16);
}
template <bool Q8, int N, int B, int Rows, int Cols, int Threads>
__global__ void tensor_project(Matrix m, const float *x, float *y) {
    static_assert(Rows % 16 == 0 && Cols % 8 == 0 && B % Cols == 0 && N % 64 == 0);
    constexpr int S = sizeof(Temp) / 4;
    unsigned lane = threadIdx.x % 32,
             row = (blockIdx.x * (Threads / 32) + threadIdx.x / 32) * Rows + lane / 4;
    unsigned c = blockIdx.y * Cols + lane / 4;
    float acc[Rows / 16][Cols / 8][4] = {};
    // E2M1 times an E4M3 scale fits exactly in FP16. Only the activations
    // are rounded to FP16; MMA uses FP32 accumulators in a different order.
    for (int i = 0; i < N / 64; i++) {
        std::conditional_t<Q8, uint4, unsigned long long> w[Rows / 8];
        __half2 scale[Rows / 8];
#pragma unroll
        for (int a = 0; a < Rows / 8; a++) {
            unsigned b = tile_index(row + a * 8, i * 4 + lane % 4, N / 16);
            if constexpr (Q8) {
                w[a] = reinterpret_cast<const uint4 *>(m.w)[b];
                scale[a] = __float2half2_rn(q8_scale(m, b));
            } else {
                w[a] = m.w[b];
                scale[a] = __float2half2_rn(float(m.scales[b]));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned lo[Rows / 8], hi[Rows / 8];
#pragma unroll
            for (int a = 0; a < Rows / 8; a++) {
                if constexpr (Q8) {
                    auto q = reinterpret_cast<const signed char *>(&w[a]) + 4 * j;
                    lo[a] = q8_pair(q, scale[a]);
                    hi[a] = q8_pair(q + 2, scale[a]);
                } else {
                    unsigned word = w[a] >> (16 * j);
                    lo[a] = scaled_pair(word, scale[a]);
                    hi[a] = scaled_pair(word >> 8, scale[a]);
                }
            }
#pragma unroll
            for (int b = 0; b < Cols / 8; b++) {
                uint2 v = reinterpret_cast<const uint2 *>(x)[((i * 4 + j) * B + c + b * 8) * 4 + lane % 4];
#pragma unroll
                for (int a = 0; a < Rows / 16; a++) {
                    float *o = acc[a][b];
                    mma16(o, lo[2 * a], lo[2 * a + 1], hi[2 * a], hi[2 * a + 1], v.x, v.y);
                }
            }
        }
    }
    float g = Q8 ? 1.f : m.global[0];
#pragma unroll
    for (int a = 0; a < Rows / 16; a++)
#pragma unroll
        for (int b = 0; b < Cols / 8; b++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                y[(blockIdx.y * Cols + b * 8 + (lane % 4) * 2 + j % 2) * S + row + a * 16 + j / 2 * 8] =
                    acc[a][b][j] * g;
}

// Retain the original NVFP4 matrices for decode. Only wide prompt batches
// amortize reading the expanded weights. The global multiplier stays FP32.
struct alignas(256) WideBuffers {
    Temp rows[Wide];
    half inputs[Wide * F];
    alignas(16) unsigned pairs[MaxContext * 256];
    float zero, one;
};
constexpr size_t per_layer = size_t(D) * (A * 3 + 512 + 3 * F);
extern "C" size_t muse_wide_size() { return sizeof(WideBuffers) + 52 * per_layer * sizeof(half); }
__global__ void expand_blocks(Matrix m, half *dst, int blocks) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    unsigned b = tile_index(i / blocks, i % blocks, blocks);
    if (!m.global) {
        auto q = reinterpret_cast<const signed char *>(m.w) + 16 * b;
        half2 scale = __float2half2_rn(q8_scale(m, b));
#pragma unroll
        for (int j = 0; j < 8; j++)
            reinterpret_cast<unsigned *>(dst)[8 * i + j] = q8_pair(q + 2 * j, scale);
        return;
    }
    auto x = m.w[b];
    half2 scale = __float2half2_rn(float(m.scales[b]));
#pragma unroll
    for (int j = 0; j < 8; j++)
        reinterpret_cast<unsigned *>(dst)[8 * i + j] = scaled_pair(x >> (8 * j), scale);
}
extern "C" int muse_expand(const Layer *layers, WideBuffers *wide, cublasHandle_t *handle) {
    auto dst = reinterpret_cast<half *>(wide + 1);
    const float one = 1.f;
    if (auto err = cudaMemcpy(&wide->one, &one, sizeof(float), cudaMemcpyHostToDevice)) return err;
    if (auto err = cudaMemsetAsync(&wide->zero, 0, sizeof(float)))
        return err;
    // Keep the matrix order in sync with forward().
    for (int i = 0; i < 52; i++) {
        auto &m = layers[i];
        auto expand = [&](Matrix a, int k, int n) {
            expand_blocks<<<k * n / 4096, 256>>>(a, dst, k / 16);
            dst += k * n;
        };
        expand(m.q, D, A);
        expand(m.gate, D, A);
        expand(m.k, D, 256);
        expand(m.v, D, 256);
        expand(m.out, A, D);
        expand(m.up, D, F);
        expand(m.mul, D, F);
        expand(m.down, F, D);
    }
    if (auto err = cudaDeviceSynchronize())
        return err;
    if (cublasCreate(handle) != CUBLAS_STATUS_SUCCESS)
        return cudaErrorInitializationError;
    if (cublasSetPointerMode(*handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(*handle);
        return cudaErrorInitializationError;
    }
    return 0;
}
extern "C" void muse_end(cublasHandle_t h) { cublasDestroy(h); }
// The wide projection reads contiguous FP16 inputs. Write them directly
// from the activation instead of round-tripping through the FP32 rows.
__global__ void wide_swiglu(const Temp *t, half *out) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    t += blockIdx.y;
    float g = t->mul[i];
    out[blockIdx.y * F + i] = __float2half_rn(t->up[i] * (g / (1 + expf(-g))));
}
struct WideProduct {
    cublasHandle_t h;
    const half *w;
    const float *zero, *one;
    int batch;
    bool failed = false;
    void mul(int k, int n, Matrix m, float *x, float *y) {
        if (failed)
            return;
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, batch, k, m.global ? m.global : one, w, CUDA_R_16F, k, x,
                         CUDA_R_16F, k, zero, y, CUDA_R_32F, sizeof(Temp) / 4, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            failed = true;
        w += k * n;
    }
};
template <int N, int B> void pack_prompt(bool tensor, const float *x, float *out) {
    if constexpr (B >= 64) {
        if (tensor) {
            half_rows<N, B><<<dim3(N / 512, B), 128>>>(x, out);
            return;
        }
    }
    pack_inputs<B><<<dim3(N / 512, B), 128>>>(x, out);
}
template <int N, int M, int B>
void prompt_matrix(bool tensor, WideProduct *wide, Matrix m, float *x, float *y) {
    if constexpr (B == Wide) {
        wide->mul(N, M, m, x, y);
        return;
    }
    if constexpr (B >= 64) {
        if (tensor) {
            static_assert(M % 128 == 0);
            if (m.global)
                tensor_project<false, N, B, 32, 64, 128><<<dim3(M / 128, B / 64), 128>>>(m, x, y);
            else
                tensor_project<true, N, B, 32, 64, 128><<<dim3(M / 128, B / 64), 128>>>(m, x, y);
            return;
        }
    }
    project_rows<N, M, B>(m, x, y);
}

__global__ void image_row(const float *src,float *dst) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    dst[i]=src[i];
}

// Share weights across prompt positions. Attention reads only the causal prefix.
template <int B, bool Branched = false>
static void forward(Workspace *work, const Matrix &embedding, const Layer *layers, const unsigned *ids,
                    unsigned pos, float *features, bool tensor = false,
                    WideProduct *product = nullptr, WideBuffers *wide = nullptr, const float *images = nullptr) {
    const int active = B == Wide ? product->batch : B;
    Temp *t = B == Wide ? wide->rows : work->rows;
    auto packed = B == Wide ? reinterpret_cast<float *>(wide->inputs) : work->scratch;
    for (int r = 0; r < active; r++)
        if (ids && ids[r] >= V)
            image_row<<<D / 256, 256>>>(images + (ids[r]-V)*D, t[r].x);
        else
            embed<<<D / 256, 256>>>(embedding, ids ? ids[r] : 0, t[r].x, ids ? nullptr : work->draft + r);
    norm<<<active, 256>>>(t->x, nullptr, t->x, false, false);
    for (int l = 0; l < 52; l++) {
        auto &m = layers[l];
        // GGUF stores the unit offset in each layer norm already.
        const bool centered = m.q.global != nullptr;
        bool local = (l % 4) != 3;
        if constexpr (B == Wide) {
            norm<true><<<active, 256>>>(t->x, m.in, packed, centered, false);
        } else {
            norm<<<active, 256>>>(t->x, m.in, t->norm, centered, false);
            pack_prompt<D, B>(tensor, t->norm, packed);
        }
        if constexpr (B == 8 || B == 16) {
            constexpr int R = B == 8 ? 4 : 8;
            constexpr int T = B == 8 ? 64 : 128;
            constexpr int tiles = B / 8;
            constexpr int blocks = (2 * A + 512) / (T / 32 * R);
            project_attention<R, tiles><<<blocks * tiles, T>>>(m.q, m.gate, m.k, m.v, packed, t);
        } else {
            prompt_matrix<D, A, B>(tensor, product, m.q, packed, t->q);
            prompt_matrix<D, A, B>(tensor, product, m.gate, packed, t->gate);
            prompt_matrix<D, 256, B>(tensor, product, m.k, packed, t->kv);
            prompt_matrix<D, 256, B>(tensor, product, m.v, packed, t->kv + 256);
        }
        qk<Branched><<<dim3(38, active), 64>>>(t, m.kv, pos, local, &work->tree);
        if (B <= Batch && tensor) {
            if (B == 16 && !local && pos >= 8192) {
                tensor_attention<32, Branched, false, true><<<dim3(2, 4, 32), 128>>>(
                    t, m.kv, pos, false, nullptr, &work->tree, packed);
            } else {
                tensor_attention<32, Branched><<<dim3(2, B, 8), 128>>>(
                    t, m.kv, pos, local, nullptr, &work->tree, packed);
            }
            combine_attention<32><<<dim3(32, B), 128>>>(t, packed);
        } else if (B == Wide && !local && pos >= 8192) {
            stage_tiles<<<dim3((pos + active + 15) / 16, 2), 1024>>>(m.kv, wide->pairs, pos + active);
            tensor_attention<4, false, false, true><<<dim3(2, (active + 3) / 4, 4), 128>>>(
                t, m.kv, pos, false, nullptr, nullptr, nullptr,
                reinterpret_cast<const uint4 *>(wide->pairs), active);
            combine_attention<4><<<dim3(32, active), 128>>>(t, nullptr, wide->inputs);
        } else if (B >= 64 && tensor) {
            tensor_attention<4><<<dim3(2, active), 128>>>(t, m.kv, pos, local, B == Wide ? wide->inputs : nullptr);
        } else {
            // Keep the score scratch bounded even for a large prompt tile.
            constexpr int chunk = B > Batch ? 8 : B;
            unsigned count = local ? min(pos + B, unsigned(Window)) : pos + B;
            unsigned step = min(unsigned(chunk), Scratch / (32 * count));
            for (unsigned offset = 0; offset < B; offset += step) {
                auto rows = t + offset;
                unsigned start = Branched ? pos : pos + offset;
                unsigned size = min(step, B - offset);
                dot8<4, 8, Branched><<<dim3((count + 15) / 16, 4, size), 128>>>(
                    rows, m.kv, start, local, packed, count, &work->tree, offset);
                constexpr unsigned values = chunk == 16 ? 4 : chunk >= 8 ? 2 : 1;
                warp_attend<values, Branched><<<dim3(32, size), 128 / values>>>(
                    rows, m.kv, start, count, local, packed, &work->tree, offset);
            }
        }
        if constexpr (B != Wide)
            pack_prompt<A, B>(tensor, t->mix, packed);
        prompt_matrix<A, D, B>(tensor, product, m.out, packed, t->tmp);
        if (m.edit) edit_writer<<<active, 256>>>(t, m.edit);
        norm<<<active,256>>>(t->tmp,m.post,t->x, centered,true);
        if constexpr (B == Wide) {
            norm<true><<<active, 256>>>(t->x, m.pre, packed, centered, false);
        } else {
            norm<<<active, 256>>>(t->x, m.pre, t->norm, centered, false);
            pack_prompt<D, B>(tensor, t->norm, packed);
        }
        if constexpr (B == 8 || B == 16) {
            if (B == 16 && !m.up.global) {
                q8_pair16<<<dim3(F / 16 * 2, 2), 128>>>(m.up, m.mul, packed, t);
            } else {
                constexpr int threads = B == 8 ? 256 : 128;
                project_pair<B / 8, B / 2><<<dim3(F / (threads / 8), 2), threads>>>(m.up, m.mul, packed, t);
            }
        } else {
            prompt_matrix<D, F, B>(tensor, product, m.up, packed, t->up);
            prompt_matrix<D, F, B>(tensor, product, m.mul, packed, t->mul);
        }
        if constexpr (B == Wide) {
            wide_swiglu<<<dim3(F / 256, active), 256>>>(t, wide->inputs);
        } else {
            swiglu<<<dim3(F / 256, active), 256>>>(t);
            pack_prompt<F, B>(tensor, t->up, packed);
        }
        prompt_matrix<F, D, B>(tensor, product, m.down, packed, t->tmp);
        if (m.edit) edit_writer<<<active, 256>>>(t, m.edit + 2 * D);
        norm<<<active,256>>>(t->tmp,m.end,t->x, centered,true);
        if (features && l % 12 == 1)
            capture<<<dim3(D / 256, active), 256>>>(t, features, l / 12, pos, Branched ? &work->tree : nullptr);
    }
}

static int predict(Workspace* work,const __nv_bfloat16* final_norm,Matrix head,
                   Temp* t,unsigned* id,float* logits){
    auto output=work->scratch;
    norm<<<1,256>>>(t->x,final_norm,t->norm,false,false);
    project<D,1,1,V,false><<<V/8,256>>>(head,t->norm,output);
    if(logits){
        cap<<<Groups,256>>>(output);
        return cudaMemcpy(logits,output,V*sizeof(float),cudaMemcpyDeviceToHost);
    }
    best_chunk<<<Groups,256>>>(output,work->partial);
    best_token<<<1,256>>>(work->partial,work->ids);
    return cudaMemcpy(id,work->ids,sizeof(unsigned),cudaMemcpyDeviceToHost);
}
extern "C" int muse_run(Workspace *w, const Matrix *embedding, const Layer *layers,
                        const __nv_bfloat16 *final_norm, const Matrix *head, const unsigned *ids,
                        unsigned pos, unsigned n, unsigned *next, float *logits, float *features, unsigned tensor,
                        cublasHandle_t handle, WideBuffers *wide, const float *images, unsigned image_count) {
    if (!n || pos > MaxContext || n > MaxContext - pos)
        return cudaErrorInvalidValue;
    for (unsigned i = 0; i < n; i++)
        if (ids[i] >= V && (!images || ids[i]-V >= image_count))
            return cudaErrorInvalidValue;
    Temp *last = nullptr;
    while (n) {
        unsigned count = 1;
        if (wide && tensor && n >= 256) {
            count = min(n, unsigned(Wide));
            WideProduct product{handle, reinterpret_cast<const half *>(wide + 1), &wide->zero, &wide->one, int(count)};
            forward<Wide>(w, *embedding, layers, ids, pos, features, true, &product, wide, images);
            if (product.failed)
                return cudaErrorUnknown;
        } else if (n >= Prompt) {
            count = Prompt;
            forward<Prompt>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        } else if (n >= 64) {
            count = 64;
            forward<64>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        } else if (n >= 32) {
            count = 32;
            forward<32>(w, *embedding, layers, ids, pos, features, false, nullptr, nullptr, images);
        } else if (n >= Batch) {
            count = Batch;
            forward<Batch>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        } else if (n >= 12) {
            count = 12;
            forward<12>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        } else if (n >= 8) {
            count = 8;
            forward<8>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        } else if (n >= 4) {
            count = 4;
            forward<4>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        } else if (n >= 2) {
            count = 2;
            forward<2>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        } else
            forward<1>(w, *embedding, layers, ids, pos, features, tensor != 0, nullptr, nullptr, images);
        last = (count > Prompt ? wide->rows : w->rows) + count - 1;
        ids += count;
        pos += count;
        n -= count;
    }
    if (auto e = cudaGetLastError())
        return e;
    return next||logits?predict(w,final_norm,*head,last,next,logits):cudaSuccess;
}

#include "muse_draft.cuh"

#include "muse_vision.cuh"
