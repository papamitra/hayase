#include <algorithm>
// DFlash-2 noncausal queries and grouped, two-tap dynamic convolutions.
// Reference architecture:
// https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_dflash2.py
// Draft arithmetic only affects the suggestions. Every emitted token is decided by the same full-vocabulary
// target computation as ordinary greedy.
namespace mgdraft {
using BF = __nv_bfloat16;
constexpr int KV = 1024, Mask = 201818, Features = 5 * D;
struct Conv {
    const BF *base, *projection;
};
struct Block {
    Matrix q, k, v, o, up, mul, down;
    const BF *input, *post, *qn, *kn;
    Conv attention, mlp;
    float *kv;
};
struct Weights {
    Matrix fc;
    const BF *hidden, *norm, *projection, *pred, *succ;
};
template <int B> __global__ void pack_context(const float *features, unsigned n, float *out) {
    unsigned i = threadIdx.x, r = blockIdx.y;
    reinterpret_cast<float4 *>(out)[blockIdx.x * 128 * B + ((i % 4) * B + r) * 32 + i / 4] =
        reinterpret_cast<const float4 *>(features)[min(r, n - 1) * Features / 4 + blockIdx.x * 128 + i];
}
__global__ void rotate(Temp *t, float *kv, const BF *qn, const BF *kn, unsigned start) {
    unsigned h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    bool query = h >= 8;
    float *x = query ? t[r].q + (h - 8) * 128 : kv + 2048 * r + h * 128;
    const BF *w = query ? qn : kn;
    float a = x[i], b = x[i + 64];
    float inv = rsqrtf(reduce(a * a + b * b) / 128 + 1.e-5f);
    float s, c;
    sincosf((start + r) * powf(500000.f, -float(i) / 64), &s, &c);
    a *= inv * float(w[i]);
    b *= inv * float(w[i + 64]);
    x[i] = a * c - b * s;
    x[i + 64] = b * c + a * s;
}
template <int B> void store_kv(Workspace *w, const Block &l, unsigned pos, int n, bool query) {
    float *k = l.kv + pos * 2048;
    project<D, B, 1, 2048><<<KV / 8, 256>>>(l.k, w->scratch, k);
    project<D, B, 1, 2048><<<KV / 8, 256>>>(l.v, w->scratch, k + KV);
    rotate<<<dim3(query ? 40 : 8, n), 64>>>(w->rows, k, l.qn, l.kn, pos);
}
// Only new, verified target states are committed. Padded slots and rejected
// proposals are overwritten on the next call before they can be attended to.
template <int B>
void context(Workspace *w, const Weights &weights, const Block *blocks, const float *features,
             unsigned start, unsigned n) {
    pack_context<B><<<dim3(Features / 512, B), 128>>>(features + start * Features, n, w->scratch);
    if constexpr (B == 12)
        project<Features, B, 2><<<D / 8, 128>>>(weights.fc, w->scratch, w->rows->tmp);
    else
        project<Features, B><<<D / 8, 256>>>(weights.fc, w->scratch, w->rows->tmp);
    norm<<<B, 256>>>(w->rows->tmp, weights.hidden, w->rows->norm, false, false);
    pack_inputs<B><<<dim3(D / 512, B), 128>>>(w->rows->norm, w->scratch);
    for (int i = 0; i < 5; i++)
        store_kv<B>(w, blocks[i], start, n, false);
}
// The coefficients are shared by groups of 16 channels. The second pair
// applies after the attention or MLP projection, before the residual add.
template <int B> __global__ void coefficients(const BF *weights, Temp *t) {
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    float acc[B] = {};
    for (int i = lane; i < D; i += 32) {
        float a = float(weights[row * D + i]);
#pragma unroll
        for (int r = 0; r < B; r++)
            acc[r] += a * t[r].norm[i];
    }
#pragma unroll
    for (int r = 0; r < B; r++) {
        float y = sum(acc[r]);
        if (!lane)
            t[r].gate[row] = y;
    }
}
template <bool Finish> __global__ void convolve(Temp *t, const BF *base) {
    unsigned i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    const float *coeff = t[r].gate + (Finish ? D / 8 : 0);
    base += Finish ? 2 * D : 0;
    const float *x = Finish ? t[r].tmp : t[r].norm;
    float y = (float(base[i]) + coeff[i / 16]) * x[i];
    if (r > 0) {
        const float *prev = Finish ? t[r - 1].tmp : t[r - 1].norm;
        y += (float(base[D + i]) + coeff[D / 16 + i / 16]) * prev[i];
    }
    if (Finish)
        t[r].x[i] += y;
    else
        t[r].tmp[i] = y;
}
template <int B> void prepare(Workspace *w, Conv c, const BF *weight) {
    auto t = w->rows;
    norm<<<B, 256>>>(t->x, weight, t->norm, false, false);
    coefficients<B><<<D / 32, 256>>>(c.projection, t);
    convolve<false><<<dim3(D / 256, B), 256>>>(t, c.base);
    pack_inputs<B><<<dim3(D / 512, B), 128>>>(t->tmp, w->scratch);
}
__global__ void draft_scores(Temp *t, const float *kv, float *out) {
    unsigned h = blockIdx.y, i = threadIdx.x, j = blockIdx.x, r = blockIdx.z;
    auto k = kv + j * 2048 + (h / 4) * 128;
    float score = reduce(t[r].q[h * 128 + i] * k[i]) * rsqrtf(128.f);
    if (!i)
        out[(32 * r + h) * gridDim.x + j] = score;
}
__global__ void draft_attention(Temp *t, const float *kv, unsigned n, const float *dots) {
    unsigned h = blockIdx.x, i = threadIdx.x, r = blockIdx.y;
    dots += (r * 32 + h) * n;
    float a = 0, z = 0, peak = -CUDART_INF_F;
    for (unsigned j = 0; j < n; j++) {
        float score = dots[j], p = fmaxf(peak, score), u = expf(peak - p), v = expf(score - p);
        a = a * u + kv[j * 2048 + KV + (h / 4) * 128 + i] * v;
        z = z * u + v;
        peak = p;
    }
    t[r].mix[h * 128 + i] = a / z;
}
// Draft selection only. Partition the vocabulary into 128 stripes and
// retain the top 16 tokens from each before a final 16-way shortlist.
constexpr int K = 16, Stripes = 128;
template <bool Merge> __global__ void shortlist(const float *logits, const Best *partial, Best *result) {
    constexpr unsigned count = Merge ? Stripes * K : V;
    constexpr unsigned blocks = Merge ? 1 : Stripes;
    unsigned t = threadIdx.x, r = blockIdx.y;
    constexpr int Items = (count + 256 * blocks - 1) / (256 * blocks);
    Best keys[Items];
#pragma unroll
    for (int i = 0; i < Items; i++) {
        unsigned id = (i * blocks + blockIdx.x) * 256 + t;
        Best v = {-CUDART_INF_F, V};
        if (id < count) {
            if constexpr (Merge)
                v = partial[r * count + id];
            else
                v = {logits[r * V + id], id};
        }
        keys[i] = v;
    }
    __shared__ unsigned winner;
    for (int k = 0; k < K; k++) {
        Best v = {-CUDART_INF_F, V};
#pragma unroll
        for (int i = 0; i < Items; i++)
            v = better(v, keys[i]);
        Best best = max_block(v);
        if (!t) {
            result[(r * blocks + blockIdx.x) * K + k] = best;
            winner = best.id;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; i++)
            if (keys[i].id == winner)
                keys[i] = {-CUDART_INF_F, V};
        __syncthreads();
    }
}
__global__ void selector_hidden(const BF *weights, Temp *t) {
    unsigned i = blockIdx.x * 8 + threadIdx.x / 32, r = blockIdx.y, lane = threadIdx.x % 32;
    float acc = 0;
    for (int j = lane; j < D; j += 32)
        acc += float(weights[i * D + j]) * t[r].norm[j];
    float a = sum(acc);
    if (!lane)
        t[r].gate[i] = a;
}
__global__ void choose(Temp *t, const Best *candidates, unsigned *ids, unsigned anchor, unsigned n,
                       const BF *pred, const BF *succ) {
    unsigned lane = threadIdx.x % 32, k = threadIdx.x / 32;
    __shared__ unsigned previous;
    __shared__ Best scores[K];
    if (!threadIdx.x)
        previous = ids[0] = anchor;
    __syncthreads();
    for (unsigned r = 1; r < n; r++) {
        Best v = candidates[r * K + k];
        float a = 0;
        if (v.id < V) {
#pragma unroll
            for (int j = lane; j < 256; j += 32)
                a += float(pred[previous * 256 + j]) * t[r].gate[j] * float(succ[v.id * 256 + j]);
        }
        float score = sum(a) + v.value;
        if (!lane)
            scores[k] = {score, v.id};
        __syncthreads();
        if (!threadIdx.x) {
            Best best = scores[0];
            for (int i = 1; i < K; i++)
                best = better(best, scores[i]);
            previous = ids[r] = best.id < V ? best.id : Mask;
        }
        __syncthreads();
    }
}
template <int B> float *head_scores(Workspace *w, Matrix head, const BF *weight) {
    auto t = w->rows;
    norm<<<B, 256>>>(t->x, weight, t->norm, false, false);
    pack_inputs<B><<<dim3(D / 512, B), 128>>>(t->norm, w->scratch);
    static_assert((V + D) * B <= Scratch);
    auto output = w->scratch + D * B;
    project<D, B, 1, V><<<V / 8, 256>>>(head, w->scratch, output);
    return output;
}
template <int B> void head_ids(Workspace *w, Matrix head, const BF *weight, unsigned *dest) {
    auto output = head_scores<B>(w, head, weight);
    best_chunk<<<dim3(Groups, B), 256>>>(output, w->partial);
    best_token<<<B, 256>>>(w->partial, dest);
}
__global__ void verify(unsigned *ids, const unsigned *draft, int n) {
    for (int i = 1; i < n; i++) {
        if (ids[i - 1] != draft[i]) {
            for (int j = i; j < n; j++)
                ids[j] = ~0u;
            break;
        }
    }
}
template <int B>
void propose(Workspace *w, Matrix embedding, Matrix head, const Weights &weights, const Block *blocks,
             unsigned pos, unsigned anchor) {
    auto t = w->rows;
    for (int i = 0; i < B; i++)
        embed<<<D / 256, 256>>>(embedding, i ? Mask : anchor, t[i].x);
    const unsigned n = min(pos, unsigned(Window)) + B;
    for (int i = 0; i < 5; i++) {
        const auto &l = blocks[i];
        prepare<B>(w, l.attention, l.input);
        project_rows<D, A, B>(l.q, w->scratch, t->q);
        store_kv<B>(w, l, pos, B, true);
        auto kv = l.kv + (pos + B - n) * 2048;
        draft_scores<<<dim3(n, 32, B), 128>>>(t, kv, w->scratch);
        draft_attention<<<dim3(32, B), 128>>>(t, kv, n, w->scratch);
        pack_inputs<B><<<dim3(A / 512, B), 128>>>(t->mix, w->scratch);
        project_rows<A, D, B>(l.o, w->scratch, t->tmp);
        convolve<true><<<dim3(D / 256, B), 256>>>(t, l.attention.base);
        prepare<B>(w, l.mlp, l.post);
        project_rows<D, F, B>(l.up, w->scratch, t->up);
        project_rows<D, F, B>(l.mul, w->scratch, t->mul);
        swiglu<<<dim3(F / 256, B), 256>>>(t);
        pack_inputs<B><<<dim3(F / 512, B), 128>>>(t->up, w->scratch);
        project_rows<F, D, B>(l.down, w->scratch, t->tmp);
        convolve<true><<<dim3(D / 256, B), 256>>>(t, l.mlp.base);
    }
    auto logits = head_scores<B>(w, head, weights.norm);
    auto partial = reinterpret_cast<Best *>(w->scratch);
    static_assert(Stripes * K * 2 <= D);
    shortlist<false><<<dim3(Stripes, B), 256>>>(logits, nullptr, partial);
    shortlist<true><<<dim3(1, B), 256>>>(nullptr, partial, w->partial);
    selector_hidden<<<dim3(32, B), 256>>>(weights.projection, t);
    choose<<<1, K * 32>>>(t, w->partial, w->draft, anchor, B, weights.pred, weights.succ);
}
template <int B>
void run(Workspace *w, Matrix embedding, Matrix head, const Layer *layers, const BF *norm,
         const Weights &weights, const Block *blocks, float *features, unsigned pos, unsigned anchor) {
    propose<B>(w, embedding, head, weights, blocks, pos, anchor);
    forward<B>(w, embedding, layers, nullptr, pos, features);
    head_ids<B>(w, head, norm, w->ids);
    verify<<<1, 1>>>(w->ids, w->draft, B);
}
} // namespace mgdraft
extern "C" int muse_draft(Workspace *w, const Matrix *embedding, const Matrix *head, const Layer *layers,
                          const __nv_bfloat16 *norm, const mgdraft::Weights *weights,
                          const mgdraft::Block *blocks, float *features, unsigned prev, unsigned pos,
                          unsigned anchor, unsigned width, unsigned *out) {
    using namespace mgdraft;
    unsigned start = std::max(prev, pos > Window ? pos - Window : 0u);
    while (start < pos) {
        unsigned n = pos - start >= 12 ? 12 : std::min(8u, pos - start);
        if (n == 1)
            context<1>(w, *weights, blocks, features, start, n);
        else if (n == 2)
            context<2>(w, *weights, blocks, features, start, n);
        else if (n <= 4)
            context<4>(w, *weights, blocks, features, start, n);
        else if (n == 12)
            context<12>(w, *weights, blocks, features, start, n);
        else
            context<8>(w, *weights, blocks, features, start, n);
        start += n;
    }
#define RUN(B) run<B>(w, *embedding, *head, layers, norm, *weights, blocks, features, pos, anchor)
    if (width == 12)
        RUN(12);
    else if (width == 8)
        RUN(8);
    else if (width == 4)
        RUN(4);
    else if (width == 2)
        RUN(2);
    else
        return cudaErrorInvalidValue;
#undef RUN
    if (auto e = cudaGetLastError())
        return e;
    return cudaMemcpy(out, w->ids, width * sizeof(unsigned), cudaMemcpyDeviceToHost);
}

// Test hook. The verification kernel leaves uncapped target scores in scratch.
extern "C" int muse_copy_verified(Workspace *w, unsigned width, unsigned row, float *out) {
    if (row >= width || width > Batch)
        return cudaErrorInvalidValue;
    auto logits = w->scratch + width * D + row * V;
    cap<<<Groups, 256>>>(logits);
    return cudaMemcpy(out, logits, V * sizeof(float), cudaMemcpyDeviceToHost);
}
