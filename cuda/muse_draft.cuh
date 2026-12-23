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
template <int B> __global__ void pack_context(const float *features, unsigned start, unsigned n, float *out) {
    unsigned i = threadIdx.x, r = blockIdx.y;
    reinterpret_cast<float4 *>(out)[blockIdx.x * 128 * B + ((i % 4) * B + r) * 32 + i / 4] =
        reinterpret_cast<const float4 *>(features)[((start + min(r, n - 1)) % Ring) * Features / 4 + blockIdx.x * 128 + i];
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
    // The projection writes consecutive rows into a padded tail. Commit
    // wrapped keys and values to their final slots; RoPE uses absolute time.
    if (!query && start % Ring + r >= Ring) {
        float *dst = x - Ring * 2048;
        dst[KV + i] = x[KV + i];
        dst[KV + i + 64] = x[KV + i + 64];
        x = dst;
    }
    x[i] = a * c - b * s;
    x[i + 64] = b * c + a * s;
}
template <int B> void store_kv(Workspace *w, const Block &l, unsigned pos, int n, bool query) {
    static_assert(B <= 64);
    unsigned slot = pos % Ring;
    float *k = l.kv + slot * 2048;
    if constexpr (B == 8 || B == 16) {
        constexpr int tiles = B / 8;
        project<D, 8, 4, 2048, true, tiles><<<KV / 8 * tiles, 64>>>(l.k, w->scratch, k);
        project<D, 8, 4, 2048, true, tiles><<<KV / 8 * tiles, 64>>>(l.v, w->scratch, k + KV);
    } else if constexpr (B >= 16) {
        constexpr int tiles = B / 8;
        project<D, 8, 8, 2048, true, tiles><<<KV / 32 * tiles, 128>>>(l.k, w->scratch, k);
        project<D, 8, 8, 2048, true, tiles><<<KV / 32 * tiles, 128>>>(l.v, w->scratch, k + KV);
    } else {
        project<D, B, 1, 2048><<<KV / 8, 256>>>(l.k, w->scratch, k);
        project<D, B, 1, 2048><<<KV / 8, 256>>>(l.v, w->scratch, k + KV);
    }
    rotate<<<dim3(query ? 40 : 8, n), 64>>>(w->rows, k, l.qn, l.kn, pos);
}
// Only new, verified target states are committed. Padded slots and rejected
// proposals are overwritten on the next call before they can be attended to.
template <int B>
void context(Workspace *w, const Weights &weights, const Block *blocks, const float *features,
             unsigned start, unsigned n) {
    pack_context<B><<<dim3(Features / 512, B), 128>>>(features, start, n, w->scratch);
    static_assert(B * Features <= Scratch);
    if constexpr (B >= 16)
        project<Features, 8, 8, sizeof(Temp) / 4, true, B / 8>
            <<<D / 32 * (B / 8), 128>>>(weights.fc, w->scratch, w->rows->tmp);
    else if constexpr (B == 12)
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
__global__ void draft_attention(Temp *t, const float *kv, unsigned start, unsigned n, const float *dots) {
    unsigned h = blockIdx.x, i = threadIdx.x, r = blockIdx.y;
    dots += (r * 32 + h) * n;
    float a = 0, z = 0, peak = -CUDART_INF_F;
    for (unsigned j = 0; j < n; j++) {
        float score = dots[j], p = fmaxf(peak, score), u = expf(peak - p), v = expf(score - p);
        a = a * u + kv[((start + j) % Ring) * 2048 + KV + (h / 4) * 128 + i] * v;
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
// Only the assistant screens the vocabulary. Keep the original row stride
// during screening, then rescore each stripe's winners with every channel.
// Verification always computes the main model's full vocabulary.
__global__ void rescore(Matrix head, const Temp *t, Best *partial) {
    unsigned r = blockIdx.y;
    Best &entry = partial[r * Stripes * K + blockIdx.x * 8 + threadIdx.x / 32];
    unsigned id = entry.id;
    if (id < V)
        project_tile<D, 1, 1, 1, false, 1>(head, t[r].norm, &entry.value, 0, id);
}

template <int B, int Used = D> float *head_scores(Workspace *w, Matrix head, const BF *weight) {
    auto t = w->rows;
    norm<<<B, 256>>>(t->x, weight, t->norm, false, false);
    pack_inputs<B><<<dim3(D / 512, B), 128>>>(t->norm, w->scratch);
    static_assert((V + D) * B <= Scratch);
    auto output = w->scratch + D * B;
    if constexpr (B == 16)
        project<D, 8, 8, V, true, 2, Used><<<V / 16, 128>>>(head, w->scratch, output);
    else if constexpr (B == 8)
        project<D, 8, 4, V, true, 1, Used><<<V / 16, 128>>>(head, w->scratch, output);
    else
        project<D, B, 1, V><<<V / 8, 256>>>(head, w->scratch, output);
    return output;
}
template <int B> void head_ids(Workspace *w, Matrix head, const BF *weight, unsigned *dest) {
    auto output = head_scores<B>(w, head, weight);
    best_chunk<<<dim3(Groups, B), 256>>>(output, w->partial);
    best_token<<<B, 256>>>(w->partial, dest);
}
// Expand one node at a time. Rank complete paths by the sum of conditional
// log probabilities plus a small per-edge bonus. This counteracts the
// tendency for shallow alternatives to crowd out longer continuations.
__global__ void branch(Temp *t, const Best *top, unsigned *ids, unsigned anchor, unsigned n,
                       const BF *pred, const BF *succ, Tree *tree, unsigned pos, float bonus) {
    const unsigned lane = threadIdx.x % 32, k = threadIdx.x / 32;
    __shared__ float score[K], frontier[Batch * K], path_score[Batch];
    if (!threadIdx.x) {
        // Verification graphs read the current position from this session's
        // tree rather than reusing the scalar recorded during capture.
        tree->position = pos;
        ids[0] = anchor;
        tree->depth[0] = tree->path[0][0] = 0;
        path_score[0] = 0;
    }
    __syncthreads();
    for (unsigned node = 0; node + 1 < n; node++) {
        unsigned r = tree->depth[node] + 1;
        Best v = top[r * K + k];
        float a = 0;
        if (v.id < V) {
#pragma unroll
            for (int j = lane; j < 256; j += 32)
                a += float(pred[ids[node] * 256 + j]) * t[r].gate[j] * float(succ[v.id * 256 + j]);
        }
        // Temper the assistant's predecessor correction relative to its
        // vocabulary score. The target still uses a full greedy comparison.
        float edge = (0.8f * sum(a) + v.value) / 1.5f;
        if (!lane)
            score[k] = isfinite(edge) ? edge : -1.e20f;
        __syncthreads();
        if (!k) {
            float x = lane < K ? score[lane] : -CUDART_INF_F;
            float hi = x;
            for (int s = 16; s; s /= 2)
                hi = fmaxf(hi, __shfl_xor_sync(~0u, hi, s));
            float z = logf(sum(expf(x - hi)));
            if (lane < K)
                frontier[node * K + lane] = path_score[node] + (x - hi) - z + bonus;
            __syncwarp();
            Best best = {-CUDART_INF_F, V};
            for (unsigned i = lane; i < (node + 1) * K; i += 32)
                best = better(best, {frontier[i], i});
            for (int s = 16; s; s /= 2)
                best = better(best,
                              {__shfl_down_sync(~0u, best.value, s), __shfl_down_sync(~0u, best.id, s)});
            if (!lane) {
                unsigned parent = best.id / K, child = node + 1;
                unsigned depth = tree->depth[parent] + 1;
                auto choice = top[depth * K + best.id % K];
                ids[child] = choice.id < V ? choice.id : Mask;
                frontier[best.id] = -CUDART_INF_F;
                path_score[child] = best.value;
                tree->parent[child] = parent;
                tree->depth[child] = depth;
                for (unsigned i = 0; i < depth; i++)
                    tree->path[child][i] = tree->path[parent][i];
                tree->path[child][depth] = child;
            }
        }
        __syncthreads();
    }
}

__global__ void follow(Tree *tree, unsigned *ids, const unsigned *draft, unsigned n) {
    unsigned node = 0, count = 0;
    for (;;) {
        // Children are allocated after their parent, so writes cannot
        // overwrite the prediction at a node we have yet to visit.
        unsigned next = ids[node];
        tree->selected[count] = node;
        ids[count++] = next;
        unsigned child = node + 1;
        while (child < n && (tree->parent[child] != node || draft[child] != next))
            child++;
        if (child == n)
            break;
        node = child;
    }
    tree->count = count;
    for (unsigned i = count; i < n; i++)
        ids[i] = ~0u;
}

struct Caches {
    float *layer[52];
};
// One thread owns a fixed feature/channel through the entire copy. The
// source indices are strictly increasing, so this compaction is in-place.
__global__ void compact(Caches kv, float *features, const Tree *tree) {
    const unsigned pos = tree->position;
    const int layer = blockIdx.x;
    const bool cache = layer < 52, local = !cache || layer % 4 != 3;
    auto data = reinterpret_cast<float4 *>(cache ? kv.layer[layer] : features + (layer - 52) * 512);
    data += threadIdx.x;
    const int stride = cache ? 128 : Features / 4;
    for (unsigned i = 1; i < tree->count; i++) {
        unsigned src = pos + tree->selected[i], dst = pos + i;
        if (src != dst)
            data[(local ? dst % Ring : dst) * stride] = data[(local ? src % Ring : src) * stride];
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
        auto kv = l.kv;
        if constexpr (B % 4 == 0) {
            tensor_attention<32, false, true><<<dim3(8, B / 4, 8), 128>>>(
                t, kv, pos + B, false, nullptr, nullptr, w->scratch);
            combine_attention<32, true><<<dim3(32, B), 128>>>(t, w->scratch);
        } else {
            dot8<8, 4, false, true><<<dim3((n + 31) / 32, 8, B), 128>>>(t, kv, pos + B - n, false, w->scratch, n, nullptr);
            draft_attention<<<dim3(32, B), 128>>>(t, kv, pos + B - n, n, w->scratch);
        }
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
    constexpr int channels = B == 8 || B == 16 ? 3072 : D;
    auto logits = head_scores<B, channels>(w, head, weights.norm);
    auto partial = reinterpret_cast<Best *>(w->scratch);
    static_assert(Stripes * K * 2 <= D);
    shortlist<false><<<dim3(Stripes, B), 256>>>(logits, nullptr, partial);
    if constexpr (channels < D)
        rescore<<<dim3(Stripes * K / 8, B), 256>>>(head, t, partial);
    shortlist<true><<<dim3(1, B), 256>>>(nullptr, partial, w->partial);
    selector_hidden<<<dim3(32, B), 256>>>(weights.projection, t);
    // Q8_0 favors unadjusted path probabilities. Keep NVFP4's depth bonus.
    branch<<<1, K * 32>>>(t, w->partial, w->draft, anchor, B, weights.pred, weights.succ,
                          &w->tree, pos, head.global ? 0.2f : 0.f);
}
template <int B>
void verify(Workspace *w, Matrix embedding, Matrix head, const Layer *layers, const BF *norm,
            float *features, unsigned pos, bool tensor) {
    forward<B, true>(w, embedding, layers, nullptr, pos, features, tensor);
    head_ids<B>(w, head, norm, w->ids);
    follow<<<1, 1>>>(&w->tree, w->ids, w->draft, B);
    Caches kv;
    for (int i = 0; i < 52; i++)
        kv.layer[i] = layers[i].kv;
    compact<<<52 + Features / 512, 128>>>(kv, features, &w->tree);
}

// Owned by the Rust session. Full attention changes its launch geometry at 8K.
struct Graphs {
    cudaGraphExec_t exec[2];
    unsigned disabled;
};

template <int B>
cudaError_t run(Workspace *w, Matrix embedding, Matrix head, const Layer *layers, const BF *norm,
                const Weights &weights, const Block *blocks, float *features, unsigned pos,
                unsigned anchor, bool tensor, Graphs *graphs) {
    propose<B>(w, embedding, head, weights, blocks, pos, anchor);
    auto launch = [&] { verify<B>(w, embedding, head, layers, norm, features, pos, tensor); };
    if constexpr (B == 16) {
        if (graphs && !graphs->disabled && !head.global && tensor) {
            if (auto err = cudaGetLastError()) return err;
            auto &exec = graphs->exec[pos >= 8192];
            if (!exec) {
                cudaGraph_t graph = nullptr;
                auto err = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
                if (err == cudaSuccess) {
                    launch();
                    err = cudaStreamEndCapture(cudaStreamPerThread, &graph);
                    if (err == cudaSuccess)
                        err = cudaGraphInstantiate(&exec, graph, 0);
                    if (graph) cudaGraphDestroy(graph);
                }
                if (err != cudaSuccess) {
                    // Capture has not executed the target. Retry eagerly on this
                    // session only. Never repeat a potentially submitted launch.
                    graphs->disabled = 1;
                    cudaGetLastError();
                }
            }
            if (!graphs->disabled) return cudaGraphLaunch(exec, cudaStreamPerThread);
        }
    }
    launch();
    return cudaGetLastError();
}
} // namespace mgdraft
extern "C" void muse_graph_destroy(cudaGraphExec_t exec) {
    cudaGraphExecDestroy(exec);
}
extern "C" int muse_draft(Workspace *w, const Matrix *embedding, const Matrix *head, const Layer *layers,
                          const __nv_bfloat16 *norm, const mgdraft::Weights *weights,
                          const mgdraft::Block *blocks, float *features, unsigned prev, unsigned pos,
                          unsigned anchor, unsigned width, unsigned tensor, mgdraft::Graphs *graphs, unsigned *out) {
    using namespace mgdraft;
    unsigned start = std::max(prev, pos > Window ? pos - Window : 0u);
    while (start < pos) {
        unsigned left = pos - start;
        unsigned n = left >= 64 ? 64 : left >= 16 ? 16 : left >= 12 ? 12 : std::min(8u, left);
        if (n == 1)
            context<1>(w, *weights, blocks, features, start, n);
        else if (n == 2)
            context<2>(w, *weights, blocks, features, start, n);
        else if (n <= 4)
            context<4>(w, *weights, blocks, features, start, n);
        else if (n == 64)
            context<64>(w, *weights, blocks, features, start, n);
        else if (n == 16)
            context<16>(w, *weights, blocks, features, start, n);
        else if (n == 12)
            context<12>(w, *weights, blocks, features, start, n);
        else
            context<8>(w, *weights, blocks, features, start, n);
        start += n;
    }
    cudaError_t status;
#define RUN(B) status = run<B>(w, *embedding, *head, layers, norm, *weights, blocks, features, pos, anchor, tensor != 0, graphs)
    if (width == 16)
        RUN(16);
    else if (width == 12)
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
    if (status != cudaSuccess) return status;
    return cudaMemcpy(out, w->ids, width * sizeof(unsigned), cudaMemcpyDeviceToHost);
}

// Test hook. The verification kernel leaves uncapped target scores in scratch.
extern "C" int muse_copy_verified(Workspace *w, unsigned width, unsigned row, float *out) {
    if (row >= width || width > Batch)
        return cudaErrorInvalidValue;
    auto rc = cudaMemcpy(&row, w->tree.selected + row, sizeof(unsigned), cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess)
        return rc;
    auto logits = w->scratch + width * D + row * V;
    cap<<<Groups, 256>>>(logits);
    return cudaMemcpy(out, logits, V * sizeof(float), cudaMemcpyDeviceToHost);
}
