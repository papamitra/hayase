#pragma once
#include <cmath>

namespace {
constexpr int Dim = 64, Hidden = 172, Layers = 5, Heads = 8;
constexpr int Head = 8, Kv = 32, Context = 512, Vocab = 512;

__device__ float dot(const float* a, const float* b, int size) {
    float sum = 0;
    for (int i = 0; i < size; ++i) sum += a[i] * b[i];
    return sum;
}

__device__ void norm(float* out, const float* x, const float* weight) {
    __shared__ float scale;
    if (threadIdx.x == 0) scale = rsqrtf(dot(x, x, Dim) / Dim + 1e-5f);
    __syncthreads();
    int i = threadIdx.x;
    if (i < Dim) out[i] = x[i] * scale * weight[i];
    __syncthreads();
}

__device__ void rope(float* vector, int pair, int position) {
    int i = pair * 2;
    float sin, cos;
    sincosf(position * powf(10000.f, -float(i % Head) / Head), &sin, &cos);
    float a = vector[i], b = vector[i + 1];
    vector[i] = a * cos - b * sin;
    vector[i + 1] = a * sin + b * cos;
}

__global__ void forward(const float* weights, float* cache, float* logits,
                        int token, int position) {
    const float* an = weights + Vocab * Dim;
    const float* wq = an + Layers * Dim;
    const float* wk = wq + Layers * Dim * Dim;
    const float* wv = wk + Layers * Kv * Dim;
    const float* wo = wv + Layers * Kv * Dim;
    const float* fn = wo + Layers * Dim * Dim;
    const float* w1 = fn + Layers * Dim;
    const float* w2 = w1 + Layers * Hidden * Dim;
    const float* w3 = w2 + Layers * Dim * Hidden;
    const float* final_norm = w3 + Layers * Hidden * Dim;

    __shared__ float x[Dim], normalized[Dim], query[Dim], attended[Dim], hidden[Hidden];
    int i = threadIdx.x;
    if (i < Dim) x[i] = weights[token * Dim + i];
    __syncthreads();

    for (int layer = 0; layer < Layers; ++layer) {
        float* keys = cache + layer * Context * Kv;
        float* values = cache + Layers * Context * Kv + layer * Context * Kv;
        float* key = keys + position * Kv;
        float* value = values + position * Kv;
        norm(normalized, x, an + layer * Dim);
        if (i < Dim) query[i] = dot(wq + (layer * Dim + i) * Dim, normalized, Dim);
        if (i < Kv) {
            key[i] = dot(wk + (layer * Kv + i) * Dim, normalized, Dim);
            value[i] = dot(wv + (layer * Kv + i) * Dim, normalized, Dim);
        }
        __syncthreads();
        if (i < Dim / 2) rope(query, i, position);
        if (i < Kv / 2) rope(key, i, position);
        __syncthreads();

        // One thread per head uses online softmax to avoid storing all scores.
        if (i < Heads) {
            int offset = (i / 2) * Head;
            float maximum = -INFINITY, total = 0, acc[Head] = {};
            for (int t = 0; t <= position; ++t) {
                float score = dot(query + i * Head, keys + t * Kv + offset, Head)
                              * rsqrtf(float(Head));
                float next = fmaxf(maximum, score);
                float retain = expf(maximum - next), add = expf(score - next);
                total = total * retain + add;
                for (int j = 0; j < Head; ++j)
                    acc[j] = acc[j] * retain + add * values[t * Kv + offset + j];
                maximum = next;
            }
            for (int j = 0; j < Head; ++j) attended[i * Head + j] = acc[j] / total;
        }
        __syncthreads();
        if (i < Dim) x[i] += dot(wo + (layer * Dim + i) * Dim, attended, Dim);
        __syncthreads();

        norm(normalized, x, fn + layer * Dim);
        if (i < Hidden) {
            float gate = dot(w1 + (layer * Hidden + i) * Dim, normalized, Dim);
            float up = dot(w3 + (layer * Hidden + i) * Dim, normalized, Dim);
            hidden[i] = (gate / (1.f + expf(-gate))) * up;
        }
        __syncthreads();
        if (i < Dim) x[i] += dot(w2 + (layer * Dim + i) * Hidden, hidden, Hidden);
        __syncthreads();
    }
    norm(normalized, x, final_norm);
    logits[i] = dot(weights + i * Dim, normalized, Dim);
}
}
