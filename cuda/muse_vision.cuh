// Muse-Glimmer still images, raster order. Reference layouts:
// https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py
namespace vision {
constexpr int C = 1536, H = 8960, Max = 4 * 4096;
using BF = __nv_bfloat16;
struct Norm {
    const BF *weight, *bias;
};
struct Linear {
    const void *weight;
    const unsigned char *scale;
    const float *global;
    const BF *bias;
};
struct Layer {
    Norm first, second;
    Linear q, k, v, o, up, down;
};
struct Model {
    Norm pre, post;
    const BF *positions;
    Linear patch, fc1, fc2, projection;
};
struct Work {
    float weights[4096 * 6656], x[Max * C], norm[Max * C], q[Max * C], k[Max * C], v[Max * C], tmp[Max * H];
};
__global__ void unpack(Linear l, float *w, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    if (!l.scale)
        w[i] = float(static_cast<const BF *>(l.weight)[i]);
    else if (l.global) {
        unsigned word = static_cast<const unsigned char *>(l.weight)[i / 2];
        auto pair = __half22float2(__nv_cvt_fp4x2_to_halfraw2(word, __NV_E2M1));
        w[i] = (i % 2 ? pair.y : pair.x) * float(reinterpret_cast<const __nv_fp8_e4m3 *>(l.scale)[i / 16]) *
               l.global[0];
    } else {
        float value = float(static_cast<const __nv_fp8_e4m3 *>(l.weight)[i]);
        w[i] = ldexpf(value, int(l.scale[i / 32]) - 127);
    }
}
__global__ void finish(float *y, const BF *bias, int width, int count, bool gelu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    float a = y[i] + (bias ? float(bias[i % width]) : 0.f);
    y[i] = gelu ? 0.5f * a * (1 + erff(a * 0.70710678118f)) : a;
}
struct Product {
    Work *w;
    cublasHandle_t handle;
    bool failed = false;
    void operator()(Linear l, const float *x, float *y, int n, int in, int out, bool gelu = false,
                    bool add = false) {
        if (failed)
            return;
        unpack<<<(in * out + 255) / 256, 256>>>(l, w->weights, in * out);
        float alpha = 1, beta = add ? 1 : 0;
        failed = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, w->weights, CUDA_R_32F,
                              in, x, CUDA_R_32F, in, &beta, y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F_FAST_TF32,
                              CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS;
        if (l.bias || gelu)
            finish<<<(n * out + 255) / 256, 256>>>(y, l.bias, out, n * out, gelu);
    }
};
__global__ void position(float *x, const BF *table, int h, int w) {
    int p = blockIdx.x;
    float a = ((p / w) + 0.5f) * 32 / h - 0.5f, b = ((p % w) + 0.5f) * 32 / w - 0.5f;
    for (int c = threadIdx.x; c < C; c += 256) {
        float v = 0;
        for (int y = int(floorf(a)); y <= int(floorf(a)) + 1; y++)
            for (int j = int(floorf(b)); j <= int(floorf(b)) + 1; j++)
                if (y >= 0 && y < 32 && j >= 0 && j < 32)
                    v += float(table[(32 * y + j) * C + c]) * (1 - fabsf(a - y)) * (1 - fabsf(b - j));
        x[p * C + c] += v;
    }
}
__global__ void normalize(const float *x, float *y, Norm l) {
    x += blockIdx.x * C;
    y += blockIdx.x * C;
    float a = 0, b = 0;
    for (int i = threadIdx.x; i < C; i += 256)
        a += x[i];
    float mean = muse::reduce(a) / C;
    __syncthreads();
    for (int i = threadIdx.x; i < C; i += 256)
        b += (x[i] - mean) * (x[i] - mean);
    float inv = rsqrtf(muse::reduce(b) / C + 1.e-5f);
    for (int i = threadIdx.x; i < C; i += 256)
        y[i] = (x[i] - mean) * inv * float(l.weight[i]) + float(l.bias[i]);
}
__global__ void rotate(float *q, float *k, int width) {
    int p = blockIdx.x, j = threadIdx.x % 48;
    float f = (1 + (j < 24 ? p % width : p / width)) * powf(10000.f, -float(j % 24) / 24);
    float s, c;
    sincosf(f, &s, &c);
    int i = p * C + threadIdx.x / 48 * 96 + j;
    float a = q[i], b = q[i + 48];
    q[i] = a * c - b * s;
    q[i + 48] = b * c + a * s;
    a = k[i];
    b = k[i + 48];
    k[i] = a * c - b * s;
    k[i + 48] = b * c + a * s;
}
// One warp per query and head. Online softmax avoids quadratic scratch.
// https://arxiv.org/abs/2205.14135 (online normalization only).
__global__ void attend(Work *w, int h, int width, bool full) {
    int p = blockIdx.x, lane = threadIdx.x % 32;
    int i = (blockIdx.y * 4 + threadIdx.x / 32) * 96 + lane;
    int y0 = full ? 0 : p / width / 32 * 32, x0 = full ? 0 : p % width / 32 * 32;
    int y1 = full ? h : min(h, y0 + 32), x1 = full ? width : min(width, x0 + 32);
    float q[3], o[3] = {}, peak = -CUDART_INF_F, z = 0;
    for (int j = 0; j < 3; j++)
        q[j] = w->q[p * C + i + j * 32];
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            int base = (y * width + x) * C + i;
            float a = 0;
            for (int j = 0; j < 3; j++)
                a += q[j] * w->k[base + j * 32];
            for (int d = 16; d; d /= 2)
                a += __shfl_xor_sync(~0u, a, d);
            a *= rsqrtf(96.f);
            float next = fmaxf(a, peak), u = __expf(peak - next), v = __expf(a - next);
            z = z * u + v;
            peak = next;
            for (int j = 0; j < 3; j++)
                o[j] = o[j] * u + v * w->v[base + j * 32];
        }
    for (int j = 0; j < 3; j++)
        w->norm[p * C + i + j * 32] = o[j] / z;
}
__global__ void merge(const float *x, float *y, int width) {
    int p = blockIdx.x;
    int top = p / (width / 2) * 2 * width + p % (width / 2) * 2;
    for (int i = threadIdx.x; i < C; i += 256)
        for (int j = 0; j < 4; j++)
            y[(p * C + i) * 4 + j] = x[(top + (j / 2) * width + j % 2) * C + i];
}
extern "C" size_t muse_vision_size() { return sizeof(Work); }
extern "C" int muse_vision_init(cublasHandle_t *handle) { return cublasCreate(handle); }
extern "C" int muse_image(Work *w, cublasHandle_t handle, const Model *m, const Layer *layers,
                          const float *pixels, int h, int width, float *out) {
    if (h <= 0 || width <= 0 || h % 2 || width % 2 || h > Max / width)
        return cudaErrorInvalidValue;
    int n = h * width;
    if (auto e = cudaMemcpy(w->tmp, pixels, n * 1176 * sizeof(float), cudaMemcpyHostToDevice))
        return e;
    Product mul{w, handle};
    mul(m->patch, w->tmp, w->x, n, 1176, C);
    position<<<n, 256>>>(w->x, m->positions, h, width);
    normalize<<<n, 256>>>(w->x, w->x, m->pre);
    for (int i = 0; i < 50; i++) {
        auto &l = layers[i];
        normalize<<<n, 256>>>(w->x, w->norm, l.first);
        mul(l.q, w->norm, w->q, n, C, C);
        mul(l.k, w->norm, w->k, n, C, C);
        mul(l.v, w->norm, w->v, n, C, C);
        rotate<<<n, 768>>>(w->q, w->k, width);
        attend<<<dim3(n, 4), 128>>>(w, h, width, i % 4 == 3 || i == 49);
        mul(l.o, w->norm, w->x, n, C, C, false, true);
        normalize<<<n, 256>>>(w->x, w->norm, l.second);
        mul(l.up, w->norm, w->tmp, n, C, H, true);
        mul(l.down, w->tmp, w->x, n, H, C, false, true);
    }
    normalize<<<n, 256>>>(w->x, w->norm, m->post);
    merge<<<n / 4, 256>>>(w->norm, w->x, width);
    mul(m->fc1, w->x, w->tmp, n / 4, 6144, 4096, true);
    mul(m->fc2, w->tmp, w->norm, n / 4, 4096, 4096, true);
    mul(m->projection, w->norm, out, n / 4, 4096, 6656);
    return mul.failed ? cudaErrorUnknown : cudaGetLastError();
}
} // namespace vision
