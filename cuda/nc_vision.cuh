// Mistral 5 Nano Pixtral tower. See the reference implementation:
// https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/model_executor/models/pixtral.py
// BF16 checkpoint weights, FP32 activations. One image at a time. The
// temporary weights and all activations fit into the idle prompt scratch.
namespace nc_vision {
constexpr int D = 2048, H = 128, Heads = 16, Stripe = 256;
using B = __nv_bfloat16;

// 64x64 product per CTA, 4x4 output fragment per thread. Attention heads
// use independent batches. Only PV reads its right operand without transposing.
template <class T, bool PV = false>
__global__ void gemm(const float *a, const T *b, float *c, int m, int n, int k, int lda, int ldb, int ldc,
                     int sa, int sb, int sc, bool add) {
    __shared__ float x[64][17], y[16][65];
    int i = threadIdx.x / 16, j = threadIdx.x % 16, row = blockIdx.y * 64, col = blockIdx.x * 64;
    a += blockIdx.z * sa;
    b += blockIdx.z * sb;
    c += blockIdx.z * sc;
    float sums[4][4] = {};
    for (int p = 0; p < k; p += 16) {
#pragma unroll
        for (int u = 0; u < 64; u += 16) {
            int r = u + i;
            x[r][j] = row + r < m && p + j < k ? a[(row + r) * lda + p + j] : 0;
            if constexpr (PV)
                y[i][u + j] = p + i < k && col + u + j < n ? b[(p + i) * ldb + col + u + j] : 0;
            else
                y[j][r] = col + r < n && p + j < k ? float(b[(col + r) * ldb + p + j]) : 0;
        }
        __syncthreads();
#pragma unroll
        for (int l = 0; l < 16; l++)
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int s = 0; s < 4; s++)
                    sums[r][s] += x[i + r * 16][l] * y[l][j + s * 16];
        __syncthreads();
    }
    for (int r = 0; r < 4; r++)
        for (int s = 0; s < 4; s++) {
            int u = row + i + r * 16, v = col + j + s * 16;
            if (u < m && v < n)
                c[u * ldc + v] = sums[r][s] + (add ? c[u * ldc + v] : 0.f);
        }
}
void linear(const float *x, const B *w, float *out, int m, int n, int k, bool add = false) {
    gemm<<<dim3((n + 63) / 64, (m + 63) / 64), 256>>>(x, w, out, m, n, k, k, k, n, 0, 0, 0, add);
}
template <bool Max = false> __device__ float reduce(float x, float *buf) {
    int i = threadIdx.x;
    buf[i] = x;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (i < k)
            buf[i] = Max ? fmaxf(buf[i], buf[i + k]) : buf[i] + buf[i + k];
        __syncthreads();
    }
    float result = buf[0];
    __syncthreads();
    return result;
}
__global__ void rms(const float *in, const B *w, float *out) {
    __shared__ float buf[256];
    in += blockIdx.x * D;
    out += blockIdx.x * D;
    float s = 0;
    for (int i = threadIdx.x; i < D; i += 256)
        s += in[i] * in[i];
    float scale = rsqrtf(reduce(s, buf) / D + 1e-5f);
    for (int i = threadIdx.x; i < D; i += 256)
        out[i] = in[i] * scale * float(w[i]);
}
__global__ void rotate(float *q, float *k, int width) {
    int row = blockIdx.x, i = threadIdx.x, t = i % 64;
    int axis = t < 32 ? row / width : row % width;
    float sn, cs;
    sincosf(axis * powf(10000.f, -float(2 * (t % 32) + (t >= 32)) / 64.f), &sn, &cs);
    for (int j = row * D + 2 * i; j < (row + 1) * D; j += 512) {
        float a = q[j], b = q[j + 1], c = k[j], d = k[j + 1];
        q[j] = a * cs - b * sn;
        q[j + 1] = b * cs + a * sn;
        k[j] = c * cs - d * sn;
        k[j + 1] = d * cs + c * sn;
    }
}
__global__ void softmax(float *scores, int n) {
    __shared__ float buf[256];
    scores += blockIdx.x * n;
    float mx = -CUDART_INF_F;
    for (int i = threadIdx.x; i < n; i += 256)
        mx = fmaxf(scores[i], mx);
    mx = reduce<true>(mx, buf);
    float z = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        scores[i] = expf((scores[i] - mx) * 0.08838834764831845f);
        z += scores[i];
    }
    float inv = 1.f / reduce(z, buf);
    for (int i = threadIdx.x; i < n; i += 256)
        scores[i] *= inv;
}
__global__ void silu(float *g, const float *u) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float x = g[i];
    g[i] = x / (1.f + expf(-x)) * u[i];
}
__global__ void merge(const float *x, float *out, int width) {
    int r = blockIdx.x;
    int src = (r / (width / 2) * 2 * width + r % (width / 2) * 2) * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        for (int j = 0; j < 4; j++)
            out[(r * D + i) * 4 + j] = x[src + (j / 2 * width + j % 2) * D + i];
    }
}
__global__ void gelu(float *x) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = x[i];
    x[i] = .5f * v * (1.f + tanhf(.7978845608f * (v + .044715f * v * v * v)));
}
// Each stage consumes a contiguous bank uploaded by the Rust loader. Layout
// of workspace in units of n*D: residual, norm, Q/K/V, output, scores (2).
extern "C" int nc_vision_stage(int stage, int n, int width, const B *w, float *x, float *out) {
    if (n < 4 || n > 12100 || width < 2 || width > 110 || width % 2 || n % (2 * width) || stage < 0 ||
        stage > 31)
        return cudaErrorInvalidValue;
    int span = n * D;
    auto tmp = x + span;
    if (stage == 0) {
        linear(tmp, w, x, n, D, 588);
        rms<<<n, 256>>>(x, w + D * 588, x);
    } else if (stage == 31) {
        rms<<<n, 256>>>(x, w, tmp);
        w += D;
        merge<<<n / 4, 256>>>(tmp, x, width);
        linear(x, w, tmp, n / 4, D, 4 * D);
        w += 4 * D * D;
        linear(tmp, w, x, n / 4, 3072, D);
        w += 3072 * D;
        gelu<<<n / 4 * 12, 256>>>(x);
        linear(x, w, out, n / 4, 3072, 3072);
    } else {
        float *q = x + 2 * span, *k = x + 3 * span, *v = x + 4 * span, *z = x + 5 * span, *p = x + 6 * span;
        rms<<<n, 256>>>(x, w, tmp);
        w += D;
        linear(tmp, w, q, n, D, D);
        w += D * D;
        linear(tmp, w, k, n, D, D);
        w += D * D;
        linear(tmp, w, v, n, D, D);
        w += D * D;
        rotate<<<n, 256>>>(q, k, width);
        for (int row = 0; row < n; row += Stripe) {
            int m = n - row < Stripe ? n - row : Stripe;
            gemm<<<dim3((n + 63) / 64, (m + 63) / 64, Heads), 256>>>(q + row * D, k, p, m, n, H, D, D, n, H,
                                                                     H, m * n, false);
            softmax<<<m * Heads, 256>>>(p, n);
            gemm<float, true><<<dim3(2, (m + 63) / 64, Heads), 256>>>(p, v, z + row * D, m, H, n, n, D, D,
                                                                      m * n, H, H, false);
        }
        linear(z, w, x, n, D, D, true);
        w += D * D;
        rms<<<n, 256>>>(x, w, tmp);
        w += D;
        linear(tmp, w, q, n, 3 * D, D);
        w += 3 * D * D;
        linear(tmp, w, z, n, 3 * D, D);
        w += 3 * D * D;
        silu<<<span * 3 / 256, 256>>>(q, z);
        linear(q, w, x, n, D, 3 * D, true);
    }
    return cudaGetLastError();
}
} // namespace nc_vision
