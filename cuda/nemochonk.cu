// GB10 single-token routing. All buffers are supplied by the model runtime.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>

namespace {
__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

template<int Cols, bool Sigmoid>
__global__ void dense(const __nv_bfloat16* w, const float* x, float* scores) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    float sum = 0;
    #pragma unroll 8
    for (int i = threadIdx.x % 32; i < Cols; i += 32)
        sum = fmaf(__bfloat162float(w[row*Cols+i]), x[i], sum);
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) scores[row] = Sigmoid ? 1.f / (1.f + expf(-sum)) : sum;
}

// Bias affects ranking only. Keep the original sigmoid for normalization.
__global__ void select_routes(const float* scores, const float* bias, int* ids, float* weights) {
    int lane = threadIdx.x;
    float best[16];
    for (int j=0; j<16; ++j) best[j] = scores[j*32+lane] + bias[j*32+lane];
    float denom = 0;
    for (int k=0; k<10; ++k) {
        int id = lane;
        float value = best[0];
        for (int j=1; j<16; ++j)
            if (best[j] > value) { value = best[j]; id = j*32+lane; }
        for (int d=16; d; d>>=1) {
            float v = __shfl_xor_sync(0xffffffff, value, d);
            int i = __shfl_xor_sync(0xffffffff, id, d);
            if (v > value || (v == value && i < id)) { value = v; id = i; }
        }
        if (lane == id % 32) best[id/32] = -CUDART_INF_F;
        if (lane == 0) { ids[k] = id; weights[k] = scores[id]; denom += scores[id]; }
    }
    if (lane == 0)
        for (int k=0; k<10; ++k) weights[k] *= 3.16f / denom;
}

// Interleave four successive bytes for each lane. The scale plane is unchanged.
__global__ void interleave(unsigned char* bank) {
    int lane=threadIdx.x%32;
    unsigned char* p=bank+size_t(blockIdx.y)*(4096*408)+blockIdx.x*1024+(threadIdx.x/32)*128;
    unsigned word=0;
    for(int j=0;j<4;j++) word|=unsigned(p[lane+32*j])<<(8*j);
    __syncwarp();
    reinterpret_cast<unsigned*>(p)[lane]=word;
}
// Four bytes per 8 values, low nibble first. One E8M0 scale per 32.
template<int Rows, int Cols, int Stride=0>
__global__ void project(const unsigned char* bank, const int* ids, const float* x, float* y) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int slot = blockIdx.y;
    if constexpr (Stride) {
        int t=slot/10;
        slot%=10;
        row+=blockIdx.z*gridDim.x*4;
        ids+=t*Stride;
        x+=t*Stride;
        y+=t*Stride;
    }
    const unsigned char* matrix = bank + size_t(ids[slot]) * (4096*408);
    const unsigned char* scale = matrix + Rows*(Cols/2) + row*(Cols/32);
    if constexpr (Cols == 4096) x += slot*Cols;
    float sum = 0;
    for(int base=threadIdx.x%32;base<Cols/2;base+=128) {
        unsigned word=reinterpret_cast<const unsigned*>(matrix+row*(Cols/2))[base/128*32+threadIdx.x%32];
        #pragma unroll
        for(int j=0;j<4;j++) {
            int i=base+j*32;
            unsigned pair=(word>>(8*j))&255;
            // E2M1 values are exactly representable in half. Preserve the FP32 dot order.
            float2 v = __half22float2(__nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1));
            float2 a = reinterpret_cast<const float2*>(x)[i];
            float dot = fmaf(v.y,a.y,__fmul_rn(v.x,a.x));
            unsigned e = scale[i/16];
            float factor = __uint_as_float(e ? e << 23 : 0x00400000u);
            sum = fmaf(dot, factor, sum);
        }
    }
    sum = warp_sum(sum);
    if (threadIdx.x%32 == 0) y[slot*Rows+row] = sum;
}
}

extern "C" int nc_interleave(unsigned char* bank) {
    interleave<<<dim3(1536,512),256>>>(bank);
    return cudaGetLastError();
}
extern "C" int nc_route(const __nv_bfloat16* w, const float* x, const float* bias,
                        float* scratch, int* ids, float* weights) {
    dense<3072,true><<<128,128>>>(w,x,scratch);
    select_routes<<<1,32>>>(scratch,bias,ids,weights);
    return cudaGetLastError();
}
extern "C" int nc_w1(const unsigned char* bank, const int* ids, const float* x, float* y) {
    project<4096,768><<<dim3(1024,10),128>>>(bank,ids,x,y);
    return cudaGetLastError();
}

namespace {
__global__ void activate(float* x) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    float v = 16.f * tanhf(fmaxf(0.f, x[i]) / 16.f);
    x[i] = v*v;
}
__global__ void reduce(const float* parts, const float* weights, float* out) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
    for (int k=0; k<10; ++k) sum = fmaf(parts[k*768+i],weights[k],sum);
    out[i] = sum;
}
}
extern "C" int nc_down(const unsigned char* bank, const int* ids, const float* weights,
                        float* hidden, float* parts, float* out) {
    activate<<<160,256>>>(hidden);
    project<768,4096><<<dim3(192,10),128>>>(bank,ids,hidden,parts);
    reduce<<<3,256>>>(parts,weights,out);
    return cudaGetLastError();
}

namespace {
__global__ void norm(float* x, const __nv_bfloat16* weight) {
    __shared__ float sums[8];
    int i = threadIdx.x;
    float sq = 0;
    for (int j=i; j<768; j+=256) sq = fmaf(x[j], x[j], sq);
    sq = warp_sum(sq);
    if (i%32 == 0) sums[i/32] = sq;
    __syncthreads();
    if (i < 32) {
        float total = warp_sum(i < 8 ? sums[i] : 0.f);
        if (!i) sums[0] = rsqrtf(total/768.f + 1e-5f);
    }
    __syncthreads();
    for (int j=i; j<768; j+=256) x[j] *= sums[0]*__bfloat162float(weight[j]);
}
}
extern "C" int nc_latent_in(const __nv_bfloat16* w, const float* x, float* y) {
    dense<3072,false><<<192,128>>>(w,x,y);
    return cudaGetLastError();
}
extern "C" int nc_latent_out(const __nv_bfloat16* w, const __nv_bfloat16* scale,
                             float* x, float* y) {
    norm<<<1,256>>>(x,scale);
    dense<768,false><<<768,128>>>(w,x,y);
    return cudaGetLastError();
}

// Apply the optional rank-three edit before a dense writer enters the residual.
// Keep checkpoint weights immutable, including block-scaled tensors.
namespace {
__global__ void edit_writer(float* x, const float* basis, const float* strength) {
    __shared__ float partial[3][8];
    unsigned lane = threadIdx.x;
    float sums[3] = {};
    for (int i=lane; i<3072; i+=256)
        for (int j=0; j<3; ++j) sums[j] = fmaf(x[i],basis[3*i+j],sums[j]);
    for (int j=0; j<3; ++j) {
        float v = warp_sum(sums[j]);
        if (lane%32 == 0) partial[j][lane/32] = v;
    }
    __syncthreads();
    if (lane < 96) {
        unsigned j = lane/32;
        float total = warp_sum(lane%32 < 8 ? partial[j][lane%32] : 0.f);
        if (lane%32 == 0) partial[j][0] = total*strength[j];
    }
    __syncthreads();
    for (int i=lane; i<3072; i+=256) {
        float v = x[i];
        for (int j=0; j<3; ++j) v -= basis[3*i+j]*partial[j][0];
        x[i] = v;
    }
}
}
extern "C" int nc_edit(float* x, const float* basis, const float* strength) {
    edit_writer<<<1,256>>>(x,basis,strength);
    return cudaGetLastError();
}
#include "nc_decode.cuh"
