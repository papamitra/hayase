// GB10 single-token routing. All buffers are supplied by the model runtime.
#ifdef __HIP__
#include "../gpu/nc-hip.h"
#else
#define NC_MASK (~0u)
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#endif

namespace {
__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(NC_MASK, x, d);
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
template<int Step=0>
__global__ void select_routes(const float* scores, const float* bias, int* ids, float* weights) {
    unsigned off=blockIdx.y*Step;
    scores+=off; ids+=off; weights+=off;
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
            float v = __shfl_xor_sync(NC_MASK, value, d);
            int i = __shfl_xor_sync(NC_MASK, id, d);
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
// Eight E8M0 scales fit in a word if their range spans at most seven.
// Keep an entire bank in its source layout if any group cannot round-trip.
constexpr int RawBytes=4096*408, CompactBytes=4096*396, Payload=4096*384;
// Only the HIP session uses per-expert device pointers. The standalone
// probe (Runtime=false) and CUDA model keep their flat bank layout.
template<bool Runtime=true,typename T>
__device__ __forceinline__ T* expert_matrix(T* bank,unsigned id,size_t stride){
#ifdef __HIP__
    if constexpr(Runtime)return reinterpret_cast<T* const*>(bank)[id];
#endif
    return bank+id*stride;
}
__global__ void check_scales(const unsigned char* bank,unsigned* invalid) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    const auto p=bank+blockIdx.y*RawBytes+Payload+i*8;
    unsigned lo=255,hi=0;
    for(int k=0;k<8;k++){lo=min(lo,unsigned(p[k]));hi=max(hi,unsigned(p[k]));}
    if(__any_sync(NC_MASK,hi-lo>7) && threadIdx.x%32==0) atomicExch(invalid,1u);
}
__global__ void shrink_scales(const unsigned char* bank,unsigned char* dst) {
    auto src=bank+blockIdx.y*RawBytes;
    auto out=expert_matrix(dst,blockIdx.y,CompactBytes);
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(i<Payload/16) reinterpret_cast<uint4*>(out)[i]=reinterpret_cast<const uint4*>(src)[i];
    if(i<(RawBytes-Payload)/8){
        unsigned lo=255,v[8];
        for(int k=0;k<8;k++){v[k]=src[Payload+i*8+k];lo=min(lo,v[k]);}
        unsigned word=lo<<24;
        for(int k=0;k<8;k++) word|=(v[k]-lo)<<(3*k);
        reinterpret_cast<unsigned*>(out+Payload)[i]=word;
    }
}
extern "C" int nc_check_scales(const unsigned char* bank,unsigned* flag,unsigned* host) {
    if(auto e=cudaMemsetAsync(flag,0,4))return e;
    check_scales<<<dim3(48,512),256>>>(bank,flag);
    if(auto e=cudaGetLastError())return e;
    return cudaMemcpy(host,flag,4,cudaMemcpyDeviceToHost);
}
extern "C" int nc_shrink_scales(const unsigned char* bank,unsigned char* dst) {
    shrink_scales<<<dim3(384,512),256>>>(bank,dst);
    return cudaGetLastError();
}
// Every half warp stores all 16 E2M1 values, including both signed zeros.
// Call from converged warps only. The source lanes come from the low nibbles.
__device__ float2 fp4_pair(unsigned pair) {
#ifdef __HIP__
    constexpr float values[] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    return make_float2((pair&8 ? -1.f:1.f)*values[pair&7],
                       (pair&128 ? -1.f:1.f)*values[(pair>>4)&7]);
#else
    return __half22float2(__nv_cvt_fp4x2_to_halfraw2(pair,__NV_E2M1));
#endif
}
struct Fp4Table {
    float value;
    __device__ Fp4Table() :
        value(fp4_pair(threadIdx.x&15).x) {}
    __device__ __forceinline__ float2 decode(unsigned pair) const {
        return make_float2(__shfl_sync(NC_MASK,value,pair&15),
                           __shfl_sync(NC_MASK,value,(pair>>4)&15));
    }
};
#ifdef __HIP__
// V_PERM selects the two FP16 high bytes from the E2M1 magnitude table.
struct Fp4Perm {
    __device__ __forceinline__ float2 decode(unsigned pair) const {
        unsigned sel=(pair&7u)|((pair&112u)<<4);
        unsigned hi=__builtin_amdgcn_perm(0x46444240u,0x3e3c3800u,sel);
        unsigned bits=__builtin_amdgcn_perm(0,hi,0x01040004u)|((pair&8u)<<12)|((pair&128u)<<24);
        return __half22float2(__halves2half2(__ushort_as_half(bits),__ushort_as_half(bits>>16)));
    }
};
#else
// The low byte of every E2M1 magnitude in binary16 is zero.
// Look up both high bytes, interleave zeros and restore the signs.
struct Fp4Perm {
    __device__ __forceinline__ float2 decode(unsigned pair) const {
        unsigned hi=__byte_perm(0x3e3c3800u,0x46444240u,pair&0x77u);
        unsigned bits=__byte_perm(hi,0,0x1404u)|((pair&8u)<<12)|((pair&128u)<<24);
        return __half22float2(__halves2half2(__ushort_as_half(bits),__ushort_as_half(bits>>16)));
    }
};
#endif
// Exercise each packed byte in every lane, including both signs of zero.
__global__ void check_fp4_table(unsigned* result) {
    Fp4Table fp4;
    unsigned mismatches=0;
    for(unsigned pair=0;pair<256;pair++) {
        float2 actual=fp4.decode(pair);
        auto perm=Fp4Perm{}.decode(pair);
        mismatches+=(__float_as_uint(actual.x)!=__float_as_uint(perm.x) ||
                     __float_as_uint(actual.y)!=__float_as_uint(perm.y));
        float2 expected=fp4_pair(pair);
        mismatches+=(__float_as_uint(actual.x)!=__float_as_uint(expected.x) ||
                     __float_as_uint(actual.y)!=__float_as_uint(expected.y));
    }
    result[threadIdx.x]=mismatches;
}
extern "C" int nc_check_fp4_table(unsigned* result) {
    check_fp4_table<<<1,32>>>(result);
    return cudaGetLastError();
}
// Four bytes per 8 values, low nibble first. One E8M0 scale per 32.
template<int Rows, int Cols, int Stride=0,bool Compact=false,bool Runtime=false>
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
    const unsigned char* matrix = expert_matrix<Runtime>(bank,ids[slot],Compact?CompactBytes:RawBytes);
    const unsigned char* scale = matrix + Rows*(Cols/2) + row*(Cols/(Compact?64:32));
    if constexpr (Cols == 4096) x += slot*Cols;
    Fp4Table table;
    float sum = 0;
    // Issue the next weight and scale loads before decoding the current
    // group. Keep the working set small enough to retain SM occupancy.
    constexpr int P=Cols==768?3:4;
    unsigned w[P],q[P]={};
    unsigned lane=threadIdx.x%32;
    auto load=[&](int block,int t){
        w[t]=reinterpret_cast<const unsigned*>(matrix+row*(Cols/2))[block*32+lane];
        if constexpr(Compact) q[t]=reinterpret_cast<const unsigned*>(scale)[block];
    };
    #pragma unroll
    for(int t=0;t<P;t++)load(t,t);
    #pragma unroll 1
    for(int step=0;step<Cols/256;step+=P){
        #pragma unroll
        for(int t=0;t<P;t++){
            int base=lane+(step+t)*128;
            unsigned word=w[t],scales=q[t],lo=0;
            if(step+P<Cols/256) load(step+t+P,t);

            if constexpr(Compact) {
                lo=scales>>24;
                scales>>=((base%32)/16*3);
            }
            #pragma unroll
            for(int j=0;j<4;j++) {
                int i=base+j*32;
                unsigned pair=(word>>(8*j))&255;
                // E2M1 values are exactly representable in half. Preserve the FP32 dot order.
                float2 v = table.decode(pair);
                float2 a = reinterpret_cast<const float2*>(x)[i];
                float dot = fmaf(v.y,a.y,__fmul_rn(v.x,a.x));
                unsigned e = Compact ? lo+((scales>>(j*6))&7) : scale[i/16];
                float factor = __uint_as_float(e ? e << 23 : 0x00400000u);
                sum = fmaf(dot, factor, sum);
            }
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
template<int Step=0>
__global__ void activate(float* x) {
    x+=blockIdx.y*Step;
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    float v = 16.f * tanhf(fmaxf(0.f, x[i]) / 16.f);
    x[i] = v*v;
}
template<int Step=0>
__global__ void reduce(const float* parts, const float* weights, float* out) {
    unsigned off=blockIdx.y*Step;
    parts+=off; weights+=off; out+=off;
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
template<int Step=0>
__global__ void norm(float* x, const __nv_bfloat16* weight) {
    x+=blockIdx.y*Step;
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

#ifdef NC_SERVER
// Use the shared GPU sampler without exporting the packed backend's ABI.
#ifdef __HIP__
#define RUNTIME(name) hip##name
#else
#define RUNTIME(name) cuda##name
#endif
#define ds_gpu_sample_workspace nc_sample_workspace
#define ds_gpu_sample nc_sample_logits
#define ds_gpu_gumbel nc_gumbel
#include "../gpu/sampling.h"
#undef ds_gpu_sample_workspace
#undef ds_gpu_sample
#undef ds_gpu_gumbel
#undef RUNTIME
extern "C" int nc_draw(const nc::Scratch* s, unsigned* ids, unsigned row,
                       unsigned* data, size_t bytes, const sampling::Options* opt) {
    constexpr unsigned vocab=262144;
    if(row>2)return cudaErrorInvalidValue;
    if(int err=nc_sample_logits(s[row].logits,data,bytes,vocab,opt))return err;
    return cudaMemcpyAsync(ids+row,sampling::Scratch(data,vocab).result,
                           sizeof(unsigned),cudaMemcpyDeviceToDevice);
}
#endif
