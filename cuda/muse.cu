// Meta Muse-Glimmer 1.5 30B NVFP4 text decoder. Layout and operation order:
// https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace muse {
constexpr int D=6656, F=19968, A=4096, V=202048;
struct Matrix {const unsigned long long* w; const __nv_fp8_e4m3* scales; const float* global;};
struct Layer {
    Matrix q,k,v,gate,out,up,mul,down;
    const __nv_bfloat16 *in,*post,*pre,*end;
    float *kv;
};
struct alignas(16) Temp {
    float x[D], norm[D], q[A], gate[A], mix[A], tmp[D], up[F], mul[F];
};
__device__ float fp4(unsigned code) {
    constexpr float values[]={0,.5f,1,1.5f,2,3,4,6};
    return (code&8?-1.f:1.f)*values[code&7];
}
__device__ float sum(float v) {
    for(int s=16;s;s>>=1)v+=__shfl_down_sync(0xffffffff,v,s);
    return __shfl_sync(0xffffffff,v,0);
}
__global__ void embed(Matrix m,unsigned id,float* x) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(i>=D)return;
    unsigned b=(id*D+i)/16;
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
// The packed bytes and both scale levels stay resident. One warp owns a row.
template<int N, int B=1, bool Packed=false> __global__ void gemv(Matrix m,const float* x,float* y) {
    unsigned row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    constexpr int stride=sizeof(Temp)/sizeof(float);
    float acc[B]={};
    for(int i=lane;i<N/16;i+=32){
        unsigned b=row*(N/16)+i;
        auto packed=m.w[b];
        float part[B]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            // Native E2M1 conversion is exact. Preserve the scalar FMA order.
            const unsigned word = packed >> (16*j);
            const __half2 lo = __nv_cvt_fp4x2_to_halfraw2(word, __NV_E2M1);
            const __half2 hi = __nv_cvt_fp4x2_to_halfraw2(word >> 8, __NV_E2M1);
            #pragma unroll
            for(int r=0;r<B;r++){
                const float4 a = Packed
                    ? reinterpret_cast<const float4*>(x)[(i/32)*128*B+(j*B+r)*32+lane]
                    : reinterpret_cast<const float4*>(x+r*stride)[4*i+j];
                part[r] += __low2float(lo)*a.x;
                part[r] += __high2float(lo)*a.y;
                part[r] += __low2float(hi)*a.z;
                part[r] += __high2float(hi)*a.w;
            }
        }
        #pragma unroll
        for(int r=0;r<B;r++) acc[r]+=float(m.scales[b])*part[r];
    }
    #pragma unroll
    for(int r=0;r<B;r++){
        float result=sum(acc[r]);
        if(!lane)y[r*stride+row]=result*m.global[0];
    }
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
__global__ void norm(const float* x,const __nv_bfloat16* w,float* y,bool centered,bool residual) {
    float ss=0;
    for(int i=threadIdx.x;i<D;i+=256)ss+=x[i]*x[i];
    float inv=rsqrtf(reduce(ss)/D+(residual?1.e-8f:1.e-5f));
    for(int i=threadIdx.x;i<D;i+=256){
        float v=x[i]*inv*(w?float(w[i])+float(centered):1.f);
        y[i]=residual?y[i]+v:v;
    }
}
__global__ void qk(float* q,float* k,unsigned pos,bool rope) {
    int h=blockIdx.x,t=threadIdx.x;
    float* v=h<32?q+h*128:k+(h-32)*128;
    float a=v[t],b=v[64+t];
    float inv=rsqrtf(reduce(a*a+b*b)/128+1.e-5f)*(h<32?3.87f:1.f);
    float c=1,s=0;
    if(rope)sincosf(pos*powf(500000.f,-t/64.f),&s,&c);
    v[t]=inv*(a*c-b*s);
    v[64+t]=inv*(b*c+a*s);
}
// Compute independent dot products in parallel, retaining the original
// 128-thread reduction tree and sequential online softmax order.
__global__ void scores(const Temp* t,const float* kv,unsigned start,bool local,float* out) {
    unsigned h=blockIdx.y,i=threadIdx.x,j=start+blockIdx.x;
    auto k=kv+512*(local?j%2048:j)+(h/16)*128;
    float score=reduce(t->q[h*128+i]*k[i])*rsqrtf(128.f);
    if(i==0) out[h*gridDim.x+blockIdx.x]=score;
}
__global__ void attend(Temp* t,const float* kv,unsigned start,unsigned count,bool local,
                       const float* dots) {
    unsigned h=blockIdx.x,i=threadIdx.x;
    float a=0,z=0,peak=-CUDART_INF_F;
    for(unsigned n=0;n<count;n++){
        unsigned j=start+n;
        auto k=kv+512*(local?j%2048:j)+(h/16)*128;
        float score=dots[h*count+n];
        float p=fmaxf(peak,score),u=expf(peak-p),v=expf(score-p);
        a=a*u+k[256+i]*v;
        z=z*u+v;
        peak=p;
    }
    t->mix[h*128+i]=a/z/(1+expf(-t->gate[h*128+i]));
}
__global__ void swiglu(Temp* t){
    int i=blockIdx.x*256+threadIdx.x;
    float g=t->mul[i];
    t->up[i]*=g/(1+expf(-g));
}
__global__ void cap(float* x){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<V)x[i]=20*tanhf(x[i]*0.19611613513818404f/20);
}
}
using namespace muse;
constexpr int Batch=8;
// Reuse scratch between packed activations, attention scores and logits.
constexpr int Scratch=32*8192;
static_assert(Batch*F<=Scratch && V<=Scratch);
extern "C" size_t muse_workspace(){return Batch*sizeof(Temp)+Scratch*sizeof(float);}

// Share a weight block across prompt positions. Commit KV in token order
// so a later token cannot overwrite an earlier token's local attention window.
template<int B>
static void forward(Temp* t,const Matrix& embedding,const Layer* layers,
                    const unsigned* ids,unsigned pos){
    auto packed=reinterpret_cast<float*>(t+Batch);
    for(int r=0;r<B;r++){
        embed<<<D/256,256>>>(embedding,ids[r],t[r].x);
        norm<<<1,256>>>(t[r].x,nullptr,t[r].x,false,false);
    }
    for(int l=0;l<52;l++) {
        auto& m=layers[l];
        bool local=(l%4)!=3;
        for(int r=0;r<B;r++)
            norm<<<1,256>>>(t[r].x,m.in,t[r].norm,true,false);
        pack_inputs<B><<<dim3(D/512,B),128>>>(t->norm,packed);
        gemv<D,B,true><<<A/8,256>>>(m.q,packed,t->q);
        gemv<D,B,true><<<A/8,256>>>(m.gate,packed,t->gate);
        for(int r=0;r<B;r++){
            unsigned p=pos+r;
            auto k=m.kv+512*(local?p%2048:p);
            gemv<D><<<32,256>>>(m.k,t[r].norm,k);
            gemv<D><<<32,256>>>(m.v,t[r].norm,k+256);
            qk<<<34,64>>>(t[r].q,k,p,local);
            unsigned count=local?min(p+1,2048u):p+1;
            unsigned start=p+1-count;
            scores<<<dim3(count,32),128>>>(t+r,m.kv,start,local,packed);
            attend<<<32,128>>>(t+r,m.kv,start,count,local,packed);
        }
        pack_inputs<B><<<dim3(A/512,B),128>>>(t->mix,packed);
        gemv<A,B,true><<<D/8,256>>>(m.out,packed,t->tmp);
        for(int r=0;r<B;r++){
            norm<<<1,256>>>(t[r].tmp,m.post,t[r].x,true,true);
            norm<<<1,256>>>(t[r].x,m.pre,t[r].norm,true,false);
        }
        pack_inputs<B><<<dim3(D/512,B),128>>>(t->norm,packed);
        gemv<D,B,true><<<F/8,256>>>(m.up,packed,t->up);
        gemv<D,B,true><<<F/8,256>>>(m.mul,packed,t->mul);
        for(int r=0;r<B;r++)swiglu<<<F/256,256>>>(t+r);
        pack_inputs<B><<<dim3(F/512,B),128>>>(t->up,packed);
        gemv<F,B,true><<<D/8,256>>>(m.down,packed,t->tmp);
        for(int r=0;r<B;r++)norm<<<1,256>>>(t[r].tmp,m.end,t[r].x,true,true);
    }
}

extern "C" int muse_prefill(Temp* t,const Matrix* embedding,const Layer* layers,
                            const unsigned* ids,unsigned pos,unsigned n){
    if(pos>8192 || n>8192-pos)return cudaErrorInvalidValue;
    for(unsigned i=0;i<n;i++)if(ids[i]>=V)return cudaErrorInvalidValue;
    unsigned i=0;
    for(;i+Batch<=n;i+=Batch)forward<Batch>(t,*embedding,layers,ids+i,pos+i);
    for(;i<n;i++)forward<1>(t,*embedding,layers,ids+i,pos+i);
    return cudaGetLastError();
}

extern "C" int muse_step(Temp* t,const Matrix* embedding,const Layer* layers,
                         const __nv_bfloat16* final_norm,const Matrix* head,
                         unsigned id,unsigned pos,float* logits){
    if(id>=V || pos>=8192)return cudaErrorInvalidValue;
    forward<1>(t,*embedding,layers,&id,pos);
    if(logits){
        auto output=reinterpret_cast<float*>(t+Batch);
        norm<<<1,256>>>(t->x,final_norm,t->norm,false,false);
        gemv<D><<<V/8,256>>>(*head,t->norm,output);
        cap<<<(V+255)/256,256>>>(output);
        if(auto e=cudaMemcpy(logits,output,V*sizeof(float),cudaMemcpyDeviceToHost))return e;
    }
    return cudaGetLastError();
}
