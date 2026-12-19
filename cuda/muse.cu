// Meta Muse-Glimmer 1.5 30B NVFP4 text decoder. Layout and operation order:
// https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
struct Temp {
    float x[D], norm[D], q[A], gate[A], mix[A], tmp[D], up[F], mul[F], logits[V];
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
// The packed bytes and both scale levels stay resident. One warp owns a row.
template<int N> __global__ void gemv(Matrix m,const float* x,float* y) {
    unsigned row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float acc=0;
    for(int i=lane;i<N/16;i+=32){
        unsigned b=row*(N/16)+i;
        auto packed=m.w[b];
        float part=0;
        #pragma unroll
        for(int j=0;j<16;j++)part+=fp4(packed>>(4*j))*x[16*i+j];
        acc+=float(m.scales[b])*part;
    }
    acc=sum(acc);
    if(!lane)y[row]=acc*m.global[0];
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
__global__ void attend(Temp* t,const float* kv,unsigned pos,bool local) {
    int h=blockIdx.x,i=threadIdx.x;
    const float* q=t->q+h*128;
    float a=0,z=0,peak=-CUDART_INF_F;
    for(int j=local?max(0,int(pos)-2047):0;j<=int(pos);j++){
        auto k=kv+512*(local?j%2048:j)+(h/16)*128;
        float score=reduce(q[i]*k[i])*rsqrtf(128.f);
        __syncthreads();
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
extern "C" size_t muse_workspace(){return sizeof(Temp);}
extern "C" int muse_step(Temp* t,const Matrix* embedding,const Layer* layers,
                         const __nv_bfloat16* final_norm,const Matrix* head,
                         unsigned id,unsigned pos,float* logits){
    if(id>=V || pos>=8192)return cudaErrorInvalidValue;
    embed<<<D/256,256>>>(*embedding,id,t->x);
    norm<<<1,256>>>(t->x,nullptr,t->x,false,false);
    for(int l=0;l<52;l++) {
        auto& m=layers[l];
        bool local=(l%4)!=3;
        auto k=m.kv+512*(local?pos%2048:pos);
        norm<<<1,256>>>(t->x,m.in,t->norm,true,false);
        gemv<D><<<A/8,256>>>(m.q,t->norm,t->q);
        gemv<D><<<32,256>>>(m.k,t->norm,k);
        gemv<D><<<32,256>>>(m.v,t->norm,k+256);
        gemv<D><<<A/8,256>>>(m.gate,t->norm,t->gate);
        qk<<<34,64>>>(t->q,k,pos,local);
        attend<<<32,128>>>(t,m.kv,pos,local);
        gemv<A><<<D/8,256>>>(m.out,t->mix,t->tmp);
        norm<<<1,256>>>(t->tmp,m.post,t->x,true,true);
        norm<<<1,256>>>(t->x,m.pre,t->norm,true,false);
        gemv<D><<<F/8,256>>>(m.up,t->norm,t->up);
        gemv<D><<<F/8,256>>>(m.mul,t->norm,t->mul);
        swiglu<<<F/256,256>>>(t);
        gemv<F><<<D/8,256>>>(m.down,t->up,t->tmp);
        norm<<<1,256>>>(t->tmp,m.end,t->x,true,true);
    }
    if(logits){
        norm<<<1,256>>>(t->x,final_norm,t->norm,false,false);
        gemv<D><<<V/8,256>>>(*head,t->norm,t->logits);
        cap<<<(V+255)/256,256>>>(t->logits);
        if(auto e=cudaMemcpy(logits,t->logits,sizeof(t->logits),cudaMemcpyDeviceToHost))return e;
    }
    return cudaGetLastError();
}
