// GB10, synthetic width-three decode. Build from the Hayase root:
// nvcc -O3 -std=c++17 -arch=sm_121a --default-stream per-thread tools/nemochonk/nc_profile.cu -o nc-small
// Profile only project, sparse_down, four, eight, packed_dense. No model or input files.
#include "../../cuda/nemochonk.cu"
#include <cstdio>
#include <cmath>

namespace {
constexpr int Width=3, Stride=sizeof(nc::Scratch)/4;
constexpr int Slots=Width*10, Words=Slots*CompactBytes/4;
constexpr int Q4Row=3072/256*36, Q8Tiles=4096*3072/128, Tiles=3072*1536/256;
constexpr size_t Bytes=Words*4+Width*sizeof(nc::Scratch);
static_assert(Bytes<=64ull*1024*1024 && Words>=18528*Q4Row &&
              Words>=Q8Tiles*33 && Words>=Tiles*97);

__device__ unsigned mix(unsigned v) {
    v^=v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu;
    return v^(v>>16);
}
__global__ void synthetic(unsigned* w,nc::Scratch* s,int mode) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=Words)return;
    unsigned a=mix(i+99);
    if(mode==0 && i%(CompactBytes/4)>=Payload/4) a=(a&0xffffffu)|(116u<<24);
    if(mode==1 && i<18528*Q4Row){
        unsigned start=i/Q4Row;
        int first=start>=18504?18504:start>=18432?18432:start>=16896?16896:start>=12288?12288:start>=3072?3072:0;
        int end=first==0?3072:first==3072?12288:first==12288?16896:first==16896?18432:first==18432?18504:18528;
        if(i>=first*Q4Row+(end-first)*384)a=__float_as_uint(0.001f);
    }
    if(mode==2 && i>=Q8Tiles*32) a=__float_as_uint(0.0001f);
    if(mode==3 && i>=Tiles*96) a=112; // Packed BF16, no exceptions.
    w[i]=a;
    if(i<Slots)s[i/10].ids[i%10]=i;
    if(i<Width*40960){
        int j=i/40960,k=i%40960;
        float v=(int(mix(i)%255)-127)*0.001f;
        s[j].hidden[k]=(mix(i+199)%100<19)?v:0.f;
        if(k<3072)s[j].x[k]=v;
        if(k<1536)s[j].attention[k]=v;
        if(k<768)s[j].narrow[k]=v;
    }
}
#define CHECK(call) do {cudaError_t e=(call); if(e!=cudaSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); return 1;}}while(0)
}
int main(){
    unsigned* w=nullptr;
    CHECK(cudaMalloc(&w,Bytes));
    auto s=reinterpret_cast<nc::Scratch*>(w+Words);
    auto bank=reinterpret_cast<const unsigned char*>(w);
    auto q=[&](int row){return reinterpret_cast<const nc::B*>(w+row*Q4Row);};
    printf("arena_bytes=%zu\n",Bytes);
    for(int op=0;op<5;op++){
        synthetic<<<(Words+255)/256,256>>>(w,s,op?op-1:0);
        CHECK(cudaGetLastError());
        switch(op){
        case 0: project<4096,768,Stride,true,true><<<dim3(16,Slots,64),128>>>(bank,s->ids,s->narrow,s->hidden); break;
        case 1: sparse_down<Stride,true,false,2><<<dim3(6,Slots),512>>>(bank,s->ids,s->hidden,s->parts); break;
        case 2: nc::four<Width,true><<<4632,128>>>(w,s->x,s->q,{q(3072),q(12288),q(16896),q(18432),q(18504),s}); break;
        case 3: nc::eight<Width,4096,3072><<<1024,128>>>(w,s->x,s->ffn); break;
        case 4: nc::packed_dense<Width,3072,1536><<<768,128>>>(w,s->attention,s->update); break;
        }
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        for(int j=0;j<Width;j++){
            auto& r=s[j];
            const float* out[]={r.hidden,r.parts,r.q,r.ffn,r.update};
            int size[]={40960,7680,3072,4096,3072};
            float result[40960];
            CHECK(cudaMemcpy(result,out[op],size[op]*sizeof(float),cudaMemcpyDeviceToHost));
            bool any=false;
            for(int i=0;i<size[op];i++){
                if(!std::isfinite(result[i]))return 2;
                any|=result[i]!=0.f;
            }
            if(!any)return 3;
        }
        printf("op=%d ok\n",op);
    }
    CHECK(cudaFree(w));
}
