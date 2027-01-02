#ifdef NC_BLAS
#include <cublasLt.h>
#endif
#include <cstdlib>
#include <cstring>
// Single sequence. Up to 2048 keys the sparse indexer selects the entire prefix.
// Batches of 5, 9 and 13 rows are lookup verification only. Keep rollback checkpoints
// and the same projection precision as for ordinary MTP verification.
__host__ __device__ constexpr bool nc_verification(int rows) {
    return rows <= 3 || rows == 5 || rows == 9 || rows == 13;
}
namespace nc {
using B = __nv_bfloat16;
struct alignas(128) Scratch {
    float x[3072], skip[3072], update[3072], extra[3072];
    float q[4096], k[9216], v[4608], gate[1536], beta[72], decay[24], attention[4096];
    float ffn[12288], narrow[768], scores[512], weights[10], hidden[40960], parts[7680];
    int ids[10];
    // Routing finishes before projection staging. Index selection copies its
    // winners to selected before attention reuses this page for scores.
    union {
        float logits[262144];
        unsigned idx_rank[262144];
    };
    unsigned partial[256];
    unsigned position, sibling; // Last verification row may share the previous row's parent.
    // Recurrent layers never use the sparse attention indexer.
    struct Factors { float forget, query, key[3], beta[3]; };
    union { float idx_q[512]; Factors factors[24]; };
    float idx_k[128],idx_input[3072],idx_w[4];
    unsigned selected[2048];
};

__device__ float sigmoid(float v) { return 1.f/(1.f+expf(-v)); }
__device__ float block_sum(float v) {
    __shared__ float parts[8];
    int t = threadIdx.x;
    v = warp_sum(v);
    if (!(t%32)) parts[t/32] = v;
    __syncthreads();
    if (t<32) {
        v = warp_sum(t<8 ? parts[t] : 0.f);
        if (!t) parts[0] = v;
    }
    __syncthreads();
    return parts[0];
}

__global__ void read_streams(const float* s, const B* logits, const B* weight, float* x) {
    s+=blockIdx.x*9216;x+=blockIdx.x*(sizeof(Scratch)/4);
    float a=sigmoid(logits[0]), b=sigmoid(logits[1]), c=sigmoid(logits[2]);
    float ss=0, values[12];
    #pragma unroll
    for (int j=0; j<12; ++j) {
        int i=threadIdx.x+j*256;
        float u=a*s[i]+b*s[i+3072]+c*s[i+6144];
        values[j]=u;
        ss+=u*u;
    }
    float inv=rsqrtf(block_sum(ss)/3072.f+1e-5f);
    #pragma unroll
    for (int j=0; j<12; ++j) {
        int i=threadIdx.x+j*256;
        x[i]=values[j]*(inv*__bfloat162float(weight[i]));
    }
}
__global__ void write_streams(float* s,const B* retention,const B* write,
                              const float* u,const float* extra) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    s+=blockIdx.y*9216; u+=blockIdx.y*(sizeof(Scratch)/4);if(extra) extra+=blockIdx.y*(sizeof(Scratch)/4);
    float v=u[i]+(extra ? extra[i] : 0.f);
    for(int j=0;j<3;++j){
        float keep=1.f-.1f*sigmoid(-__bfloat162float(retention[j]));
        s[j*3072+i]=keep*s[j*3072+i]+2.f*sigmoid(write[j])*v;
    }
}

struct History {
    float q[3072*3], k[9216*3], v[4608*3], state[24*64*128];
};
// Causal depthwise convolution, with the newest activation at tap 3.
__device__ void conv(float* x,const B* w,const float* src,float* dst,int i) {
    const float* h=src+3*i; dst+=3*i;
    float v=x[i]*__bfloat162float(w[4*i+3]);
    for(int j=0;j<3;++j) v+=h[j]*__bfloat162float(w[4*i+j]);
    dst[0]=h[1];dst[1]=h[2];dst[2]=x[i];
    x[i]=v*sigmoid(v);
}

__device__ float warp_all(float v) { return __shfl_sync(NC_MASK,warp_sum(v),0); }
// One warp per value channel. Apply decay once and three successive delta
// updates, then query the resulting 128-dimensional state.
__device__ void delta(const float* state,float* next,const float* q,const float* k,const float* v,
                       const float* beta,const float* decay,const B* a,const B* bias,
                       const float* gate,float* y) {
    int channel=blockIdx.x*4+threadIdx.x/32, head=channel/64, lane=threadIdx.x%32;
    state+=channel*128;
    float z=decay[head]+__bfloat162float(bias[head]);
    float dt=fmaxf(z,0.f)+log1pf(expf(-fabsf(z)));
    float forget=expf(-expf(__bfloat162float(a[head]))*dt);
    float s[4];
    for(int i=0;i<4;++i) s[i]=forget*state[lane+32*i];
    for(int step=0; step<3; ++step) {
        int h=head*3+step;
        float key[4], ss=0, dot=0;
        for(int i=0;i<4;++i){
            key[i]=k[h*128+lane+32*i];
            ss+=key[i]*key[i];dot+=s[i]*key[i];
        }
        float inv=rsqrtf(warp_all(ss)+1e-6f);
        float change=(v[h*64+channel%64]-warp_all(dot)*inv)*sigmoid(beta[h])*inv;
        for(int i=0;i<4;++i) s[i]+=change*key[i];
    }
    float dot=0, ss=0;
    for(int i=0;i<4;++i){
        float u=q[head*128+lane+32*i];
        dot+=u*s[i];ss+=u*u;
        next[channel*128+lane+32*i]=s[i];
    }
    float result=warp_all(dot)*rsqrtf(128.f*(warp_all(ss)+1e-6f));
    if(!lane) y[channel]=result*gate[channel]*sigmoid(gate[channel]);
}
// During verification each prefix state is also the next step's input.
// Write it directly to the rollback slot, and the last one to the live state.
template<int Batch> __global__ void conv_scan(Scratch* s,const nc::B* q,const nc::B* k,const nc::B* v,History* h,int valid) {
    int i=blockIdx.x*256+threadIdx.x;
    if constexpr(Batch>=32){
        // Only the final three raw activations survive a prompt convolution.
        int d=i<3072?i:i<12288?i-3072:i-12288;
        float* x=(i<3072?s->q:i<12288?s->k:s->v)+d;
        float* tail=(i<3072?h->q:i<12288?h->k:h->v)+3*d;
        auto w=(i<3072?q:i<12288?k:v)+4*d;
        float a=tail[0],b=tail[1],c=tail[2];
        #pragma unroll 8
        for(int j=0;j<valid;j++){
            float& z=x[j*(sizeof(Scratch)/4)];
            float t=z*__bfloat162float(w[3]);
            t+=a*__bfloat162float(w[0]);
            t+=b*__bfloat162float(w[1]);
            t+=c*__bfloat162float(w[2]);
            a=b;b=c;c=z;
            z=t*sigmoid(t);
        }
        tail[0]=a;tail[1]=b;tail[2]=c;
        return;
    }
    const History* prev=h;
    #pragma unroll 1
    for(int j=0;j<Batch;j++) {
        if constexpr(Batch==3) if(j==2 && s[2].sibling)prev=h+1;
        History* next=(nc_verification(Batch) && j+1<Batch)?h+j+1:h;
        if(i<3072)conv(s[j].q,q,prev->q,next->q,i);
        else if(i<12288)conv(s[j].k,k,prev->k,next->k,i-3072);
        else conv(s[j].v,v,prev->v,next->v,i-12288);
        prev=next;
    }
}
__global__ void delta_factors(Scratch* s,const B* a,const B* bias){
    unsigned head=blockIdx.x,j=blockIdx.y,step=threadIdx.x/32,lane=threadIdx.x%32;
    auto& f=s[j].factors[head];
    auto v=step==3?s[j].q+head*128:s[j].k+(head*3+step)*128;
    float ss=0;
    for(int i=0;i<4;i++){
        float x=v[lane+32*i];
        ss+=x*x;
    }
    ss=warp_sum(ss);
    if(lane)return;
    if(step==3){
        float z=s[j].decay[head]+__bfloat162float(bias[head]);
        float dt=fmaxf(z,0.f)+log1pf(expf(-fabsf(z)));
        float forget=expf(-expf(__bfloat162float(a[head]))*dt);
        f.forget=forget;
        f.query=rsqrtf(128.f*(ss+1e-6f));
    } else {
        f.key[step]=rsqrtf(ss+1e-6f);
        f.beta[step]=sigmoid(s[j].beta[head*3+step]);
    }
}
// One warp per value channel. Only the factors are shared across the 64
// channels of a head. Preserve the state update order and lane reduction.
template<int Batch>
__global__ void prompt_delta(const Scratch* __restrict__ s,History* __restrict__ h,
                             float* __restrict__ attention,int valid){
    int channel=blockIdx.x*4+threadIdx.x/32,head=channel/64,lane=threadIdx.x%32;
    float state[4];
    for(int i=0;i<4;i++)state[i]=h->state[channel*128+i*32+lane];
    // Only the state is recurrent. Expose independent Q/K/V loads across
    // rows and keep the output separate from the read-only input fields.
#ifdef __HIP__
    #pragma unroll 4
#else
    #pragma unroll 1
#endif
    for(int j=0;j<valid;j++){
        const auto& f=s[j].factors[head];
        for(int i=0;i<4;i++)state[i]*=f.forget;
        #pragma unroll
        for(int step=0;step<3;step++){
            int b=head*3+step;
            float key[4],dot=0;
            for(int i=0;i<4;i++){
                key[i]=s[j].k[b*128+lane+32*i];
                dot+=state[i]*key[i];
            }
            float inv=f.key[step];
            float change=(s[j].v[b*64+channel%64]-warp_all(dot)*inv)*f.beta[step]*inv;
            for(int i=0;i<4;i++)state[i]+=change*key[i];
        }
        float dot=0;
        for(int i=0;i<4;i++)dot+=s[j].q[head*128+lane+32*i]*state[i];
        float result=warp_all(dot)*f.query;
        float gate=s[j].gate[channel];
        if(!lane)attention[j*(sizeof(Scratch)/4)+channel]=result*gate*sigmoid(gate);
    }
    // Padded lanes participate in the output projection, never in history.
    if constexpr(Batch==256){
        for(int j=valid+lane;j<Batch;j+=32)attention[j*(sizeof(Scratch)/4)+channel]=0;
    }
    for(int i=0;i<4;i++)h->state[channel*128+i*32+lane]=state[i];
}
template<int Batch> __global__ void delta_scan(Scratch* s,const B* a,const B* bias,History* h) {
    const History* prev=h;
    #pragma unroll 1
    for(int j=0;j<Batch;j++) {
        if constexpr(Batch==3) if(j==2 && s[2].sibling)prev=h+1;
        History* next=(nc_verification(Batch) && j+1<Batch)?h+j+1:h;
        delta(prev->state,next->state,s[j].q,s[j].k,s[j].v,s[j].beta,s[j].decay,a,bias,s[j].gate,s[j].attention);
        prev=next;
    }
}
__global__ void group_norm(float* y,const B* w){
    y+=blockIdx.y*(sizeof(Scratch)/4);int i=blockIdx.x*64+threadIdx.x;
    float a=y[i], b=y[i+32];
    float inv=rsqrtf(warp_all(a*a+b*b)/64.f+1e-5f);
    y[i]=a*inv*__bfloat162float(w[i]);
    y[i+32]=b*inv*__bfloat162float(w[i+32]);
}

__global__ void save_kv(float* cache,const float* k,const float* v,unsigned pos,const unsigned* current) {
    if(current) pos=*current;
    int i=threadIdx.x;
    cache[pos*512+i]=k[i];cache[pos*512+256+i]=v[i];
}
// Keep a fixed upper bound even when every key is exceptional. The hot
// stream skips the last 64 bytes of each key with exponents in 115..130.
// Each warp handles four FP32 values per lane, retaining every mantissa bit.
struct IndexPage {
    unsigned data[32][112],tail[32][16],raw[32];
};
static_assert(sizeof(IndexPage)==32*129*4);
__device__ void pack_key(const float* src,float* keys,unsigned row) {
    auto& page=reinterpret_cast<IndexPage*>(keys)[row/32];
    unsigned lane=threadIdx.x%32;
    unsigned* dst=page.data[row%32];
    unsigned a[4],exp=0;
    bool raw=false;
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned u=__float_as_uint(src[i*32+lane]);
        unsigned e=((u>>23)&255)-115;
        raw|=e>=16;
        a[i]=(u&0x7fffff)|((u>>8)&0x800000);
        exp|=(e&15)<<(4*i);
    }
    raw=__any_sync(NC_MASK,raw);
    if(!lane)page.raw[row%32]=raw;
    if(raw) {
        for(int i=0;i<3;i++)dst[i*32+lane]=__float_as_uint(src[i*32+lane]);
        if(lane<16)dst[96+lane]=__float_as_uint(src[96+lane]);
        else page.tail[row%32][lane-16]=__float_as_uint(src[96+lane]);
        return;
    }
    dst[lane]=a[0]|(a[3]<<24);
    dst[32+lane]=a[1]|((a[3]<<16)&0xff000000);
    dst[64+lane]=a[2]|((a[3]<<8)&0xff000000);
    unsigned other=__shfl_xor_sync(NC_MASK,exp,16);
    if(lane<16)dst[96+lane]=exp|(other<<16);
}
__device__ void unpack_key(const float* keys,unsigned row,float (&key)[4]) {
    unsigned lane=threadIdx.x%32;
    const auto& page=reinterpret_cast<const IndexPage*>(keys)[row/32];
    const auto* in=page.data[row%32];
    unsigned a[4]={in[lane],in[lane+32],in[lane+64],0};
    unsigned exp=in[96+lane%16];
    if(page.raw[row%32]){
        for(int i=0;i<3;i++)key[i]=__uint_as_float(a[i]);
        key[3]=__uint_as_float(lane<16?exp:page.tail[row%32][lane-16]);
        return;
    }
    a[3]=(a[0]>>24)|((a[1]>>16)&0xff00)|((a[2]>>8)&0xff0000);
    exp>>=(lane/16*16);
    #pragma unroll
    for(int i=0;i<4;i++)
        key[i]=__uint_as_float((a[i]&0x7fffff)|((a[i]&0x800000)<<8)|((((exp>>(4*i))&15)+115)<<23));
}
__global__ void keep_key(IndexPage* pages,unsigned dest) {
    auto& out=pages[dest/32];
    const auto& in=pages[(dest+1)/32];
    unsigned i=threadIdx.x,a=dest%32,b=(dest+1)%32;
    if(i<112)out.data[a][i]=in.data[b][i];
    if(i<16 && in.raw[b])out.tail[a][i]=in.tail[b][i];
    if(!i)out.raw[a]=in.raw[b];
}
__global__ void test_pack(const float* src,float* keys,unsigned count) {
    unsigned j=blockIdx.x*8+threadIdx.x/32;
    if(j<count)pack_key(src+j*128,keys,j);
}
__global__ void test_unpack(const float* keys,unsigned* dst) {
    unsigned j=blockIdx.x*8+threadIdx.x/32;
    float v[4];
    unpack_key(keys,j,v);
    for(int i=0;i<4;i++)dst[j*128+i*32+threadIdx.x%32]=__float_as_uint(v[i]);
}
extern "C" int nc_key_roundtrip(float* src,float* keys) {
    test_pack<<<16,256>>>(src,keys,128);
    keep_key<<<1,128>>>(reinterpret_cast<IndexPage*>(keys),31);
    keep_key<<<1,128>>>(reinterpret_cast<IndexPage*>(keys),63);
    test_unpack<<<16,256>>>(keys,reinterpret_cast<unsigned*>(src));
    return cudaGetLastError();
}
// NoPE indexer. Store keys even before the first sparse query.
__global__ void index_norm(Scratch* s,const B* weight,const B* bias,float* keys,unsigned pos) {
    s+=blockIdx.x;
    unsigned i=threadIdx.x;
    unsigned n=keys?128:3072;
    float* x=keys?s->idx_k:s->x;
    if(pos==~0u) pos=s->position; else pos+=blockIdx.x;
    float sum=0;
    for(unsigned j=i;j<n;j+=256)sum+=x[j];
    float mean=block_sum(sum)/n;
    __syncthreads();
    float ss=0;
    for(unsigned j=i;j<n;j+=256){float d=x[j]-mean;ss+=d*d;}
    float inv=rsqrtf(block_sum(ss)/n+1e-6f);
    __shared__ float row[128];
    float* out=keys?row:s->idx_input;
    for(unsigned j=i;j<n;j+=256)out[j]=(x[j]-mean)*inv*__bfloat162float(weight[j])+__bfloat162float(bias[j]);
    if(keys){__syncthreads();if(i<32)pack_key(row,keys,pos);}
}
__global__ void index_rank(Scratch* s,const float* keys,unsigned pos) {
    s+=blockIdx.y;
    unsigned sibling=gridDim.y==3 && blockIdx.y==2 && s->sibling;
    unsigned count=(pos==~0u?s->position:pos+blockIdx.y)+1-sibling;
    if(count<=2048)return;
    unsigned lane=threadIdx.x%32;
    for(unsigned j=blockIdx.x*8+threadIdx.x/32;j<count;j+=gridDim.x*8){
        float total=0;
        for(int h=0;h<4;h++){
            float dot=0;
            for(int d=lane;d<128;d+=32)dot+=s->idx_q[128*h+d]*keys[(j+(sibling && j+1==count))*128+d];
            total+=s->idx_w[h]*fmaxf(0.f,warp_sum(dot));
        }
        if(!lane){
            unsigned bits=__float_as_uint(total==0?0.f:total);
            s->idx_rank[j]=bits^(bits>>31?~0u:0x80000000u);
        }
    }
}
// Reduce Count dot products over one warp with the same addition tree as
// warp_sum. Each result is broadcast to 32/Count consecutive lanes.
template<int Span=16,int Count>
__device__ __forceinline__ float fold(float (&v)[Count]){
    static_assert(Count==8 || Count==16 || Count==32);
    constexpr int gap=32/Count;
    unsigned lane=threadIdx.x&31;
    if constexpr(Span>=gap) {
        #pragma unroll
        for(int i=0;i<Span/gap;i++) {
            float x=v[i], y=v[i+Span/gap];
            float z=__shfl_xor_sync(NC_MASK,lane&Span?x:y,Span);
            v[i]=(lane&Span?y:x)+z;
        }
        return fold<Span/2>(v);
    } else if constexpr(Span>0) {
        v[0]+=__shfl_xor_sync(NC_MASK,v[0],Span);
        return fold<Span/2>(v);
    }
    else return v[0];
}
// Share the key across a prompt tile or an MTP verification group.
// Preserve lane order, head order and each row's causal limit.
template<int Rows,bool Segmented=false> __global__ void index_rank_shared(Scratch* s,const float* keys,unsigned pos) {
    unsigned row=Rows*(Segmented?blockIdx.x:blockIdx.y);
    s+=row;
    unsigned first=pos==~0u?s->position:pos+row;
    if(first+Rows<=2048)return;
    bool sibling=Rows==3 && s[2].sibling;
    float q[Rows][4][4];
    // Keep all four query heads in registers across the key scan.
    static_assert(Rows<=4);
    #pragma unroll
    for(int r=0;r<Rows;r++){
        #pragma unroll
        for(int h=0;h<4;h++){
            #pragma unroll
            for(int i=0;i<4;i++)q[r][h][i]=s[r].idx_q[128*h+i*32+threadIdx.x%32];
        }
    }
    unsigned lane=threadIdx.x%32;
    if constexpr(Rows==4){
        // Each group of four lanes owns one query per lane. Reduce all
        // 4 queries x 4 heads together, then gather heads in original order.
        float weight[4];
        #pragma unroll
        for(int h=0;h<4;h++)weight[h]=s[lane%4].idx_w[h];
        unsigned begin=blockIdx.x*8,end=first+Rows,step=gridDim.x*8;
        if constexpr(Segmented){
            // Schedule consecutive query groups on the same key segment.
            // The final segment is clipped separately for every query group.
            unsigned size=((pos+gridDim.x*Rows+63)/64+7)&~7u;
            begin=blockIdx.y*size;
            end=min(end,begin+size);
            step=8;
        }
        for(unsigned j=begin+threadIdx.x/32;j<end;j+=step){
            float key[4],dot[16]={};
            unpack_key(keys,j,key);
            #pragma unroll
            for(int r=0;r<4;r++){
                #pragma unroll
                for(int h=0;h<4;h++){
                    #pragma unroll
                    for(int i=0;i<4;i++)dot[4*h+r]+=q[r][h][i]*key[i];
                }
            }
            float d=fold(dot);
            float total=0;
            #pragma unroll
            for(int h=0;h<4;h++)total+=weight[h]*fmaxf(0.f,__shfl_sync(NC_MASK,d,8*h+2*(lane%4)));
            if(lane<4 && j<=first+lane){
                unsigned bits=__float_as_uint(total==0?0.f:total);
                s[lane].idx_rank[j]=bits^(bits>>31?~0u:0x80000000u);
            }
        }
        return;
    }
    for(unsigned j=blockIdx.x*8+threadIdx.x/32;j<first+Rows;j+=gridDim.x*8){
        float key[4];
        unpack_key(keys,j,key);
        #pragma unroll
        for(int r=0;r<Rows;r++){
            // In a fork row 2 skips row 1 and occupies its logical slot.
            if(j>first+r || (r==2 && sibling && j==first+1))continue;
            float total=0;
            for(int h=0;h<4;h++){
                float dot=0;
                for(int i=0;i<4;i++)dot+=q[r][h][i]*key[i];
                total+=s[r].idx_w[h]*fmaxf(0.f,warp_sum(dot));
            }
            if(!lane){
                unsigned bits=__float_as_uint(total==0?0.f:total);
                s[r].idx_rank[j-(r==2 && sibling && j==first+2)]=bits^(bits>>31?~0u:0x80000000u);
            }
        }
    }
}
#ifndef __HIP__
// Each of four warps scores four queries. Decode each key once into a
// shared tile, retaining the FP32 accumulation and fold order of index_rank_shared.
__global__ void index_rank16(Scratch* s,const float* keys,unsigned pos) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    unsigned row=blockIdx.x*16+warp*4;
    s+=row;
    __shared__ float tile[8][128];
    float q[4][4][4],weight[4];
    #pragma unroll
    for(int r=0;r<4;r++){
        weight[r]=s[lane%4].idx_w[r];
        for(int h=0;h<4;h++)
            for(int i=0;i<4;i++)q[r][h][i]=s[r].idx_q[128*h+32*i+lane];
    }
    // Every warp reaches both barriers, even when its own causal range
    // ends earlier. Clip the final load for non-aligned prompt positions.
    unsigned count=pos+gridDim.x*16;
    unsigned size=((count+gridDim.y-1)/gridDim.y+7)&~7u;
    unsigned end=min((blockIdx.y+1)*size,count);
    for(unsigned j=blockIdx.y*size;j<end;j+=8){
        #pragma unroll
        for(int z=warp;z<8;z+=4){
            float key[4];
            unpack_key(keys,min(j+z,count-1),key);
            for(int i=0;i<4;i++)tile[z][i*32+lane]=key[i];
        }
        __syncthreads();
        #pragma unroll 2
        for(int z=0;z<8;z++){
            float dot[16]={};
            #pragma unroll
            for(int r=0;r<4;r++)
                for(int h=0;h<4;h++)
                    for(int i=0;i<4;i++)dot[4*h+r]+=q[r][h][i]*tile[z][32*i+lane];
            float d=fold(dot),total=0;
            #pragma unroll
            for(int h=0;h<4;h++)total+=weight[h]*fmaxf(0.f,__shfl_sync(NC_MASK,d,8*h+2*(lane%4)));
            if(lane<4 && j+z<=pos+row+lane){
                unsigned bits=__float_as_uint(total==0?0.f:total);
                s[lane].idx_rank[j+z]=bits^(bits>>31?~0u:0x80000000u);
            }
        }
        __syncthreads();
    }
}
#endif
// Stable top 2048, score descending with earlier positions winning ties.
// Emit in sequence order so that dense and sparse reductions have the same ordering.
// Top 2048 has at most 2047 strictly larger keys. Leave 21 bits for ties.
__device__ unsigned index_prefix(unsigned value,unsigned* totals) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    unsigned sum=value;
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        unsigned prev=__shfl_up_sync(NC_MASK,sum,d);
        if(lane>=d)sum+=prev;
    }
    if(lane==31)totals[warp]=sum;
    __syncthreads();
    #pragma unroll
    for(unsigned w=0;w<8;w++)if(w<warp)sum+=totals[w];
    return sum-value;
}
#ifndef __HIP__
// At long contexts a per-thread span makes neighboring lanes read keys
// kilobytes apart. Assign a contiguous slice to each warp instead. Count
// ties in position order, including those crossing a warp boundary.
__device__ void index_emit_long(Scratch* s,unsigned count,unsigned pivot,unsigned remaining,
                                unsigned* totals) {
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    unsigned span=((count+255)/256)*32,start=span*warp,end=min(count,start+span);
    unsigned counts=0;
    for(unsigned j=start+lane;j<end;j+=32){
        unsigned k=s->idx_rank[j];
        counts+=(k==pivot)+((k>pivot)<<21);
    }
    for(int d=16;d>0;d/=2)counts+=__shfl_down_sync(NC_MASK,counts,d);
    if(!lane)totals[warp]=counts;
    __syncthreads();
    unsigned before=0;
    for(unsigned i=0;i<warp;i++)before+=totals[i];
    unsigned ties=before&0x1fffff,idx=(before>>21)+min(ties,remaining);
    unsigned lower=(1u<<lane)-1;
    for(unsigned j=start;j<end;j+=32){
        unsigned i=j+lane,k=i<end?s->idx_rank[i]:0;
        unsigned eq=__ballot_sync(NC_MASK,i<end && k==pivot);
        bool keep=i<end && (k>pivot || (k==pivot && ties+__popc(eq&lower)<remaining));
        unsigned keepers=__ballot_sync(NC_MASK,keep);
        if(keep)s->selected[idx+__popc(keepers&lower)]=i;
        idx+=__popc(keepers);
        ties+=__popc(eq);
    }
}
// Full prefill tiles only. Rank keys already encode FP32 order. Count the
// high 11 bits, then refine only the bucket containing position 2048.
// Keep the original order for emission, including ties across warps.
__global__ void index_select_compact(Scratch* s,unsigned pos) {
    s+=blockIdx.x;
    unsigned t=threadIdx.x,count=pos+blockIdx.x+1;
    __shared__ unsigned hist[2048],keys[4096],totals[8];
    __shared__ unsigned pivot,remaining,size,used;
    for(unsigned j=t;j<2048;j+=256)hist[j]=0;
    if(!t)used=0;
    __syncthreads();
    for(unsigned j=t;j<count;j+=256)atomicAdd(hist+(s->idx_rank[j]>>21),1u);
    __syncthreads();
    unsigned n=0;
    for(unsigned i=0;i<8;i++)n+=hist[2047-8*t-i];
    unsigned before=index_prefix(n,totals);
    if(before<2048 && before+n>=2048){
        unsigned k=2047-8*t;
        while(before+hist[k]<2048){before+=hist[k];--k;}
        pivot=k<<21;
        size=hist[k];
        remaining=2048-before;
    }
    __syncthreads();
    // Dense ties may exceed shared storage. In that case keep scanning
    // the original ranks with the same prefix filter, without truncation.
    bool compact=size<=4096;
    if(compact){
        for(unsigned j=t;j<count;j+=256){
            unsigned k=s->idx_rank[j];
            if((k>>21)==(pivot>>21))keys[atomicAdd(&used,1u)]=k;
        }
    }
    __syncthreads();
    for(int shift=14;shift>=0;shift-=7){
        if(t<128)hist[t]=0;
        __syncthreads();
        for(unsigned j=t;j<(compact?size:count);j+=256){
            unsigned k=compact?keys[j]:s->idx_rank[j];
            if((k>>(shift+7))==(pivot>>(shift+7)))atomicAdd(hist+((k>>shift)&127),1u);
        }
        __syncthreads();
        unsigned bin=t<128?hist[127-t]:0,left=remaining;
        unsigned higher=index_prefix(bin,totals);
        if(higher<left && left<=higher+bin){
            pivot|=(127-t)<<shift;
            remaining=left-higher;
        }
        __syncthreads();
    }
    index_emit_long(s,count,pivot,remaining,hist);
}
#endif
__global__ void index_select(Scratch* s,unsigned pos) {
    s+=blockIdx.x;
    unsigned sibling=gridDim.x==3 && blockIdx.x==2 && s->sibling;
    unsigned count=(pos==~0u?s->position:pos+blockIdx.x)+1-sibling;
    if(count<=2048)return;
    unsigned t=threadIdx.x;
    __shared__ unsigned hist[256],pivot,remaining;
    if(!t){pivot=0;remaining=2048;}
    __syncthreads();
    unsigned mask=0;
    for(int shift=24;shift>=0;shift-=8){
        hist[t]=0;
        __syncthreads();
        for(unsigned j=t;j<count;j+=256){
            unsigned k=s->idx_rank[j];
            if((k&mask)==pivot)atomicAdd(hist+((k>>shift)&255),1u);
        }
        __syncthreads();
        __shared__ unsigned totals[8];
        unsigned bin=hist[255-t], left=remaining;
        unsigned before=index_prefix(bin,totals);
        if(before<left && left<=before+bin) {
            pivot|=(255-t)<<shift;
            remaining=left-before;
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    // A contiguous group per thread removes the cross-warp barriers
    // between successive 256-key windows. Stage coalesced reads first.
    __shared__ unsigned ordered[9216+288];
    // Larger contexts stay in global scratch to bound shared memory per block.
    if(count<=9216)for(unsigned j=t;j<count;j+=256)ordered[j+j/32]=s->idx_rank[j];
    __syncthreads();
    unsigned span=(count+255)/256,start=span*t,end=min(count,start+span);
    unsigned counts=0;
    for(unsigned j=start;j<end;j++) {
        unsigned k=count<=9216?ordered[j+j/32]:s->idx_rank[j];
        counts+=(k==pivot)+((k>pivot)<<21);
    }
    unsigned before=index_prefix(counts,hist);
    unsigned ties=before&0x1fffff,idx=(before>>21)+min(ties,remaining);
    for(unsigned j=start;j<end;j++) {
        unsigned k=count<=9216?ordered[j+j/32]:s->idx_rank[j];
        if(k>pivot || (k==pivot && ties++<remaining))
            s->selected[idx++]=j+(sibling && j+1==count);
    }
}
// First stage the whole batch. Causal indices keep later tokens invisible.
__global__ void save_batch(float* cache,const Scratch* s,unsigned pos) {
    s+=blockIdx.x;
    unsigned row=pos==~0u?s->position:pos+blockIdx.x;
    unsigned i=threadIdx.x;
    cache[row*512+i]=s->k[i];
    cache[row*512+256+i]=s->v[i];
}
// The vocabulary scratch is idle until the output projection.
// Coarse Semantic Blocks for Efficient Training-Free Sparse Attention,
// https://arxiv.org/abs/2611.04313 section 3.4. Borrow only KV-outer scheduling:
// blockIdx.y spans 16 entries in each query's time-ordered selection. Adjacent
// blockIdx.x queries may hit the same keys in L2, but need not select the same
// positions. No clustering or change to top-2048, reduction or softmax order.
// A warp shares the query across four keys, and each key across all 16
// heads. Fold two keys at a time, preserving each lane's FP32 dot order.
__global__ void attention_dot(const float* cache,Scratch* s,unsigned pos){
    constexpr int P=4;
    unsigned row=blockIdx.x;
    s+=row;
    unsigned sibling=gridDim.x==3 && row==2 && s->sibling;
    unsigned count=(pos==~0u?s->position:pos+row)+1-sibling;
    unsigned j=(blockIdx.y*4+threadIdx.x/32)*P,lane=threadIdx.x%32;
    if(j>=count)return;
    unsigned ids[P];
    #pragma unroll
    for(int k=0;k<P;k++){
        unsigned index=min(j+k,count-1);
        ids[k]=count>2048||sibling?s->selected[index]:index;
    }
    float dot[P/2][32]={};
    #pragma unroll
    for(int d=0;d<256;d+=32){
        float x[P];
        #pragma unroll
        for(int k=0;k<P;k++)x[k]=cache[ids[k]*512+d+lane];
        #pragma unroll
        for(int h=0;h<16;h++){
            float q=s->q[h*256+d+lane];
            #pragma unroll
            for(int k=0;k<P;k++)dot[k/2][16*(k%2)+h]+=q*x[k];
        }
    }
    #pragma unroll
    for(int k=0;k<P/2;k++){
        float sum=fold(dot[k]);
        if(j+2*k+lane/16<count)s->logits[(lane%16)*2048+j+2*k+lane/16]=sum/16.f;
    }
}
// Share each selected value across heads. Keep softmax normalization over
// the complete selection and stage only the current slice of its scores.
// Chunk boundaries never split the accumulator or change the key order.
template<int Heads,int Chunk>
__global__ void attend(const float* cache,Scratch* s,unsigned pos) {
    static_assert(Chunk%256==0 && 2048%Chunk==0);
    s+=blockIdx.y;
    unsigned sibling=gridDim.y==3 && blockIdx.y==2 && s->sibling;
    unsigned count=(pos==~0u?s->position:pos+blockIdx.y)+1-sibling;
    const unsigned* selected=(count>2048 || sibling)?s->selected:nullptr;
    count=min(count,2048u);
    __shared__ unsigned keys[Chunk];
    __shared__ float scores[Heads][Chunk];
    __shared__ float partial[8];
    unsigned i=threadIdx.x, head=blockIdx.x*Heads;
    float denom[Heads],out[Heads]={},prob[Heads][8];
    #pragma unroll
    for(int h=0;h<Heads;h++){
        const float* raw=s->logits+(head+h)*2048;
        float maxval=-CUDART_INF_F;
        #pragma unroll
        for(int j=0;j<8;j++){
            float x=i+j*256<count?raw[i+j*256]:-CUDART_INF_F;
            prob[h][j]=x;
            maxval=fmaxf(maxval,x);
        }
        for(int d=16;d;d>>=1)maxval=fmaxf(maxval,__shfl_down_sync(NC_MASK,maxval,d));
        if(i%32==0) partial[i/32]=maxval;
        __syncthreads();
        for(int d=0;d<8;++d) maxval=fmaxf(maxval,partial[d]);
        float sum=0;
        #pragma unroll
        for(int j=0;j<8;j++){
            float p=expf(prob[h][j]-maxval);
            prob[h][j]=p;
            if(i+j*256<count) sum+=p;
        }
        denom[h]=block_sum(sum);
        if(h+1<Heads)__syncthreads();
    }
    #pragma unroll
    for(int base=0;base<2048;base+=Chunk){
        if(base>=count)break;
        if(base)__syncthreads();
        #pragma unroll
        for(int j=0;j<Chunk;j+=256){
            if(base+j+i<count)keys[j+i]=selected?selected[base+j+i]:base+j+i;
            #pragma unroll
            for(int h=0;h<Heads;h++) scores[h][j+i]=prob[h][(base+j)/256];
        }
        __syncthreads();
        unsigned end=min(count-base,unsigned(Chunk));
        #pragma unroll 16
        for(unsigned j=0;j<end;j++){
            float v=cache[keys[j]*512+256+i];
            #pragma unroll
            for(int h=0;h<Heads;h++)out[h]+=scores[h][j]*v;
        }
    }
    for(int h=0;h<Heads;h++)s->attention[(head+h)*256+i]=out[h]/denom[h];
}
template<bool Final,bool Multi=false>
__global__ void argmax(const float* logits,unsigned* token,const unsigned* partial) {
    if constexpr(Multi){
        logits+=blockIdx.y*(sizeof(Scratch)/4);
        if constexpr(Final){
            partial+=blockIdx.y*(sizeof(Scratch)/4);
            token+=blockIdx.y;
        }else token+=blockIdx.y*(sizeof(Scratch)/4);
    }
    __shared__ float best[256];
    __shared__ unsigned ids[256];
    unsigned t=threadIdx.x, id;
    if constexpr (Final) {
        id=partial[t];
    } else {
        id=blockIdx.x*1024+t;
        float value=logits[id];
        #pragma unroll
        for(unsigned j=blockIdx.x*1024+t+256;j<(blockIdx.x+1)*1024;j+=256) {
            if(logits[j]>value) { id=j; value=logits[j]; }
        }
    }
    best[t]=logits[id];ids[t]=id;
    for(int d=128;d;d>>=1){
        __syncthreads();
        if(t<d && (best[t+d]>best[t] || (best[t+d]==best[t] && ids[t+d]<ids[t]))){
            best[t]=best[t+d];ids[t]=ids[t+d];
        }
    }
    if(!t) token[blockIdx.x]=ids[0];
}
} // namespace nc

namespace nc {
// MTP uses a single residual and plain RMSNorm rather than wide residuals.
__global__ void plain_norm(const float* x,const B* scale,float* y,const float* previous=nullptr) {
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    // MTP pairs token j with hidden state j-1, including the tile boundary.
    if(previous)x=blockIdx.x?x+(blockIdx.x-1)*stride:previous;
    else x+=blockIdx.x*stride;
    y+=blockIdx.x*stride;
    float ss=0;
    for(int i=threadIdx.x;i<3072;i+=256) ss+=x[i]*x[i];
    float inv=rsqrtf(block_sum(ss)/3072.f+1e-5f);
    for(int i=threadIdx.x;i<3072;i+=256) y[i]=x[i]*(inv*__bfloat162float(scale[i]));
}
__global__ void plain_add(float* x,const float* update,const float* extra) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]+=update[i];
    if(extra) x[i]+=extra[i];
}
struct Connection {
    const B *read, *scale, *keep, *write;
    void input(float* streams,float* x) const {
        if(read) read_streams<<<1,256>>>(streams,read,scale,x);
        else plain_norm<<<1,256>>>(streams,scale,x);
    }
    void output(float* streams,float* x,float* extra=nullptr) const {
        if(write) write_streams<<<12,256>>>(streams,keep,write,x,extra);
        else plain_add<<<12,256>>>(streams,x,extra);
    }
};
struct Edit {
    const float *basis,*strength;
    void apply(float* x) const {
        if (basis) edit_writer<<<1,256>>>(x,basis,strength);
    }
};
struct Mixer {
    Connection residual;
    const B *q,*k,*v,*o;
    const B *cq,*ck,*cv,*gate,*beta,*decay,*a,*bias,*norm;
    const B *iq,*ik,*iw,*iqw,*iqb,*ikw,*ikb;
    float* keys;
    const unsigned* low[6];
#ifdef __HIP__
    float *gram,*gram_o;
    unsigned q8,embed8;
#endif
};
struct Feed {
    Connection residual;
    const B *in,*out;
    const B *shortcut,*scale,*router;
    const float* bias;
    const B *down,*norm,*up;
    const unsigned char *first,*second;
    unsigned compact_in,compact_out;
    const unsigned char* offsets;
    const unsigned *low_in,*low_out;
#ifdef __HIP__
    unsigned* histogram;
    unsigned* residency;
    unsigned swap_period;
    unsigned projection8,router8;
    float *gram_in,*gram_out,*gram_skip,*gram_up;
#endif
};
// W2 columns span different exponents. Bias each column before packing.
// Addition/subtraction wraps modulo 2^16, including signed zero and subnormals.
// No floating point operation touches a shifted bit pattern.
__global__ void center_columns(unsigned short* data,unsigned char* offsets,unsigned width){
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32,col=blockIdx.x*32+lane;
    __shared__ unsigned sums[8][32];
    unsigned sum=0;
    for(unsigned r=warp;r<3072;r+=8)sum+=(data[r*width+col]>>7)&255;
    sums[warp][lane]=sum;
    __syncthreads();
    sum=0;
    for(int i=0;i<8;i++)sum+=sums[i][lane];
    unsigned mean=(sum+1536)/3072;
    unsigned delta=(mean-120u)<<7;
    // Consecutive bytes contain the eight columns consumed by one lane.
    if(!warp) offsets[col/256*256+lane*8+(col/32)%8]=mean;
    for(unsigned r=warp;r<3072;r+=8)data[r*width+col]-=delta;
}
extern "C" int nc_center_columns(unsigned short* data,unsigned char* offsets,unsigned width){
    if(width!=4096 && width!=12288)return cudaErrorInvalidValue;
    center_columns<<<width/32,256>>>(data,offsets,width);
    return cudaGetLastError();
}
// Stage the 384-byte core in place. An exceptional tile preserves its
// fourth 128-byte plane in a separate pool. Indices below 256 encode the exponent base.
__global__ void pack(const unsigned short* w,unsigned* dst,unsigned* index,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count/8) return;
    int lane=i%32,b=i/32;
    unsigned v[8],original[8];
    unsigned hi=0;
    for(int j=0;j<8;j++) {
        unsigned a=original[j]=w[b*256+j*32+lane];
        hi=max(hi,(a>>7)&255u);
    }
    unsigned base=max(15u,__reduce_max_sync(NC_MASK,hi))-15;
    bool bad=false;
    for(int j=0;j<8;j++) {
        unsigned a=original[j];
        v[j]=(a&32767)-(base<<7);
        bad|=v[j]>=2048;
        v[j]|=(a>>15)<<11;
    }
    bool raw=__any_sync(NC_MASK,bad);
    __syncwarp();
    if(!lane) index[b]=raw?256:base;
    if(raw) {
        for(int k=0;k<4;k++) dst[b*128+lane+k*32]=original[k*2]|original[k*2+1]<<16;
    } else {
        dst[b*128+lane]=v[0]|v[1]<<12|v[2]<<24;
        dst[b*128+lane+32]=v[3]|v[4]<<12|(v[2]>>8)<<24|v[5]<<28;
        dst[b*128+lane+64]=v[6]|v[7]<<12|(v[5]>>4)<<24;
    }
}
__device__ float unpack(unsigned a,unsigned base) {
    return __uint_as_float((((a&2047)+(base<<7))<<16)|((a&2048)<<20));
}

// One warp scans 32 flags at a time in address order. Only the final
// allocation size crosses to the host, never the table or the weights.
__global__ void tail_offsets(unsigned* tags,int tiles) {
    unsigned lane=threadIdx.x;
    unsigned next=max(256u,96u*tiles+((tiles+31u)&~31u));
    for(int i=0;i<tiles;i+=32) {
        bool raw=i+lane<tiles && tags[i+lane]==256;
        unsigned mask=__ballot_sync(NC_MASK,raw);
        if(raw) tags[i+lane]=next+32*__popc(mask&((1u<<lane)-1));
        next+=32*__popc(mask);
    }
    if(!lane) tags[tiles]=next;
}
extern "C" int nc_pack_bf16(unsigned* data,int count,unsigned* words) {
    if(count<=0 || count%256) return cudaErrorInvalidValue;
    unsigned* tags=data+count/2;
    pack<<<(count+2047)/2048,256>>>(reinterpret_cast<unsigned short*>(data),data,tags,count);
    tail_offsets<<<1,32>>>(tags,count/256);
    if(auto err=cudaGetLastError()) return err;
    return cudaMemcpy(words,tags+count/256,sizeof(unsigned),cudaMemcpyDeviceToHost);
}
__global__ void compact(const unsigned* src,unsigned* dst,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count/8) return;
    int lane=i%32,b=i/32;
    unsigned tail=src[count/2+b];
    if(!lane) dst[count/8*3+b]=tail;
    for(int j=0;j<3;j++) dst[b*96+j*32+lane]=src[b*128+j*32+lane];
    if(tail>=256) dst[tail+lane]=src[b*128+96+lane];
}
extern "C" int nc_compact(const unsigned* src,unsigned* dst,int count) {
    compact<<<(count+2047)/2048,256>>>(src,dst,count);
    return cudaGetLastError();
}
__device__ __forceinline__ void restore(unsigned a,unsigned c,unsigned d,unsigned tail,
                                        unsigned extra,float (&v)[8]) {
    if(tail>=256) {
        unsigned r[]={a,c,d,extra};
        for(int k=0;k<4;k++) {
            v[k*2]=__uint_as_float(r[k]<<16);
            v[k*2+1]=__uint_as_float(r[k]&0xffff0000);
        }
    } else {
        v[0]=unpack(a,tail);v[1]=unpack(a>>12,tail);v[2]=unpack((a>>24)|(c>>16&3840),tail);
        v[3]=unpack(c,tail);v[4]=unpack(c>>12,tail);v[5]=unpack(c>>28|(d>>20&4080),tail);
        v[6]=unpack(d,tail);v[7]=unpack(d>>12,tail);
    }
}

__device__ __forceinline__ void decode_tile(const unsigned* p,const unsigned* w,
                                             unsigned tail,int l,float (&v)[8]) {
    restore(p[0],p[32],p[64],tail,tail>=256?w[tail+l]:0,v);
}

__device__ __forceinline__ void unpack_tile(const unsigned* w,const unsigned* flags,
                                             int b,int l,float (&v)[8]) {
    decode_tile(w+b*96+l,w,flags[b],l,v);
}

// Recurrent inputs, FFN projections and output vocabulary. Each warp reads four 256-value tiles
// from eleven planes of 32 words. Each lane packs 8 BF16 values per tile
// into 88 bits (sign, 3 exponent bits, mantissa). The two words per tile
// following the planes encode one of three lossless correction formats:
// 0xxxxxxx: base, eight 3-bit positions in lane order, 32-bit lane mask.
// 1xxxxxxx (nonzero base): base and seven explicit byte indices.
// 10000000: base in the next byte and a tail offset in the second word.
__global__ void pack11(const unsigned short* src,unsigned* dst,int tiles){
    int l=threadIdx.x%32,g=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(g>=tiles/4)return;
    unsigned words[11]={};
    for(int j=0;j<4;j++){
        int t=g*4+j;
        unsigned v[8];
        for(int k=0;k<8;k++)v[k]=src[t*256+k*32+l];
        unsigned hi=0,lo=255;
        for(unsigned f:v){
            unsigned e=(f>>7)&255;
            hi=max(e,hi);lo=min(e,lo);
        }
        hi=__reduce_max_sync(NC_MASK,hi);lo=__reduce_min_sync(NC_MASK,lo);
        // Eight successive exponents fit. The preceding eight use a correction
        // bit. A zero base marks a raw high plane for all other exponent ranges.
        unsigned base=hi<15||hi>134||lo<hi-15?0:hi-7;
        unsigned mask=0,ex=0;
        for(int k=0;k<8;k++){
            unsigned b=v[k];
            if(base)mask|=unsigned(((b>>7)&255)<base)<<k;
            else{mask|=((b>>14)&1)<<k;ex|=((b>>10)&15)<<(4*k);}
            unsigned u=((b-(base<<7))&1023)|((b>>15)<<10);
            int off=88*j+11*k;
            words[off/32]|=u<<(off%32);
            if(off%32>21)words[off/32+1]|=u>>(32-off%32);
        }
        int n=__reduce_add_sync(NC_MASK,__popc(mask));
        unsigned long long tag=base;
        unsigned active=__ballot_sync(NC_MASK,mask!=0);
        bool collision=__popc(active)!=n;
        if(!base||n>8||(n==8&&collision)){
            unsigned off=0;
            if(!l)off=atomicAdd(dst+tiles*90,base?8:40)+tiles*90+8;
            off=__shfl_sync(NC_MASK,off,0);
            if(off+(base?8:40)>tiles*130+8)return;
            if(!base)dst[off+l]=ex;
            reinterpret_cast<unsigned char*>(dst+off+(base?0:32))[l]=mask;
            tag=128ull|(base<<8)|((unsigned long long)off<<32);
        }else if(collision){
            // Repeat the last index for unused slots. The decoder ORs them.
            tag|=128;
            unsigned ix=0;
            for(int m=1;m<=7;m++){
                if(m<=n){
                    unsigned lane=__ffs(int(__ballot_sync(NC_MASK,mask!=0)))-1;
                    ix=lane+32*(__ffs(__shfl_sync(NC_MASK,mask,lane))-1);
                    if(l==lane)mask&=mask-1;
                }
                tag|=(unsigned long long)ix<<(8*m);
            }
        }else{
            unsigned rank=__popc(active&((1u<<l)-1));
            unsigned pack=mask?unsigned(__ffs(mask)-1)<<(3*rank):0;
            tag|=(unsigned long long)active<<32;
            tag|=__reduce_or_sync(NC_MASK,pack)<<8;
        }
        if(!l)reinterpret_cast<unsigned long long*>(dst+tiles*88)[t]=tag;
    }
    for(int i=0;i<11;i++)dst[g*352+i*32+l]=words[i];
}
struct Block11 { unsigned a,b,c,d; uint2 tag; };
__device__ __forceinline__ Block11 load11(const unsigned* w,int tiles,int t,int l) {
    int i=t%4;
    auto p=w+(t/4)*352+(i*88/32)*32+l;
    return {p[0],p[32],p[64],i==1||i==2?p[96]:0,
        reinterpret_cast<const uint2*>(w+tiles*88)[t]};
}
__device__ __forceinline__ void decode11(const unsigned* w,int i,int l,Block11 tile,float (&v)[8]) {
    unsigned base=tile.tag.x&127,patch[2]={tile.tag.x,tile.tag.y};
    unsigned A=tile.a,C=tile.b,D=tile.c,D4=tile.d;
    unsigned active=tile.tag.y;
    unsigned rank=__popc(active&((1u<<l)-1));
    unsigned mask=((active>>l)&1u)<<((tile.tag.x>>(8+3*min(rank,7u)))&7);
    unsigned ex=0;
    if(patch[0]&128){
        mask=0;
        if(base){
            #pragma unroll
            for(int m=1;m<=7;m++){
                unsigned ix=patch[m/4]>>(8*(m%4));
                if((ix&31)==l)mask|=1u<<((ix>>5)&7);
            }
        }else{
            base=patch[0]>>8;
            if(base)mask=reinterpret_cast<const unsigned char*>(w+patch[1])[l];
            else {
                const auto *ptr=w+patch[1];
                ex=ptr[l]; mask=reinterpret_cast<const unsigned char*>(ptr+32)[l];
            }
        }
    }

    unsigned raw[5]={A,C,D,D4,0};
    #pragma unroll
    for(int k=0;k<8;k++){
        int off=i*88%32+k*11;
        unsigned u=__funnelshift_r(raw[off/32],raw[off/32+1],off%32);
        unsigned val=(u&1023)+((base-((mask>>k&1)<<3))<<7);
        if(!base)val=(u&1023)|((ex>>(4*k)&15)<<10)|((mask>>k&1)<<14);
        v[k]=__uint_as_float((val<<16)|((u&1024)<<21));
    }
}
__device__ __forceinline__ void unpack11(const unsigned* w,int tiles,int t,int l,float (&v)[8]){
    decode11(w,t%4,l,load11(w,tiles,t,l),v);
}
// Verify the actual decoder against the BF16 source before releasing it.
__global__ void check11(const unsigned short* src,unsigned* dst,int tiles){
    int t=blockIdx.x,l=threadIdx.x;
    float v[8];
    unpack11(dst,tiles,t,l,v);
    for(int k=0;k<8;k++){
        unsigned b=src[t*256+k*32+l];
        if((b<<16)!=__float_as_uint(v[k]))atomicAdd(dst+tiles*90+1,1u);
    }
}
extern "C" int nc_encode11(const unsigned short* src,unsigned* dst,int tiles,unsigned* result){
    if(tiles<=0 || tiles%4)return cudaErrorInvalidValue;
    if(auto err=cudaMemset(dst+tiles*90,0,8))return err;
    pack11<<<(tiles+15)/16,128>>>(src,dst,tiles);
    if(auto err=cudaGetLastError())return err;
    check11<<<tiles,32>>>(src,dst,tiles);
    if(auto err=cudaGetLastError())return err;
    return cudaMemcpy(result,dst+tiles*90,8,cudaMemcpyDeviceToHost);
}

template<int N,int K>
__device__ void unpack8(const unsigned* w,int tile,int lane,float* values){
    #pragma unroll
    for(int j=0;j<2;j++){
        int b=2*tile+j;
        auto word=w[b*32+lane];
        float scale=__uint_as_float(w[N*(K/4)+b]);
        #pragma unroll
        for(int i=0;i<4;i++)values[4*j+i]=float(int(word<<(24-i*8))>>24)*scale;
    }
}
template<int Streams>
__global__ void embed(const B* table,const unsigned* token,float* streams,unsigned q8=0,const float* images=nullptr) {
    token+=blockIdx.y;
    // The target writes three contiguous residual streams per token.
    // MTP instead writes into the x field of each token's scratch page.
    constexpr int stride=Streams==3?9216:sizeof(Scratch)/sizeof(float);
    streams+=blockIdx.y*stride;
    const unsigned* w=reinterpret_cast<const unsigned*>(table);
    int tile=blockIdx.x,l=threadIdx.x;
    float values[8];
    // Private image row IDs exist only in the staged prompt. Repeat the
    // same projected feature across the three wide residual streams.
    if(images && *token>=262144){
        for(int k=0;k<8;k++)values[k]=images[(*token-262144)*3072+tile*256+k*32+l];
    }else if(q8)unpack8<262144,3072>(w,*token*12+tile,l,values);
    else unpack_tile(w,w+262144*3072/8*3,*token*12+tile,l,values);
    for(int j=0;j<Streams;j++) for(int k=0;k<8;k++)
        streams[j*3072+tile*256+k*32+l]=values[k];
}

__device__ __forceinline__ float uncenter(float v,uint2 offsets,int k) {
    unsigned mean=((k<4?offsets.x:offsets.y)>>(k%4*8))&255;
    return __uint_as_float(__float_as_uint(v)+((mean-120u)<<23));
}
// Exercise the same warp layout as packed_dense without rounding through a dot product.
__global__ void unpack_test(const unsigned* data,unsigned* out,int count,const uint2* offsets,int width) {
    int tile=blockIdx.x,lane=threadIdx.x;
    float v[8];
    if(offsets)unpack11(data,count/256,tile,lane,v);
    else unpack_tile(data,data+count/8*3,tile,lane,v);
    for(int j=0;j<8;j++){
        if(offsets) v[j]=uncenter(v[j],offsets[(tile%(width/256))*32+lane],j);
        out[tile*256+j*32+lane]=__float_as_uint(v[j]);
    }
}
extern "C" int nc_unpack_test(const unsigned* data,unsigned* out,int count,const uint2* offsets,int width) {
    unpack_test<<<count/256,32>>>(data,out,count,offsets,width);
    return cudaGetLastError();
}
// All projections in the group read the same 3072-element input. Each
// output row belongs to one warp and keeps its original FMA order.
enum class ProjectionGroup { Single, GDP, Attention };
struct Projections {
    const B *k,*v,*gate,*beta,*decay;
    Scratch* state;
};
// Optional decode copies use Q4 per 64 weights or Q8 per 128.
// FFN precision is selected per matrix shape at load time.
__global__ void quant8(const B* w,unsigned* out,int tiles){
    unsigned t=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(t>=tiles)return;
    float v[4];unsigned m=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        v[i]=__bfloat162float(w[t*128+i*32+l]);
        m=max(m,__float_as_uint(fabsf(v[i])));
    }
    float a=__uint_as_float(__reduce_max_sync(NC_MASK,m));
    float scale=a/127.f,f=a?127.f/a:0.f;
    unsigned u=0;
    #pragma unroll
    for(int i=0;i<4;i++)u|=(__float2int_rn(v[i]*f)&255u)<<(i*8);
    out[t*32+l]=u;
    if(l==0)out[tiles*32+t]=__float_as_uint(scale);
}
extern "C" int nc_pack8(const B* raw,unsigned* out,int tiles){
    quant8<<<(tiles+3)/4,128>>>(raw,out,tiles);
    return cudaGetLastError();
}
template<int Batch,int N,int K,bool Selected=false,bool Sigmoid=false>
__global__ void eight(const unsigned* w,const float* x,float* y,const unsigned* ids=nullptr){
    constexpr int stride=sizeof(Scratch)/4;
    int row=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    int source=Selected?ids[row]:row;
    float sum[Batch]={};
    #pragma unroll 6
    for(int t=0;t<K/128;t++){
        int b=source*(K/128)+t;
        unsigned word=w[b*32+l];
        float scale=__uint_as_float(w[N*(K/4)+b]);
        float tmp[Batch]={};
        #pragma unroll
        for(int i=0;i<4;i++){
            float v=float((int(word<<(24-8*i)))>>24);
            #pragma unroll
            for(int j=0;j<Batch;j++)tmp[j]=fmaf(x[j*stride+t*128+i*32+l],v,tmp[j]);
        }
        #pragma unroll
        for(int j=0;j<Batch;j++)sum[j]=fmaf(tmp[j],scale,sum[j]);
    }
    for(int i=0;i<Batch;i++){
        float v=warp_sum(sum[i]); if(!l)y[i*stride+row]=Sigmoid?sigmoid(v):v;
    }
}

template<int Batch,int N,int K,bool Sigmoid=false>
void fixed8(const void* w,const float* x,float* y,cudaStream_t stream=cudaStreamPerThread){
    constexpr int width=nc_verification(Batch)?Batch:4;
    constexpr int stride=sizeof(Scratch)/4;
    static_assert(Batch%width==0);
    for(int i=0;i<Batch;i+=width)
        eight<width,N,K,false,Sigmoid><<<N/4,128,0,stream>>>(
            (const unsigned*)w,x+i*stride,y+i*stride);
}

__global__ void quant4(const B* w,unsigned* out,int tiles){
    int t=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(t>=tiles)return;
    unsigned word=0;
    for(int k=0;k<4;k++){
        float a=__bfloat162float(w[t*256+k*64+l]),b=__bfloat162float(w[t*256+k*64+l+32]);
        float m=__uint_as_float(__reduce_max_sync(NC_MASK,__float_as_uint(fmaxf(fabsf(a),fabsf(b)))));
        auto quant=[](float v){return min(7,max(-8,__float2int_rn(v)));};
        float best=0.f,scale=0.f;
        unsigned bits=0;
        for(int i=0;i<12;i++){
            float inv=m?((6.75f+(i/2)*0.5f)*(i%2?-1.f:1.f))/m:0.f;
            int x=quant(a*inv),y=quant(b*inv);
            float corr=warp_sum(a*x+b*y);
            float sq=warp_sum(float(x*x+y*y));
            float gain=sq?corr*corr/sq:0;
            if(__shfl_sync(NC_MASK,gain,0)>best){
                best=__shfl_sync(NC_MASK,gain,0);
                scale=corr/sq;
                bits=(x&15)|((y&15)<<4);
            }
        }
        if(l==0)out[tiles*32+t*4+k]=__float_as_uint(scale);
        word|=bits<<(8*k);
    }
    out[t*32+l]=word;
}
extern "C" int nc_four(const B* raw,unsigned* temp,int tiles){
    quant4<<<(tiles+3)/4,128>>>(raw,temp,tiles);
    return cudaGetLastError();
}
#ifdef __HIP__
// Accumulate 48 independent 64-channel input Gram matrices per GDP layer.
// Only the calibration test supplies a buffer; each launch owns all cells.
__global__ void fixed_gram(const float* input,float* gram){
    int group=blockIdx.x,i=blockIdx.y*16+threadIdx.y,j=blockIdx.z*16+threadIdx.x;
    float sum=0;
    for(int t=0;t<256;t++){
        auto x=input+t*(sizeof(Scratch)/4)+group*64;
        sum=fmaf(x[i],x[j],sum);
    }
    gram[(group*64+i)*64+j]+=sum;
}

template<int K>
void observe(const float* x,float* gram){
    if(gram)fixed_gram<<<dim3(K/64,4,4),dim3(16,16)>>>(x,gram);
}
extern "C" int nc_head_gram(const B* read,const B* norm,float* streams,Scratch* s,float* gram){
    read_streams<<<256,256>>>(streams,read,norm,s->x);
    observe<3072>(s->x,gram);
    return cudaGetLastError();
}

// QuIP Sec. 3.1 (https://arxiv.org/pdf/2307.13304), block feedback
// within each 64-channel half of a Q8 group. Keep the RTN scale layout.
__global__ void round8(const B* w,unsigned* out,int tiles,int width,const float* feedback){
    int t=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(t>=tiles)return;
    float values[4],m=0;
    for(int i=0;i<4;i++){
        values[i]=__bfloat162float(w[t*128+i*32+l]);
        m=fmaxf(m,fabsf(values[i]));
    }
    m=__uint_as_float(__reduce_max_sync(NC_MASK,__float_as_uint(m)));
    float scale=m/127.f,inv=m?127.f/m:0.f;
    unsigned word=0;
    for(int k=0;k<2;k++){
        auto u=feedback+((t%(width/128))*2+k)*4096;
        float a=values[2*k],b=values[2*k+1],left=a,right=b;
        #pragma unroll 1
        for(int i=0;i<64;i++){
            int q=min(127,max(-127,__float2int_rn((i<32?left:right)*inv)));
            if(l==i%32)word|=unsigned(q&255)<<(16*k+8*(i/32));
            float err=__shfl_sync(NC_MASK,(i<32?a:b)-q*scale,i%32);
            left=fmaf(err,u[i*64+l],left);
            right=fmaf(err,u[i*64+l+32],right);
        }
    }
    out[t*32+l]=word;
    if(!l)out[tiles*32+t]=__float_as_uint(scale);
}
extern "C" int nc_feedback8(const B* raw,unsigned* dst,int tiles,int width,const float* feedback){
    round8<<<(tiles+3)/4,128>>>(raw,dst,tiles,width,feedback);
    return cudaGetLastError();
}

// Blockwise LDLQ feedback only, without the transforms from QuIP.
// https://arxiv.org/pdf/2307.13304 (Section 3)
// Symmetric RTN, optionally with feedback from the unit upper factor of
// H = U D U^T. The error is relative to the original, uncorrected weight.
__global__ void fixed_round(const B* w,unsigned* out,int tiles,const float* feedback){
    int t=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(t>=tiles)return;
    unsigned word=0;
    for(int k=0;k<4;k++){
        auto p=w+t*256+k*64+l;
        float a=__bfloat162float(p[0]),b=__bfloat162float(p[32]);
        float maxval=__uint_as_float(__reduce_max_sync(NC_MASK,__float_as_uint(fmaxf(fabsf(a),fabsf(b)))));
        float scale=maxval/7.f, inv=maxval?7.f/maxval:0.f;
        auto quant=[](float v){return min(7,max(-8,__float2int_rn(v)));};
        int x=quant(a*inv),y=quant(b*inv);
        if(feedback){
            auto u=feedback+((t%12)*4+k)*4096;
            float left=a,right=b;
            #pragma unroll 1
            for(int i=0;i<64;i++){
                int q=quant((i<32?left:right)*inv);
                if(l==i)x=q;
                if(l+32==i)y=q;
                float err=__shfl_sync(NC_MASK,(i<32?a:b)-q*scale,i%32);
                left=fmaf(err,u[i*64+l],left);
                right=fmaf(err,u[i*64+l+32],right);
            }
        }
        if(l==0)out[tiles*32+t*4+k]=__float_as_uint(scale);
        word|=unsigned((x&15)|((y&15)<<4))<<(8*k);
    }
    out[t*32+l]=word;
}
extern "C" int nc_fixed_round(const B* raw,unsigned* out,int tiles,const float* feedback){
    fixed_round<<<(tiles+3)/4,128>>>(raw,out,tiles,feedback);
    return cudaGetLastError();
}
#endif
template<int Batch,bool GDP=false,int N=262144,int K=3072>
__global__ void four(const unsigned* w,const float* x,float* y,Projections group={}){
    constexpr int stride=sizeof(Scratch)/4;
    int row=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32,count=GDP?3072:N;
    if constexpr(GDP){
        auto* r=group.state;
        auto project=[&](int start,int n,const B* weights,float* dst) {
            count=n;row-=start;w=reinterpret_cast<const unsigned*>(weights);y=dst;
        };
        if(row>=18504)project(18504,24,group.decay,r->decay);
        else if(row>=18432)project(18432,72,group.beta,r->beta);
        else if(row>=16896)project(16896,1536,group.gate,r->gate);
        else if(row>=12288)project(12288,4608,group.v,r->v);
        else if(row>=3072)project(3072,9216,group.k,r->k);
    }
    float sum[Batch]={};
    #pragma unroll 3
    for(int t=0;t<K/256;t++){
        int b=row*(K/256)+t;
        unsigned word=w[b*32+l];
        float4 scales=reinterpret_cast<const float4*>(w+count*(K/8))[b];
        #pragma unroll
        for(int k=0;k<4;k++){
            float scale=reinterpret_cast<float*>(&scales)[k];
            float a=float(int(word<<(28-k*8))>>28),v=float(int(word<<(24-k*8))>>28);
            #pragma unroll
            for(int j=0;j<Batch;j++){
                auto vec=x+j*stride+t*256+k*64+l;
                sum[j]=fmaf(fmaf(vec[32],v,vec[0]*a),scale,sum[j]);
            }
        }
    }
    for(int i=0;i<Batch;i++){
        float v=warp_sum(sum[i]); if(!l)y[i*stride+row]=v;
    }
}
template<int Batch,int N,int K,bool Sigmoid=false,bool Selected=false,bool Centered=false,ProjectionGroup Fuse=ProjectionGroup::Single,bool Eleven=Centered||Fuse==ProjectionGroup::GDP>
__global__ void packed_dense(const unsigned* w,const float* x,float* y,const unsigned* ids=nullptr,const unsigned char* offsets=nullptr,Projections group={}) {
    static_assert(K%256==0 && N%4==0);
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    int row=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if constexpr(Batch==4 && N<256) { x+=blockIdx.y*4*stride; y+=blockIdx.y*4*stride; }
    // Split a prompt warp across four output rows and 16 positions.
    // Each activation feeds all four rows, keeping the original lane dot order.
    if constexpr(Batch>=32 && N>=256 && !Selected && Fuse==ProjectionGroup::Single) {
        constexpr int T=16;
        const unsigned* flags=Eleven?nullptr:w+N*K/8*3;
        constexpr int warps=Batch/T;
        // Keep adjacent 32-token tiles on the same subset of output rows.
        constexpr int chunk=N%1024==0?256:64;
        static_assert(N%(4*chunk)==0 && Batch%32==0);
        int local=row%(chunk*warps);
        int base=(row/(chunk*warps)*chunk+local/2%chunk)*4;
        int start=local/(chunk*2)*32+local%2*T;
        float sums[4][T]={};
        #pragma unroll 1
        for(int j=0;j<K/256;j++) {
            float v[4][8];
            #pragma unroll
            for(int r=0;r<4;r++){
                if constexpr(Eleven)unpack11(w,N*(K/256),(base+r)*(K/256)+j,l,v[r]);
                else unpack_tile(w,flags,(base+r)*(K/256)+j,l,v[r]);
                if constexpr(Centered){
                    auto off=reinterpret_cast<const uint2*>(offsets)[j*32+l];
                    #pragma unroll
                    for(int k=0;k<8;k++)v[r][k]=uncenter(v[r][k],off,k);
                }
            }
            #pragma unroll
            for(int k=0;k<8;k++){
                #pragma unroll
                for(int t=0;t<T;t++){
                    float a=x[(start+t)*stride+j*256+k*32+l];
                    #pragma unroll
                    for(int r=0;r<4;r++) sums[r][t]=fmaf(v[r][k],a,sums[r][t]);
                }
            }
        }
        #pragma unroll
        for(int b=0;b<T;b+=8){
            float partial[32];
            #pragma unroll
            for(int k=0;k<32;k++)partial[k]=sums[k%4][b+k/4];
            float sum=nc::fold(partial);
            y[(start+b+l/4)*stride+base+l%4]=Sigmoid?sigmoid(sum):sum;
        }
        return;
    }
    int count=N;
    if constexpr(Fuse!=ProjectionGroup::Single) {
        static_assert(K==3072 && !Selected && !Centered);
        auto* r=group.state;
        auto project=[&](int start,int n,const B* weights,float* dst) {
            count=n; row-=start; w=reinterpret_cast<const unsigned*>(weights); y=dst;
        };
        if constexpr(Fuse==ProjectionGroup::GDP) {
            if(row>=18504)project(18504,24,group.decay,r->decay);
            else if(row>=18432)project(18432,72,group.beta,r->beta);
            else if(row>=16896)project(16896,1536,group.gate,r->gate);
            else if(row>=12288)project(12288,4608,group.v,r->v);
            else if(row>=3072)project(3072,9216,group.k,r->k);
        } else {
            if(row>=4352)project(4352,256,group.v,r->v);
            else if(row>=4096)project(4096,256,group.k,r->k);
        }
    }
    const unsigned* flags=Eleven?nullptr:w+count*K/8*3;
    int dest=row;
    if constexpr(Selected) row=ids[row];
    auto bias=[&](int tile) {
        if constexpr(Centered) return reinterpret_cast<const uint2*>(offsets)[tile*32+l];
        else return uint2{};
    };
    float sums[Batch]={};
    // Issue loads for the next group before unpacking this one. Resolve
    // exception addresses early, without changing the FP32 accumulation order.
    if constexpr(Eleven && nc_verification(Batch)){
        static_assert(K%1024==0);
        constexpr int T=K/256;
        Block11 tiles[4];
        #pragma unroll
        for(int i=0;i<4;i++)tiles[i]=load11(w,count*T,row*T+i,l);
        #pragma unroll 1
        for(int j=0;j<T;j+=4){
            #pragma unroll
            for(int i=0;i<4;i++){
                auto a=tiles[i];
                if(j+4<T)tiles[i]=load11(w,count*T,row*T+j+4+i,l);
                float v[8];
                decode11(w,i,l,a,v);
                auto off=bias(j+i);
                #pragma unroll
                for(int k=0;k<8;k++){
                    if constexpr(Centered) v[k]=uncenter(v[k],off,k);
                    #pragma unroll
                    for(int t=0;t<Batch;t++)sums[t]=fmaf(v[k],x[t*stride+(j+i)*256+k*32+l],sums[t]);
                }
            }
        }
    }else if constexpr(nc_verification(Batch) && K%1024==0) {
        constexpr int P=4,T=K/256;
        unsigned a[P],c[P],d[P],tag[P],extra[P];
        auto fetch=[&](int i,int j){
            int b=row*T+j;
            auto p=w+b*96+l;
            a[i]=p[0];c[i]=p[32];d[i]=p[64];tag[i]=flags[b];
        };
        #pragma unroll
        for(int i=0;i<P;i++)fetch(i,i);
        #pragma unroll 1
        for(int j=0;j<T;j+=P){
            #pragma unroll
            for(int i=0;i<P;i++)extra[i]=tag[i]>=256?w[tag[i]+l]:0;
            #pragma unroll
            for(int i=0;i<P;i++){
                unsigned A=a[i],C=c[i],D=d[i],base=tag[i];
                if(j+P<T)fetch(i,j+P+i);
                float v[8];
                restore(A,C,D,base,extra[i],v);
                auto off=bias(j+i);
                #pragma unroll
                for(int k=0;k<8;k++) {
                    if constexpr(Centered) v[k]=uncenter(v[k],off,k);
                    #pragma unroll
                    for(int t=0;t<Batch;t++) sums[t]=fmaf(v[k],x[t*stride+(j+i)*256+k*32+l],sums[t]);
                }
            }
        }
    } else {
        #pragma unroll 4
        for(int j=0;j<K/256;j++) {
            int b=row*(K/256)+j;
            float v[8];
            if constexpr(Eleven) unpack11(w,count*(K/256),b,l,v);
            else unpack_tile(w,flags,b,l,v);
            auto off=bias(j);
            #pragma unroll
            for(int k=0;k<8;k++) {
                if constexpr(Centered) v[k]=uncenter(v[k],off,k);
                #pragma unroll
                for(int t=0;t<Batch;t++) sums[t]=fmaf(v[k],x[t*stride+j*256+k*32+l],sums[t]);
            }
        }
    }
    for(int t=0;t<Batch;t++) {
        float result=warp_sum(sums[t]);
        if(!l)y[t*stride+dest]=Sigmoid ? sigmoid(result) : result;
    }
}
template<int N,int K> void mv(const B* w,const float* x,float* y) {
    packed_dense<1,N,K><<<N/4,128>>>(reinterpret_cast<const unsigned*>(w),x,y);
}
}
// Compare scalar and shared-key scoring on the same synthetic inputs.
extern "C" int nc_check_rank(nc::Scratch* s,const float* keys,const float* queries,
                              unsigned count,bool grouped,unsigned rows,bool fork,float* packed) {
    if(count<=2048 || count>262144 || rows>count-2048)return cudaErrorInvalidValue;
    if(!rows || (rows>4 && rows!=16) || (fork && rows!=3))return cudaErrorInvalidValue;
    for(unsigned r=0;r<rows;r++) {
        if(auto e=cudaMemcpy(s[r].idx_q,queries+r*516,512*4,cudaMemcpyHostToDevice))return e;
        if(auto e=cudaMemcpy(s[r].idx_w,queries+r*516+512,4*4,cudaMemcpyHostToDevice))return e;
    }
    if(fork)if(auto e=cudaMemset(&s[2].sibling,1,4))return e;
    if(grouped){nc::test_pack<<<(count+7)/8,256>>>(keys,packed,count);keys=packed;}
    if(!grouped)nc::index_rank<<<dim3(128,rows),256>>>(s,keys,count-rows);
#ifndef __HIP__
    else if(rows==16)nc::index_rank16<<<dim3(1,256),128>>>(s,keys,count-rows);
#endif
    else if(rows==1)nc::index_rank_shared<1><<<128,256>>>(s,keys,count-1);
    else if(rows==2)nc::index_rank_shared<2><<<512,256>>>(s,keys,count-2);
    else if(rows==3)nc::index_rank_shared<3><<<512,256>>>(s,keys,count-3);
    else if(count>=65540)nc::index_rank_shared<4,true><<<dim3(1,64),256>>>(s,keys,count-4);
    else nc::index_rank_shared<4><<<16,256>>>(s,keys,count-4);
    return cudaGetLastError();
}
extern "C" int nc_check_topk(nc::Scratch* s,const unsigned* keys,unsigned count,unsigned* result) {
    if(count<=2048 || count>262144)return cudaErrorInvalidValue;
    if(auto e=cudaMemcpy(s->idx_rank,keys,count*4,cudaMemcpyHostToDevice))return e;
#ifndef __HIP__
    if(count>32768)nc::index_select_compact<<<1,256>>>(s,count-1);
    else
#endif
    nc::index_select<<<1,256>>>(s,count-1);
    if(auto e=cudaGetLastError())return e;
    return cudaMemcpy(result,s->selected,2048*4,cudaMemcpyDeviceToHost);
}
extern "C" size_t nc_temp_bytes() { return sizeof(nc::Scratch); }
extern "C" size_t nc_history_bytes() { return sizeof(nc::History); }
extern "C" int nc_start(const nc::B* table, const unsigned* token,float* streams,unsigned width,unsigned q8,const float* images) {
    nc::embed<3><<<dim3(12,width),32>>>(table,token,streams,q8,images);
    return cudaGetLastError();
}
namespace nc {
// For a full 32-token tile, two warps each cover 16 tokens of
// the same four outputs. A four-warp block produces eight rows.
template<int Batch> constexpr int dense_grid(int outputs) {
    return Batch>=32 ? outputs/8*(Batch/32) : outputs/4;
}
// Share each BF16 weight across consecutive prompt tokens. Each lane accumulates
// the identical FP32 FMA chain and warp reduction as the single-token kernel.
template<int Batch,int N,int K,bool Eleven=false> void batch_mv(const B* w,const float* x,float* y) {
    if constexpr(Batch>=32 && N<256) {
        // Short projections need more than a handful of thread blocks.
        packed_dense<4,N,K,false,false,false,ProjectionGroup::Single,Eleven><<<dim3(N/4,Batch/4),128>>>(reinterpret_cast<const unsigned*>(w),x,y);
    } else packed_dense<Batch,N,K,false,false,false,ProjectionGroup::Single,Eleven><<<dense_grid<Batch>(N),128>>>(reinterpret_cast<const unsigned*>(w),x,y);
}
}
namespace nc {
// Restore BF16 weights once per wide prompt. Recurrent and feed stages
// can reuse idle logits pages after attention has consumed its scores.
// A page contains 262144 words. Keep a power-of-two number of rows per page.
template<int K> constexpr int page_rows=K<=4096?128:32;
namespace recurrent_pages {
constexpr int key=0;
constexpr int value=key+9216/128;
constexpr int query=value+4608/128;
constexpr int gate=query+3072/128;
constexpr int output=gate+1536/128;
constexpr int input=output+3072/128;
static_assert(input+3<=256);
}

// Read once: staging and projection must always agree on the packed layout.
bool tensor_prefill(){
    static const bool enabled=[] {
        const char* v=std::getenv("HAYASE_NC_TENSOR_PREFILL");
        return !v || std::strcmp(v,"1")==0;
    }();
    return enabled;
}
#ifdef NC_BLAS
#include "nc_blas.cuh"
#else
using ProjectionTarget=Scratch*;
#endif
// A lane reads four consecutive pairs, one for each 8-row panel of a
// 32-row tile. Use the same layout for the BF16 weights and rounded inputs.
template<int K> __device__ int tensor_offset(int row,int k){
#ifdef __HIP__
    // gfx12: one wave loads a 16x16 tile, eight BF16 values per lane.
    return ((row/16*(K/16)+k/16)*32+k%16/8*16+row%16)*8+k%8;
#else
    return (row/32*(K/8)+k/8)*256+(row%8*4+k%8/2)*8+row%32/8*2+k%2;
#endif
}
#ifndef __HIP__
__device__ __forceinline__ void mma_bf16(float* o,const unsigned a[2],const unsigned b[2],const unsigned x[2]){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3])
        : "r"(a[0]),"r"(b[0]),"r"(a[1]),"r"(b[1]),"r"(x[0]),"r"(x[1]));
}
#endif
template<int N,int K=3072,bool Centered=false,bool Eleven=false,bool Q4=false,bool Q8=false>
__global__ void expand_projection(const unsigned* w,ProjectionTarget pages,const unsigned char* offsets=nullptr,bool tc=false){
    constexpr int rows=page_rows<K>;
    static_assert(N%rows==0 && rows*K/2<=262144);
    int row=blockIdx.x, j=blockIdx.y*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
    float v[8];
    if constexpr(Q8){
        unpack8<N,K>(w,row*(K/256)+j,lane,v);
        #pragma unroll
        for(int i=0;i<8;i++)v[i]=__bfloat162float(__float2bfloat16(v[i]));
    }else if constexpr(Q4){
        int tile=row*(K/256)+j;
        unsigned bits=w[tile*32+lane];
        auto scales=reinterpret_cast<const float*>(w+N*(K/8))+tile*4;
        #pragma unroll
        for(int i=0;i<8;i++){
            float value=float(int(bits<<(28-i*4))>>28)*scales[i/2];
            v[i]=__bfloat162float(__float2bfloat16(value));
        }
    }else if constexpr(Eleven)unpack11(w,N*(K/256),row*(K/256)+j,lane,v);
    else unpack_tile(w,w+N*K/8*3,row*(K/256)+j,lane,v);
    if constexpr(Centered){
        auto off=reinterpret_cast<const uint2*>(offsets)[j*32+lane];
        #pragma unroll
        for(int k=0;k<8;k++)v[k]=uncenter(v[k],off,k);
    }
    if(tc){
#ifdef NC_BLAS
        static_assert(rows*K*sizeof(B)<=dense::page);
        if(pages.linear){
            auto out=reinterpret_cast<unsigned short*>(pages.linear)+row*K;
            for(int i=0;i<8;i++)out[j*256+lane+i*32]=__float_as_uint(v[i])>>16;
            return;
        }
#endif
        auto out=reinterpret_cast<unsigned short*>(pages[row/rows].logits);
        #pragma unroll
        for(int i=0;i<8;i++){
            int k=j*256+lane+i*32;
            out[tensor_offset<K>(row%rows,k)]=__float_as_uint(v[i])>>16;
        }
        return;
    }
    // Pack the same BF16 pair from four adjacent rows into one uint4.
    // The projection still visits each row's columns in their original order.
    static_assert(rows%4==0);
    auto out=reinterpret_cast<unsigned*>(pages[row/rows].logits)
             +(row%rows/4)*(K*2)+(j*128+lane)*4+row%4;
    #pragma unroll
    for(int u=0;u<4;u++)out[u*128]=(__float_as_uint(v[2*u])>>16)|(__float_as_uint(v[2*u+1])&0xffff0000u);
}
__global__ void stage_input(const float* x,ProjectionTarget pages,bool tc=false){
    if(tc){
        int t=blockIdx.x*4,j=blockIdx.y,k=threadIdx.x;
#ifdef NC_BLAS
        if(pages.linear){
            for(int q=0;q<4;q++)
                pages.linear[(t+q)*gridDim.y*256+j*256+k]=__float2bfloat16(x[(t+q)*(sizeof(Scratch)/4)+j*256+k]);
            return;
        }
#endif
        auto out=reinterpret_cast<B*>(pages[j/4].logits);
        #pragma unroll
        for(int q=0;q<4;q++){
            out[tensor_offset<1024>(t+q,j%4*256+k)]=__float2bfloat16(x[(t+q)*(sizeof(Scratch)/4)+j*256+k]);
        }
        return;
    }
    // Interleave four tokens so each lane can load their inputs as one float4.
    int t=blockIdx.x*4,j=blockIdx.y,k=threadIdx.x;
    auto dst=reinterpret_cast<float4*>(pages[j/4].logits)+(j%4)*16384+t*64+k;
    constexpr int stride=sizeof(Scratch)/4;
    auto src=x+t*stride+j*256+k;
    *dst=make_float4(*src,src[stride],src[2*stride],src[3*stride]);
}
template<int N,int K,bool Sigmoid,int Warps>
__global__ void project_tile(const Scratch* pages,const Scratch* inputs,float* y){
    constexpr int stride=sizeof(Scratch)/4;
    constexpr int chunk=N==128?8:16;
    static_assert(N%(16*chunk)==0 && K%256==0);
    // The eight-warp block covers four 16-row tiles and 16 input tokens.
    // For the shorter GDP output keep four warps on one tile and 32 tokens.
    constexpr int group=K==1536?4:2;
    int lane=threadIdx.x%32,warp=blockIdx.x*Warps+threadIdx.x/32;
    int local=warp%(chunk*32),base=(warp/(chunk*32)*chunk+local/group%chunk)*16;
    int start=local/(chunk*group)*(group*8)+local%group*8;
    auto w=reinterpret_cast<const uint4*>(pages[base/page_rows<K>].logits)+(base%page_rows<K>/4)*(K/2)+lane;
    float sums[16][8]={};
    // Each input page holds four consecutive 256-column tiles.
    #pragma unroll 1
    for(int page=0;page<(K+1023)/1024;page++){
        #pragma unroll
        for(int part=0;part<4;part++){
            int j=page*4+part;
            if constexpr(K%1024)if(j>=K/256)break;
            float v[16][8];
            #pragma unroll
            for(int r=0;r<16;r+=4){
                #pragma unroll
                for(int u=0;u<4;u++){
                    uint4 four=w[r/4*(K/2)+j*128+u*32];
                    #pragma unroll
                    for(int h=0;h<4;h++){
                        unsigned pair=reinterpret_cast<unsigned*>(&four)[h];
                        v[r+h][u*2]=__uint_as_float(pair<<16);
                        v[r+h][u*2+1]=__uint_as_float(pair&0xffff0000);
                    }
                }
            }
            auto x=reinterpret_cast<const float4*>(inputs[page].logits)+part*16384+start*64+lane;
            #pragma unroll
            for(int k=0;k<8;k++){
                #pragma unroll
                for(int t=0;t<8;t+=4){
                    float4 vec=x[t*64+k*32];
                    #pragma unroll
                    for(int q=0;q<4;q++){
                        float value=reinterpret_cast<float*>(&vec)[q];
                        #pragma unroll
                        for(int r=0;r<16;r++)sums[r][t+q]=fmaf(v[r][k],value,sums[r][t+q]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int b=0;b<8;b+=2){
        float tmp[32];
        #pragma unroll
        for(int k=0;k<32;k++)tmp[k]=sums[k%16][b+k/16];
        float sum=fold(tmp);
        y[(start+b+lane/16)*stride+base+lane%16]=Sigmoid?sigmoid(sum):sum;
    }
}

#ifdef __HIP__
// A wave multiplies 32 rows by 64 tokens. Both inputs are already in
// tensor_offset order, so each K step needs six aligned vector loads.
template<int N,int K,bool Sigmoid,int T>
__global__ void mma_vec(const Scratch* w,const Scratch* x,float* y){
    using B8 = short __attribute__((ext_vector_type(8)));
    using F8 = float __attribute__((ext_vector_type(8)));
    constexpr int stride=sizeof(Scratch)/4;
    int row=blockIdx.x*32, t=threadIdx.x/32*T, lane=threadIdx.x%32;
    F8 acc[2][T/16]={};
    const auto a=reinterpret_cast<const B8*>(w[row/page_rows<K>].logits)+lane;
    for(int page=0;page<(K+1023)/1024;page++){
        const auto b=reinterpret_cast<const B8*>(x[page].logits)+lane;
        #pragma unroll 4
        for(int k=0;k<min(1024,K-page*1024);k+=16){
            B8 av[2];
            #pragma unroll
            for(int i=0;i<2;i++)
                av[i]=a[((row%page_rows<K>/16+i)*(K/16)+page*64+k/16)*32];
            #pragma unroll
            for(int j=0;j<T/16;j++){
                B8 bv=b[((t/16+j)*64+k/16)*32];
                #pragma unroll
                for(int i=0;i<2;i++)
                    acc[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bv,av[i],acc[i][j]);
            }
        }
    }
    for(int i=0;i<2;i++)
        for(int j=0;j<T/16;j++)
            for(int q=0;q<8;q++){
                float v=acc[i][j][q];
                y[(t+j*16+lane/16*8+q)*stride+row+i*16+lane%16]=Sigmoid?sigmoid(v):v;
            }
}
#else
// One block covers 32 rows and the full 256-token prompt tile.
template<int N,int K,bool Sigmoid,int T>
__global__ void mma_vec(const Scratch* w,const Scratch*x,float*y){
    int row=blockIdx.x*32,t=blockIdx.y*T*4+threadIdx.x/32*T,l=threadIdx.x%32;
    const unsigned* a=reinterpret_cast<const unsigned*>(w[row/page_rows<K>].logits)+row%page_rows<K>*K/2+l*4;
    float acc[2][T/8][4]={};
    #pragma unroll 1
    for(int page=0;page<(K+1023)/1024;page++){
        const unsigned* b=reinterpret_cast<const unsigned*>(x[page].logits)+t*512+l*4;
        #pragma unroll 4
        for(int k=0;k<min(1024,K-page*1024);k+=16){
            unsigned av[4][2],bv[T/8][2];
            #pragma unroll
            for(int u=0;u<2;u++){
                uint4 aw=*reinterpret_cast<const uint4*>(a+page*16384+k*16+128*u);
                #pragma unroll
                for(int r=0;r<4;r++)av[r][u]=reinterpret_cast<unsigned*>(&aw)[r];
                #pragma unroll
                for(int h=0;h<T/32;h++){
                    uint4 bw=*reinterpret_cast<const uint4*>(b+16384*h+k*16+128*u);
                    #pragma unroll
                    for(int r=0;r<4;r++)bv[h*4+r][u]=reinterpret_cast<unsigned*>(&bw)[r];
                }
            }
            #pragma unroll
            for(int i=0;i<2;i++){
                #pragma unroll
                for(int j=0;j<T/8;j++){
                    auto o=acc[i][j];
                    mma_bf16(o,av[2*i],av[2*i+1],bv[j]);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++)
        for(int j=0;j<T/8;j++)
            for(int q=0;q<4;q++){
                float v=acc[i][j][q];
                y[(t+j*8+l%4*2+q%2)*(sizeof(Scratch)/4)+row+16*i+l/4+q/2*8]=Sigmoid?sigmoid(v):v;
            }
}
#endif
template<int N,int K=3072,bool Sigmoid=false>
void wide_projection(const Scratch* pages,const Scratch* inputs,float* y){
    if(tensor_prefill()){
#ifdef NC_BLAS
        if(auto ctx=dense::current){
            if(!ctx->run(N,K,pages,inputs,y))ctx->failed=true;
            else if constexpr(Sigmoid)dense::apply_sigmoid<<<N,256>>>(y,N);
            return;
        }
#endif
        mma_vec<N,K,Sigmoid,64><<<dim3(N/32,1),128>>>(pages,inputs,y);
        return;
    }
    constexpr int warps=K==1536?4:8;
    project_tile<N,K,Sigmoid,warps><<<N*2/warps,warps*32>>>(pages,inputs,y);
}
template<int N,int K=3072>
void expand8(const void* w,Scratch* pages,bool tc){
    constexpr int part=K>4096?4096:K;
    expand_projection<N,K,false,false,false,true><<<dim3(N,K/part),part/8>>>(
        (const unsigned*)w,pages,nullptr,tc);
}
template<int Hidden>
void prepare_feed(const Feed* f,Scratch* pages){
    if(!f->in){
        expand8<Hidden>(f->low_in,pages,nc::tensor_prefill());
        expand8<3072,Hidden>(f->low_out,pages+Hidden/128,nc::tensor_prefill());
        return;
    }
    expand_projection<Hidden,3072,false,true><<<Hidden,384>>>((const unsigned*)f->in,pages,nullptr,nc::tensor_prefill());
    expand_projection<3072,Hidden,true,true><<<dim3(3072,Hidden/4096),512>>>(
        (const unsigned*)f->out,pages+Hidden/128,f->offsets,nc::tensor_prefill());
}
template<int Hidden>
void wide_feed(const Feed* f,Scratch* s,Scratch* pages){
    constexpr int weights=Hidden/128+3072/page_rows<Hidden>;
    static_assert(weights+Hidden/1024<=256);
    auto input=pages+weights;
#ifdef __HIP__
    observe<3072>(s->x,f->gram_in);
#endif
    stage_input<<<dim3(64,12),256>>>(s->x,input,nc::tensor_prefill());
    wide_projection<Hidden>(pages,input,s->ffn);
    activate<sizeof(Scratch)/4><<<dim3(Hidden/256,256),256>>>(s->ffn);
#ifdef __HIP__
    observe<Hidden>(s->ffn,f->gram_out);
#endif
    stage_input<<<dim3(64,Hidden/256),256>>>(s->ffn,input,nc::tensor_prefill());
    wide_projection<3072,Hidden>(pages+Hidden/128,input,s->update);
}
// The index and attention projections can reuse the logits scratch before
// ranking, after selection and after softmax. Only full 256-token tiles
// have this workspace. Keep index ranking on the original FP32 path.
template<int N,int K=3072>
void attention_projection(const B* weights,Scratch* pages,const Scratch* input,float* out,bool q8=false,bool tc=false){
    static_assert(N%128==0 && (K==3072 || K==4096));
    if(q8)expand8<N,K>(weights,pages,tc);
    else expand_projection<N,K><<<N,K/8>>>((const unsigned*)weights,pages,nullptr,tc);
    if(tc)wide_projection<N,K>(pages,input,out);
    else project_tile<N,K,false,8><<<N/4,256>>>(pages,input,out);
}
template<int Batch> void index_keys(const Mixer* m,Scratch* s,unsigned pos) {
#ifdef __HIP__
    if constexpr(Batch==256){
        auto input=s+1;
        stage_input<<<dim3(64,12),256>>>(s->x,input,false);
        attention_projection<128,3072>(m->ik,s,input,s->idx_k);
    } else
#endif
    batch_mv<Batch,128,3072>(m->ik,s->x,s->idx_k);
    index_norm<<<Batch,256>>>(s,m->ikw,m->ikb,m->keys,pos);
}
template<int Batch> void index_attention(const Mixer* m,Scratch* s,unsigned pos) {
    index_keys<Batch>(m,s,pos);
    if(pos!=~0u && pos+Batch<=2048)return;
    index_norm<<<Batch,256>>>(s,m->iqw,m->iqb,nullptr,pos);
#ifdef __HIP__
    if constexpr(Batch==256){
        auto input=s+4;
        stage_input<<<dim3(64,12),256>>>(s->idx_input,input,false);
        attention_projection<512,3072>(m->iq,s,input,s->idx_q);
    } else
#endif
    batch_mv<Batch,512,3072>(m->iq,s->idx_input,s->idx_q);
    batch_mv<Batch,4,3072>(m->iw,s->x,s->idx_w);
    if constexpr(Batch==2 || Batch==3)
        index_rank_shared<Batch><<<512,256>>>(s,m->keys,pos);
#ifndef __HIP__
    else if(Batch==256 && pos!=~0u)
        index_rank16<<<dim3(16,256),128>>>(s,m->keys,pos);
#endif
    else if(Batch>=32 && pos!=~0u && pos>=65536)
        index_rank_shared<4,true><<<dim3(Batch/4,64),256>>>(s,m->keys,pos);
    else if(Batch>=32 && pos!=~0u)
        index_rank_shared<4><<<dim3(16,Batch/4),256>>>(s,m->keys,pos);
    else index_rank_shared<1><<<dim3(128,Batch),256>>>(s,m->keys,pos);
#ifndef __HIP__
    if(Batch==256 && pos!=~0u && pos>=32768)
        index_select_compact<<<Batch,256>>>(s,pos);
    else
#endif
    index_select<<<Batch,256>>>(s,pos);
}
}
template<int Batch> int mixer(const nc::Mixer* m, const nc::Edit* edit, nc::Scratch* s,
                         float* streams,float* memory,unsigned pos,nc::Scratch* pages=nullptr,int valid=Batch) {
    using namespace nc;
    if constexpr(Batch==1) m->residual.input(streams,s->x);
    else read_streams<<<Batch,256>>>(streams,m->residual.read,m->residual.scale,s->x);
#ifdef __HIP__
    if constexpr(Batch==256)observe<3072>(s->x,m->gram);
#endif
    if (m->cq) {
        auto* h=reinterpret_cast<History*>(memory);
#ifdef __HIP__

        if(!m->q && Batch!=256){
            constexpr int width=nc_verification(Batch)?Batch:4;
            static_assert(Batch%width==0);
            for(int i=0;i<Batch;i+=width){
                auto q=[&](int j){return reinterpret_cast<const B*>(m->low[j]);};
                four<width,true><<<18432/4,128>>>(m->low[0],s[i].x,s[i].q,
                    {q(1),q(2),q(3),nullptr,nullptr,s+i});
            }
            batch_mv<Batch,72,3072,true>(m->beta,s->x,s->beta);
            batch_mv<Batch,24,3072,true>(m->decay,s->x,s->decay);
        }else
#endif
        if constexpr(nc_verification(Batch)) {
            if(m->low[0]){
                auto q=[&](int i){return reinterpret_cast<const B*>(m->low[i]);};
                four<Batch,true><<<18528/4,128>>>(m->low[0],s->x,s->q,{q(1),q(2),q(3),q(4),q(5),s});
            }else packed_dense<Batch,3072,3072,false,false,false,ProjectionGroup::GDP><<<18528/4,128>>>(
                (const unsigned*)m->q,s->x,s->q,nullptr,nullptr,{m->k,m->v,m->gate,m->beta,m->decay,s});
        } else {
            if constexpr(Batch==256){
                stage_input<<<dim3(64,12),256>>>(s->x,pages+recurrent_pages::input,nc::tensor_prefill());
                wide_projection<9216>(pages+recurrent_pages::key,pages+recurrent_pages::input,s->k);
                wide_projection<4608>(pages+recurrent_pages::value,pages+recurrent_pages::input,s->v);
                wide_projection<3072>(pages+recurrent_pages::query,pages+recurrent_pages::input,s->q);
                wide_projection<1536>(pages+recurrent_pages::gate,pages+recurrent_pages::input,s->gate);
            } else {
                batch_mv<Batch,3072,3072,true>(m->q,s->x,s->q);
                batch_mv<Batch,9216,3072,true>(m->k,s->x,s->k);
                batch_mv<Batch,4608,3072,true>(m->v,s->x,s->v);
                batch_mv<Batch,1536,3072,true>(m->gate,s->x,s->gate);
            }
            batch_mv<Batch,72,3072,true>(m->beta,s->x,s->beta);
            batch_mv<Batch,24,3072,true>(m->decay,s->x,s->decay);
        }
        conv_scan<Batch><<<66,256>>>(s,m->cq,m->ck,m->cv,h,valid);
        if constexpr(Batch>=32){
            delta_factors<<<dim3(24,Batch),128>>>(s,m->a,m->bias);
            prompt_delta<Batch><<<384,128>>>(s,h,s->attention,valid);
        }
        else delta_scan<Batch><<<384,128>>>(s,m->a,m->bias,h);
        group_norm<<<dim3(24,Batch),32>>>(s->attention,m->norm);
        if constexpr(Batch==256){
#ifdef __HIP__
            observe<1536>(s->attention,m->gram_o);
#endif
            stage_input<<<dim3(64,6),256>>>(s->attention,pages+recurrent_pages::input,nc::tensor_prefill());
            wide_projection<3072,1536>(pages+recurrent_pages::output,pages+recurrent_pages::input,s->update);
        }
#ifdef __HIP__
        else if(m->q8)fixed8<Batch,3072,1536>(m->o,s->attention,s->update);
#endif
        else batch_mv<Batch,3072,1536>(m->o,s->attention,s->update);
    } else {
        const unsigned* current = pos==~0u ? &s->position : nullptr;
        if(!current && pos>=(m->keys?262144:2048)) return cudaErrorInvalidValue;
        if(m->keys) index_attention<Batch>(m,s,pos);
#ifdef __HIP__
        const bool q8=m->q8, attn_tc=tensor_prefill();
#else
        constexpr bool q8=false, attn_tc=false;
#endif
#ifdef __HIP__
        if(m->q8 && Batch!=256){
            fixed8<Batch,4096,3072>(m->q,s->x,s->q);
            fixed8<Batch,256,3072>(m->k,s->x,s->k);
            fixed8<Batch,256,3072>(m->v,s->x,s->v);
        }else
#endif
        if constexpr(nc_verification(Batch)) {
            packed_dense<Batch,4096,3072,false,false,false,ProjectionGroup::Attention><<<4608/4,128>>>(
                (const unsigned*)m->q,s->x,s->q,nullptr,nullptr,{m->k,m->v,m->gate,m->beta,m->decay,s});
        }
        else if constexpr(Batch==256){
            // Share one interleaved input across Q/K/V. Each launch consumes
            // its own expanded weights before the next one reuses the pages.
            auto input=s+4096/128;
            stage_input<<<dim3(64,12),256>>>(s->x,input,attn_tc);
            attention_projection<4096>(m->q,s,input,s->q,q8,attn_tc);
            attention_projection<256>(m->k,s,input,s->k,q8,attn_tc);
            attention_projection<256>(m->v,s,input,s->v,q8,attn_tc);
        }else {
            batch_mv<Batch,4096,3072>(m->q,s->x,s->q);
            batch_mv<Batch,256,3072>(m->k,s->x,s->k);
            batch_mv<Batch,256,3072>(m->v,s->x,s->v);
        }
        save_batch<<<Batch,256>>>(memory,s,pos);
        unsigned tiles=current?256u:min(256u,(pos+Batch+7)/8);
        attention_dot<<<dim3(Batch,(tiles+1)/2),128>>>(memory,s,pos);
        if constexpr(Batch>=32)attend<8,512><<<dim3(2,Batch),256>>>(memory,s,pos);
        else attend<2,2048><<<dim3(8,Batch),256>>>(memory,s,pos);
        if constexpr(Batch==256){
            auto input=s+24;
#ifdef __HIP__
            observe<4096>(s->attention,m->gram_o);
#endif
            stage_input<<<dim3(64,16),256>>>(s->attention,input,attn_tc);
            attention_projection<3072,4096>(m->o,s,input,s->update,q8,attn_tc);
        }
#ifdef __HIP__
        else if(q8)fixed8<Batch,3072,4096>(m->o,s->attention,s->update);
#endif
        else batch_mv<Batch,3072,4096>(m->o,s->attention,s->update);
    }
    for(int j=0;j<Batch;j++) edit->apply(s[j].update);
    if constexpr(Batch==1) m->residual.output(streams,s->update);
    else write_streams<<<dim3(12,Batch),256>>>(streams,m->residual.keep,m->residual.write,s->update,nullptr);
    return cudaGetLastError();
}
extern "C" int nc_shortcut(const nc::Feed* f,nc::Scratch* s,float* streams) {
    nc::read_streams<<<1,256>>>(streams,f->shortcut,f->scale,s->skip);
    return cudaGetLastError();
}
// Transpose both planes so one warp can skip a zero input pair for 128 rows.
template<bool Compact>
__global__ void transpose_down(const unsigned char* src,unsigned char* dst) {
    src+=size_t(blockIdx.y)*RawBytes;
    dst=expert_matrix(dst,blockIdx.y,Compact?CompactBytes:RawBytes);
    unsigned i=blockIdx.x*256+threadIdx.x;
    dst[i%2048*768+i/2048]=src[i];
    if constexpr(Compact) {
        if(i<768*16){
            const auto scales=src+Payload+i*8;
            unsigned lo=255;
            for(int k=0;k<8;k++)lo=min(lo,unsigned(scales[k]));
            unsigned word=lo<<24;
            for(int k=0;k<8;k++)word|=(scales[k]-lo)<<(3*k);
            reinterpret_cast<unsigned*>(dst+Payload)[i%16*768+i/16]=word;
        }
    } else if(i<768*128)dst[Payload+i%128*768+i/128]=src[Payload+i];
}
extern "C" int nc_transpose_down(const unsigned char* src,unsigned char* dst,unsigned compact) {
    if(compact) transpose_down<true><<<dim3(Payload/256,512),256>>>(src,dst);
    else transpose_down<false><<<dim3(Payload/256,512),256>>>(src,dst);
    return cudaGetLastError();
}
#ifdef __HIP__
// Elect the earliest verification row for each expert. Its block visits
// the union of nonzero activation pairs, but accumulates only the active
// terms of each row, preserving both FMA and warp reduction order.
template<int Batch>
__global__ void shared_sparse_down(const unsigned char* bank,nc::Scratch* s){
    int token=blockIdx.y/10,slot=blockIdx.y%10;
    int lane=threadIdx.x%32,col=threadIdx.x/32;
    int id=s[token].ids[slot];
    int dest[Batch];
    #pragma unroll
    for(int t=0;t<Batch;t++){
        int other=lane<10?s[t].ids[lane]:-1;
        dest[t]=__ffs((unsigned)__ballot_sync(NC_MASK,other==id))-1;
        if(t<token && dest[t]>=0)return;
    }
    auto base=expert_matrix(bank,id,CompactBytes);
    auto w=(const unsigned*)(base+blockIdx.x*128+lane*4);
    __shared__ unsigned scales[2048];
    unsigned r=threadIdx.x%128;
    for(unsigned tile=threadIdx.x/128;tile<16;tile+=8)
        scales[tile*128+r/4+(r%4)*32]=reinterpret_cast<const unsigned*>(base+Payload)[tile*768+blockIdx.x*128+r];
    __syncthreads();
    Fp4Unpack fp;
    float acc[Batch][4]={};
    for(int half=0;half<2;half++){
        float2 src[Batch]={};
        unsigned all=0,active[Batch]={};
        #pragma unroll
        for(int t=0;t<Batch;t++)if(dest[t]>=0){
            src[t]=reinterpret_cast<const float2*>(s[t].hidden+dest[t]*4096)[(half*32+lane)*32+col];
            active[t]=__ballot_sync(NC_MASK,src[t].x!=0 || src[t].y!=0);
            all|=active[t];
        }
        for(unsigned mask=all;mask;mask&=mask-1){
            unsigned j=__ffs(mask)-1,i=(half*32+j)*32+col;
            unsigned pair=w[i*192];
            #pragma unroll
            for(int k=0;k<4;k++){
                auto p=fp.decode(pair>>(8*k));
                unsigned code=scales[i/128*128+k*32+lane],e=(code>>24)+((code>>(i/16%8*3))&7);
                float scale=__uint_as_float(e?e<<23:0x00400000u);
                #pragma unroll
                for(int t=0;t<Batch;t++)if((active[t]>>j)&1){
                    float x=__shfl_sync(NC_MASK,src[t].x,j),y=__shfl_sync(NC_MASK,src[t].y,j);
                    acc[t][k]=fmaf(fmaf(p.y,y,__fmul_rn(p.x,x)),scale,acc[t][k]);
                }
            }
        }
    }
    __shared__ float tmp[128][33];
    #pragma unroll
    for(int t=0;t<Batch;t++)if(dest[t]>=0){
        __syncthreads();
        for(int k=0;k<4;k++)tmp[lane*4+k][col]=acc[t][k];
        __syncthreads();
        for(int k=0;k<4;k++){
            float y=warp_sum(tmp[col*4+k][lane]);
            if(!lane)s[t].parts[dest[t]*768+blockIdx.x*128+col*4+k]=y;
        }
    }
}
#endif
// Optional isolated benchmark only. Select the instrumented kernel before
// graph capture. Count each skipped pair once for all 768 output rows.
static thread_local bool trace_down=false;
__device__ unsigned long long skipped_down;
extern "C" int nc_down_counter(unsigned long long* value,int enabled) {
    trace_down=enabled!=0;
    return cudaMemcpyFromSymbol(value,skipped_down,sizeof(*value));
}
template<int Stride,bool Compact,bool Trace=false,int Columns=1>
__global__ void sparse_down(const unsigned char* bank,const int* ids,const float* x,float* y) {
    // Two columns per warp let GB10 schedule more blocks while waiting
    // for sparse loads. Keep the same 32 partial sums and reduction order.
    static_assert(Columns==1 || Columns==2);
    constexpr int warps=32/Columns;
    Fp4Unpack fp4;
    unsigned index=blockIdx.y;
    int t=index/10,slot=index%10;
    unsigned lane=threadIdx.x%32, col=threadIdx.x/32;
    unsigned row=blockIdx.x*128+lane*4;
    auto base=expert_matrix(bank,ids[t*Stride+slot],Compact?CompactBytes:RawBytes);
    auto w=(const unsigned*)(base+row);
    __shared__ unsigned scales[Compact?2048:1];
    if constexpr(Compact){
        unsigned r=threadIdx.x%128;
        for(unsigned tile=threadIdx.x/128;tile<16;tile+=warps/4)
            scales[tile*128+r/4+(r%4)*32]=reinterpret_cast<const unsigned*>(base+Payload)[tile*768+blockIdx.x*128+r];
        __syncthreads();
    }
    auto s=w+Payload/4;
    auto a=(const float2*)(x+t*Stride+slot*4096);
    float2 low[Columns],high[Columns];
    #pragma unroll
    for(int part=0;part<Columns;part++){
        unsigned c=col+part*warps;
        low[part]=a[lane*32+c];
        high[part]=a[(lane+32)*32+c];
    }
    float partial[Columns][4]={};
    #pragma unroll
    for(int part=0;part<Columns;part++){
        unsigned c=col+part*warps;
        float2 lo=low[part],hi=high[part];
        auto acc=partial[part];
        unsigned masks[]={(unsigned)__ballot_sync(NC_MASK,lo.x!=0 || lo.y!=0),
                          (unsigned)__ballot_sync(NC_MASK,hi.x!=0 || hi.y!=0)};
        if constexpr(Trace){
            if(!blockIdx.x && !lane)
                atomicAdd(&skipped_down,768ull*(64-__popc(masks[0])-__popc(masks[1])));
        }
        #pragma unroll
        for(int half=0;half<2;half++){
          float2 source=half?hi:lo;
          for(unsigned mask=masks[half];mask;mask&=mask-1){
            unsigned j=__ffs(mask)-1;
            unsigned i=(half*32+j)*32+c;
            float2 v={__shfl_sync(NC_MASK,source.x,j),__shfl_sync(NC_MASK,source.y,j)};
            unsigned pair=w[i*192],sc=Compact?0:s[i/16*192];
            #pragma unroll
            for(int k=0;k<4;k++){
                auto p=fp4.decode(pair>>(8*k));
                unsigned e=(sc>>(8*k))&255;
                if constexpr(Compact){
                    unsigned code=scales[i/128*128+k*32+lane];
                    e=(code>>24)+((code>>(i/16%8*3))&7);
                }
                acc[k]=fmaf(fmaf(p.y,v.y,__fmul_rn(p.x,v.x)),__uint_as_float(e?e<<23:0x00400000u),acc[k]);
            }
          }
        }
    }
    __shared__ float tmp[128][33];
    #pragma unroll
    for(int part=0;part<Columns;part++)
        for(int k=0;k<4;k++)tmp[lane*4+k][col+part*warps]=partial[part][k];
    __syncthreads();
    for(int k=0;k<4*Columns;k++){
        unsigned out=col*(4*Columns)+k;
        float sum=warp_sum(tmp[out][lane]);
        if(!lane)y[t*Stride+slot*768+blockIdx.x*128+out]=sum;
    }
}
#ifdef __HIP__
// Compact W1 during MTP verification. Each wave computes two rows with
// the same input pairs. Keep project()'s FP32 FMA and reduction order,
// then apply activate() before writing the hidden values to scratch.
__global__ void verify_w1(const unsigned char* bank,nc::Scratch* s){
    unsigned slot=blockIdx.y%10,lane=threadIdx.x%32;
    s+=blockIdx.y/10;
    unsigned row=((blockIdx.x+blockIdx.z*gridDim.x)*4+threadIdx.x/32)*2;
    auto matrix=expert_matrix(bank,s->ids[slot],CompactBytes);
    auto weights=reinterpret_cast<const unsigned*>(matrix);
    auto scales=reinterpret_cast<const unsigned*>(matrix+Payload);
    auto input=reinterpret_cast<const float2*>(s->narrow);
    unsigned w[2][3],q[2][3];
    for(int r=0;r<2;r++)for(int i=0;i<3;i++){
        w[r][i]=weights[(row+r)*96+i*32+lane];
        q[r][i]=scales[(row+r)*3+i];
    }
    float sum[2]={};
    #pragma unroll
    for(int i=0;i<3;i++){
        #pragma unroll
        for(int j=0;j<4;j++){
            auto x=input[i*128+j*32+lane];
            #pragma unroll
            for(int r=0;r<2;r++){
                auto v=Fp4Perm{}.decode(w[r][i]>>(8*j));
                unsigned code=q[r][i];
                unsigned e=(code>>24)+((code>>(6*j+lane/16*3))&7);
                float factor=__uint_as_float(max(e<<23,0x00400000u));
                float dot=fmaf(v.y,x.y,__fmul_rn(v.x,x.x));
                sum[r]=fmaf(dot,factor,sum[r]);
            }
        }
    }
    for(int r=0;r<2;r++){
        float v=warp_sum(sum[r]);
        if(!lane){
            v=16.f*tanhf(fmaxf(0.f,v)/16.f);
            s->hidden[slot*4096+row+r]=v*v;
        }
    }
}
#endif
// Single-token and batched paths use the same bank layout and dot order.
template<int Rows,int Cols,int Stride>
void expert_project(dim3 grid,cudaStream_t stream,const unsigned char* bank,bool compact,
                    const int* ids,const float* input,float* output) {
    if constexpr(Cols==4096) {
        if(trace_down) {
            if(compact) sparse_down<Stride,true,true><<<dim3(6,grid.y),1024,0,stream>>>(bank,ids,input,output);
            else sparse_down<Stride,false,true><<<dim3(6,grid.y),1024,0,stream>>>(bank,ids,input,output);
        } else if(compact) {
#ifdef __HIP__
            sparse_down<Stride,true><<<dim3(6,grid.y),1024,0,stream>>>(bank,ids,input,output);
#else
            sparse_down<Stride,true,false,2><<<dim3(6,grid.y),512,0,stream>>>(bank,ids,input,output);
#endif
        }
        else sparse_down<Stride,false><<<dim3(6,grid.y),1024,0,stream>>>(bank,ids,input,output);
        return;
    }
    if(compact) project<Rows,Cols,Stride,true,true><<<grid,128,0,stream>>>(bank,ids,input,output);
    else project<Rows,Cols,Stride,false,true><<<grid,128,0,stream>>>(bank,ids,input,output);
}
namespace nc {
// Only needed to describe the fork and join during graph capture.
struct Fork {
    cudaStream_t stream=nullptr;
    cudaEvent_t start=nullptr,done=nullptr;
    cudaError_t init() {
        if(auto e=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking))return e;
        if(auto e=cudaEventCreateWithFlags(&start,cudaEventDisableTiming))return e;
        return cudaEventCreateWithFlags(&done,cudaEventDisableTiming);
    }
    void clear() {
        if(start) cudaEventDestroy(start);
        if(done) cudaEventDestroy(done);
        if(stream) cudaStreamDestroy(stream);
        *this={};
    }
};
static thread_local Fork branch;
}
#ifdef __HIP__
// One block per routed layer. Count only verified windows, including
// rejected proposals: all of their matrices had to be read.
__global__ void pick_w1_swap(unsigned* state,const nc::Scratch* s,int batch,unsigned period){
    unsigned t=threadIdx.x;
    auto counts=state+512, step=counts+512;
    unsigned now=step[0]+1;
    unsigned hits=0;
    for(int j=0;j<batch*10;j++)hits+=s[j/10].ids[j%10]==t;
    unsigned v=counts[t]+hits;
    counts[t]=now%32==0?v/2:v;
    // Only pay for a two-way exchange on a miss-heavy verification window.
    __shared__ unsigned misses,high[512],low[512];
    if(t<32){
        bool cold=t<batch*10 && !state[s[t/10].ids[t%10]];
        unsigned n=__popc((unsigned)__ballot_sync(NC_MASK,cold));
        if(!t)misses=n;
    }
    high[t]=state[t]?0:v*512+t;
    low[t]=state[t]?v*512+t:~0u;
    __syncthreads();
    if(!t){step[0]=now;step[1]=512;}
    if(now%period || misses<4*batch)return;
    for(int j=256;j;j/=2){
        if(t<j){high[t]=max(high[t],high[t+j]);low[t]=min(low[t],low[t+j]);}
        __syncthreads();
    }
    if(!t && low[0]!=~0u && high[0]/512>=low[0]/512+3){
        step[1]=high[0]%512;
        step[2]=low[0]%512;
    }
}
// No backing mirror. Exchange each vector once and then publish the
// new addresses on the same stream before the next consumer can run.
__global__ void exchange_w1(unsigned char** table,const unsigned* state){
    unsigned a=state[1025],b=state[1026];
    if(a>=512)return;
    auto x=(uint4*)table[a],y=(uint4*)table[b];
    for(int i=blockIdx.x*256+threadIdx.x;i<CompactBytes/16;i+=gridDim.x*256){
        uint4 tmp=x[i];x[i]=y[i];y[i]=tmp;
    }
}
__global__ void publish_w1(unsigned char** table,unsigned* state){
    unsigned a=state[1025],b=state[1026];
    if(a>=512)return;
    auto tmp=table[a];table[a]=table[b];table[b]=tmp;
    state[a]=1;state[b]=0;
}
__global__ void count_decode_routes(const nc::Scratch* s,unsigned* counts,int rows){
    unsigned i=threadIdx.x;
    if(i<rows*10)atomicAdd(counts+s[i/10].ids[i%10],1u);
}
#endif
// Routing reads the pre-mixer shortcut, so its weights can stream in while
// the main branch runs attention/GDP and the shared FFN. Each branch owns
// disjoint Scratch fields until the join before the residual write.
template<int Batch> int route_early(const nc::Feed* f,nc::Scratch* s) {
    using namespace nc;
    constexpr int step=sizeof(Scratch)/4;
    cudaStream_t route=branch.stream?branch.stream:cudaStreamPerThread;
    if(branch.stream){
        if(auto e=cudaEventRecord(branch.start,cudaStreamPerThread))return e;
        if(auto e=cudaStreamWaitEvent(route,branch.start))return e;
    }
#ifdef __HIP__
    if(f->router8)fixed8<Batch,512,3072,true>(f->router,s->skip,s->scores,route);
    else
#endif
    packed_dense<Batch,512,3072,true><<<dense_grid<Batch>(512),128,0,route>>>(
        reinterpret_cast<const unsigned*>(f->router),s->skip,s->scores);
#ifdef __HIP__
    if(f->projection8)fixed8<Batch,768,3072>(f->down,s->skip,s->narrow,route);
    else
#endif
    packed_dense<Batch,768,3072><<<dense_grid<Batch>(768),128,0,route>>>(
        reinterpret_cast<const unsigned*>(f->down),s->skip,s->narrow);
    select_routes<step><<<dim3(1,Batch),32,0,route>>>(s->scores,f->bias,s->ids,s->weights);
#ifdef __HIP__
    if constexpr(Batch<=3)if(f->histogram)
        count_decode_routes<<<1,32,0,route>>>(s,f->histogram,Batch);
#endif
    // Keep the same strip of rows hot across all prompt routes.
    constexpr int stride=Batch==1?0:sizeof(Scratch)/4;
    dim3 first=Batch==1?dim3(1024,10):dim3(16,10*Batch,64);
    dim3 second=Batch==1?dim3(192,10):dim3(4,10*Batch,48);
#ifdef __HIP__
    if((Batch==2 || Batch==3) && f->compact_in){
        verify_w1<<<dim3(8,10*Batch,64),128,0,route>>>(f->first,s);
    }else
#endif
    {
        expert_project<4096,768,stride>(first,route,f->first,f->compact_in,s->ids,s->narrow,s->hidden);
        activate<step><<<dim3(160,Batch),256,0,route>>>(s->hidden);
    }
#ifdef __HIP__
    if constexpr(Batch==2 || Batch==3){
        if(f->compact_out && !trace_down){
            shared_sparse_down<Batch><<<dim3(6,10*Batch),1024,0,route>>>(f->second,s);
        }else{
            expert_project<768,4096,stride>(second,route,f->second,f->compact_out,s->ids,s->hidden,s->parts);
        }
    }else
#endif
    expert_project<768,4096,stride>(second,route,f->second,f->compact_out,s->ids,s->hidden,s->parts);
    reduce<step><<<dim3(3,Batch),256,0,route>>>(s->parts,s->weights,s->narrow);
    norm<step><<<dim3(1,Batch),256,0,route>>>(s->narrow,f->norm);
#ifdef __HIP__
    if(f->projection8)fixed8<Batch,3072,768>(f->up,s->narrow,s->extra,route);
    else
#endif
    packed_dense<Batch,3072,768><<<dense_grid<Batch>(3072),128,0,route>>>((const unsigned*)f->up,s->narrow,s->extra);
#ifdef __HIP__
    if constexpr(Batch==2 || Batch==3){
        if(branch.stream && f->residency){
            auto table=(unsigned char**)f->first;
            pick_w1_swap<<<1,512,0,route>>>(f->residency,s,Batch,f->swap_period);
            exchange_w1<<<128,256,0,route>>>(table,f->residency);
            publish_w1<<<1,1,0,route>>>(table,f->residency);
        }
    }
#endif
    if(branch.stream) {
        if(auto e=cudaEventRecord(branch.done,route))return e;
    }
    return cudaGetLastError();
}
template<int Batch> int feed(const nc::Feed* f,const nc::Edit* edit,nc::Scratch* s,float* streams,nc::Scratch* pages=nullptr) {
    using namespace nc;
    if constexpr(Batch==1) f->residual.input(streams,s->x);
    else read_streams<<<Batch,256>>>(streams,f->residual.read,f->residual.scale,s->x);
    constexpr int step=sizeof(Scratch)/4;
    if (f->router) {
        if constexpr(Batch==1) {
            if(int err=route_early<Batch>(f,s))return err;
        }
        if constexpr(Batch==256)wide_feed<4096>(f,s,pages);
        else if(!f->in){
            fixed8<Batch,4096,3072>(f->low_in,s->x,s->ffn);
            activate<step><<<dim3(16,Batch),256>>>(s->ffn);
            fixed8<Batch,3072,4096>(f->low_out,s->ffn,s->update);
        }
        else {
            if constexpr(nc_verification(Batch)){
                if(f->low_in)eight<Batch,4096,3072><<<1024,128>>>(f->low_in,s->x,s->ffn);
                else batch_mv<Batch,4096,3072,true>(f->in,s->x,s->ffn);
            }else batch_mv<Batch,4096,3072,true>(f->in,s->x,s->ffn);
            activate<step><<<dim3(16,Batch),256>>>(s->ffn);
            if constexpr(nc_verification(Batch)){
                if(f->low_in)eight<Batch,3072,4096><<<768,128>>>(f->low_out,s->ffn,s->update);
                else packed_dense<Batch,3072,4096,false,false,true><<<dense_grid<Batch>(3072),128>>>((const unsigned*)f->out,s->ffn,s->update,nullptr,f->offsets);
            }else packed_dense<Batch,3072,4096,false,false,true><<<dense_grid<Batch>(3072),128>>>((const unsigned*)f->out,s->ffn,s->update,nullptr,f->offsets);
        }
        if(branch.stream) {
            if(auto e=cudaStreamWaitEvent(cudaStreamPerThread,branch.done))return e;
        }
        for(int j=0;j<Batch;j++) edit->apply(s[j].extra);
    } else {
        if constexpr(Batch==256)wide_feed<12288>(f,s,pages);
        else if(!f->in){
            fixed8<Batch,12288,3072>(f->low_in,s->x,s->ffn);
            activate<step><<<dim3(48,Batch),256>>>(s->ffn);
            fixed8<Batch,3072,12288>(f->low_out,s->ffn,s->update);
        }
        else {
            if constexpr(nc_verification(Batch)){
                if(f->low_in)eight<Batch,12288,3072><<<3072,128>>>(f->low_in,s->x,s->ffn);
                else batch_mv<Batch,12288,3072,true>(f->in,s->x,s->ffn);
            }else batch_mv<Batch,12288,3072,true>(f->in,s->x,s->ffn);
            activate<step><<<dim3(48,Batch),256>>>(s->ffn);
            if constexpr(nc_verification(Batch)){
                if(f->low_in)four<Batch,false,3072,12288><<<768,128>>>(f->low_out,s->ffn,s->update);
                else packed_dense<Batch,3072,12288,false,false,true><<<dense_grid<Batch>(3072),128>>>((const unsigned*)f->out,s->ffn,s->update,nullptr,f->offsets);
            }else packed_dense<Batch,3072,12288,false,false,true><<<dense_grid<Batch>(3072),128>>>((const unsigned*)f->out,s->ffn,s->update,nullptr,f->offsets);
        }
    }
    for(int j=0;j<Batch;j++) edit->apply(s[j].update);
    if constexpr(Batch==1) f->residual.output(streams,s->update,f->router?s->extra:nullptr);
    else write_streams<<<dim3(12,Batch),256>>>(streams,f->residual.keep,f->residual.write,s->update,f->router?s->extra:nullptr);
    return cudaGetLastError();
}
extern "C" int nc_mixer(const nc::Mixer* m,const nc::Edit* e,nc::Scratch* s,float* r,float* memory,unsigned pos) {
    return mixer<1>(m,e,s,r,memory,pos);
}
extern "C" int nc_feed(const nc::Feed* f,const nc::Edit* e,nc::Scratch* s,float* r) {
    return feed<1>(f,e,s,r);
}
template<int PromptWidth> int prompt_stage(const nc::Mixer* m,const nc::Feed* f,const nc::Edit* e,
                                nc::Scratch* s,float* r,float* memory,unsigned pos) {
    if(pos!=~0u && pos>262144-PromptWidth) return cudaErrorInvalidValue;
    if(f && f->router) {
        nc::read_streams<<<PromptWidth,256>>>(r,f->shortcut,f->scale,s->skip);
        if(int err=route_early<PromptWidth>(f,s))return err;
    }
    if(m) {
        if(int err=mixer<PromptWidth>(m,e,s,r,memory,pos)) return err;
    }
    return f ? feed<PromptWidth>(f,e,s,r) : cudaSuccess;
}
// Group routes without changing the slot that receives each result.
// The indexer only needs idx_rank after the expert projections finish.
// Page zero has 262144 words. At count <= 163840 both tables fit after
// the route IDs. wide_stage supplies count in multiples of 16.
__device__ unsigned* paired_lengths(unsigned* table,int count){
    return table+1+512+count/16;
}
template<class Row> __global__ void group_routes(nc::Scratch* s,Row* rows,int count,unsigned* hist=nullptr) {
    __shared__ unsigned offsets[512];
    int t=threadIdx.x;
    offsets[t]=0;
    __syncthreads();
    for(int i=t;i<count;i+=512)atomicAdd(offsets+rows[i/10].ids[i%10],1u);
    __syncthreads();
    unsigned sum=offsets[t];
    if(hist)hist[t]+=sum;
    for(int d=1;d<512;d*=2) {
        unsigned prev=t>=d?offsets[t-d]:0;
        __syncthreads();
        sum+=prev;
        offsets[t]=sum;
        __syncthreads();
    }
    __shared__ unsigned groups;
    if(!t) groups=0;
    unsigned start=t?offsets[t-1]:0;
    __syncthreads();
    // A descriptor packs the expert (9 bits), length minus one (4 bits)
    // and starting route. At most ceil(count/16)+512 groups are needed.
    unsigned* table=s->idx_rank+count;
    if(sum>start) {
        unsigned base=atomicAdd(&groups,(sum-start+15)/16);
        // Mark pairs separately so the down projection keeps its 16-route layout.
        for(unsigned j=start;j<sum;j+=16,++base){
            table[1+base]=(j<<13)|((min(sum-j,16u)-1)<<9)|t;
            paired_lengths(table,count)[base]=((j-start)&16)?0:min(sum-j,32u);
        }
    }
    for(int i=t;i<count;i+=512)
        s->idx_rank[atomicSub(offsets+rows[i/10].ids[i%10],1u)-1]=i;
    __syncthreads();
    if(!t)*table=groups;
}
// Each warp unpacks four rows once for up to sixteen tokens of the same expert.
// Keep lane pairing, FMA order and warp reduction identical to project().
template<bool Compact,class Row>
__global__ void grouped_input(const unsigned char* bank,nc::Scratch* s,Row* rows,int count) {
    Fp4Unpack fp4;
    const unsigned* table=s->idx_rank+count;
    if(blockIdx.y>=*table)return;
    unsigned desc=table[1+blockIdx.y], len=1+((desc>>9)&15);
    constexpr int R=4;
    int lane=threadIdx.x%32,row=(blockIdx.x*4+threadIdx.x/32)*R;
    auto matrix=expert_matrix(bank,desc&511,Compact?CompactBytes:RawBytes);
    unsigned routes[16];
    float sums[R][16]={};
    #pragma unroll
    for(int k=0;k<16;k++) routes[k]=s->idx_rank[(desc>>13)+(k<len?k:0)];
    #pragma unroll 1
    for(int b=0;b<3;b++) {
        unsigned word[R],q[R];
        #pragma unroll
        for(int r=0;r<R;r++){
            word[r]=reinterpret_cast<const unsigned*>(matrix)[(row+r)*96+b*32+lane];
            if constexpr(Compact)q[r]=reinterpret_cast<const unsigned*>(matrix+Payload)[(row+r)*3+b];
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            unsigned i=b*128+j*32+lane;
            float2 v[R];
            float factors[R];
            #pragma unroll
            for(int r=0;r<R;r++){
                v[r]=fp4.decode(word[r]>>(8*j));
                unsigned e=Compact?(q[r]>>24)+((q[r]>>(j*6+lane/16*3))&7):matrix[Payload+(row+r)*24+i/16];
                factors[r]=__uint_as_float(max(e<<23,0x00400000u));
            }
            #pragma unroll
            for(int k=0;k<16;k++) {
                float2 a=reinterpret_cast<const float2*>(rows[routes[k]/10].narrow)[i];
                #pragma unroll
                for(int r=0;r<R;r++)
                    sums[r][k]=fmaf(fmaf(v[r].y,a.y,__fmul_rn(v[r].x,a.x)),factors[r],sums[r][k]);
            }
        }
    }
    #pragma unroll
    for(int z=0;z<16;z+=8){
        float partial[32];
        #pragma unroll
        for(int k=0;k<8;k++) {
            #pragma unroll
            for(int r=0;r<4;r++)partial[k*4+r]=sums[r][z+k];
        }
        float sum=nc::fold(partial);
        if(z+lane/4<len){
            unsigned route=s->idx_rank[(desc>>13)+z+lane/4];
            float v=16.f*tanhf(fmaxf(0.f,sum)/16.f);
            // Transpose pairs within each half for contiguous down-projection reads.
            int pair=(row+lane%4)/2;
            int dst=(pair&1024)|((pair&31)<<5)|((pair>>5)&31);
            rows[route/10].hidden[route%10*4096+dst*2+lane%2]=v*v;
        }
    }
}
// One expert, up to eight routes. Decode each weight pair only once.
// Skip zero activation pairs separately per route, in original dot order.
template<bool Compact,class Row>
__global__ void __launch_bounds__(1024) grouped_down(const unsigned char* bank,nc::Scratch* s,Row* rows,int n){
    Fp4Perm fp4;
    constexpr int T=8;
    auto tab=s->idx_rank+n;
    int g=blockIdx.y/(16/T);
    if(g>=*tab)return;
    unsigned desc=tab[g+1], first=(blockIdx.y%(16/T))*T, len=1+((desc>>9)&15);
    if(first>=len)return;
    unsigned lane=threadIdx.x%32,col=threadIdx.x/32;
    auto base=expert_matrix(bank,desc&511,Compact?CompactBytes:RawBytes);
    auto w=(const unsigned*)(base+blockIdx.x*128+lane*4);
    // Expand four compact exponents per word once for all 16 columns.
    // Reuse the same shared storage for the final transpose.
    __shared__ union { unsigned scales[4096]; float tmp[2][128][33]; } buf;
    unsigned tile=col/2;
    if constexpr(Compact){
        uint4 code=reinterpret_cast<const uint4*>(base+Payload)[tile*192+blockIdx.x*32+lane];
        #pragma unroll
        for(int u=0;u<4;u++){
            unsigned v=col%2*4+u;
            unsigned packed=0;
            #pragma unroll
            for(int k=0;k<4;k++){
                unsigned q=reinterpret_cast<const unsigned*>(&code)[k];
                packed|=((q>>24)+((q>>(3*v))&7))<<(8*k);
            }
            buf.scales[(tile*8+v)*32+lane]=packed;
        }
    }

    float acc[T][4]={};
    __syncthreads();
    // Load one half at a time so eight routes fit in the register budget.
    #pragma unroll 1
    for(int h=0;h<2;h++){
        float2 v[T];
        #pragma unroll
        for(int t=0;t<T;t++){
            unsigned id=s->idx_rank[(desc>>13)+first+(first+t<len?t:0)];
            auto a=(const float2*)(rows[id/10].hidden+(id%10)*4096);
            v[t]=a[h*1024+col*32+lane];
        }
        // One bit per route in this lane. Broadcast the selected lane's
        // mask so the whole warp skips the same zero pairs.
        unsigned bits=0;
        #pragma unroll
        for(int t=0;t<T;t++) bits|=unsigned(v[t].x!=0||v[t].y!=0)<<t;
        unsigned active=__ballot_sync(NC_MASK,bits!=0);
        for(unsigned m=active;m;m&=m-1){
            unsigned j=__ffs(m)-1,i=(h*32+j)*32+col;
            unsigned live=__shfl_sync(NC_MASK,bits,j);
            unsigned pair=w[i*192],sc=Compact?buf.scales[i/16*32+lane]:w[Payload/4+i/16*192];
            float2 p[4];
            float scale[4];
            #pragma unroll
            for(int k=0;k<4;k++){
                p[k]=fp4.decode(pair>>(8*k));
                unsigned e=(sc>>(8*k))&255;
                // E8M0 code 0 maps to 2^-127, half the smallest normal FP32.
                // All other codes already exceed this floor after the shift.
                scale[k]=__uint_as_float(max(0x00400000u,e<<23));
            }
            #pragma unroll
            for(int t=0;t<T;t++){
                if(!(live&(1u<<t)))continue;
                float2 x={__shfl_sync(NC_MASK,v[t].x,j),__shfl_sync(NC_MASK,v[t].y,j)};
                #pragma unroll
                for(int k=0;k<4;k++)
                    acc[t][k]=fmaf(fmaf(p[k].y,x.y,__fmul_rn(p[k].x,x.x)),scale[k],acc[t][k]);
            }
        }
    }
    // Transpose two routes per barrier. Each warp reduces four outputs
    // of both routes in parallel, using the original order over columns.
    if constexpr(Compact)__syncthreads();
    #pragma unroll
    for(int t=0;t<T;t+=2){
        if(first+t>=len)return;
        if(t)__syncthreads();
        #pragma unroll
        for(int r=0;r<2;r++)
            for(int k=0;k<4;k++)buf.tmp[r][lane*4+k][col]=acc[t+r][k];
        __syncthreads();
        float dot[8];
        #pragma unroll
        for(int k=0;k<8;k++)dot[k]=buf.tmp[k/4][col*4+k%4][lane];
        float sum=nc::fold(dot);
        #pragma unroll
        for(int r=0;r<2;r++){
            unsigned id=s->idx_rank[(desc>>13)+first+(first+t+r<len?t+r:0)];
            if(lane/16==r && lane%4==0 && first+t+r<len)
                rows[id/10].parts[id%10*768+blockIdx.x*128+col*4+(lane/4)%4]=sum;
        }
    }
}
// After routing, only page zero contains live route descriptors. Store
// up to 32 groups per free page, 16 tokens x 768 BF16 elements each.
#ifdef __HIP__
// As on GB10, share W1 across two consecutive groups. Store the inputs
// in the same pair order as four bytes of one interleaved FP4 word.
using NcB8 = short __attribute__((ext_vector_type(8)));
template<class Row> __global__ void stage_expert(nc::Scratch* s,Row* rows,int count){
    unsigned g=blockIdx.y;
    auto tab=s->idx_rank+count;
    if(g>=*tab)return;
    unsigned desc=tab[1+g],len=1+((desc>>9)&15);
    int t=threadIdx.x/32,k=threadIdx.x%32;
    unsigned route=s->idx_rank[(desc>>13)+(t<len?t:0)];
    auto in=reinterpret_cast<const float2*>(rows[route/10].narrow);
    auto out=reinterpret_cast<NcB8*>(s[1+g/32].logits)+(g%32)*1536;
    NcB8 a;
    #pragma unroll
    for(int j=0;j<4;j++){
        auto v=in[blockIdx.x*128+j*32+k];
        a[j*2]=__bfloat16_as_short(__float2bfloat16(v.x));
        a[j*2+1]=__bfloat16_as_short(__float2bfloat16(v.y));
    }
    out[(blockIdx.x*16+k/2)*32+(k%2)*16+t]=a;
}
template<int R,bool Packed=false,class Row> __global__ void expert_tc(const unsigned char* bank,nc::Scratch* s,Row* rows,int count){
    auto tab=s->idx_rank+count;
    unsigned g=blockIdx.y;
    if(g>=*tab)return;
    unsigned len=paired_lengths(tab,count)[g];
    if(!len)return;
    unsigned desc=tab[1+g];
    auto matrix=expert_matrix(bank,desc&511,CompactBytes);
    int lane=threadIdx.x%32, row=(blockIdx.x*4+threadIdx.x/32)*16*R+lane%16;
    using F8=float __attribute__((ext_vector_type(8)));
    F8 acc[R][2]={};
    // Coalesce PCIe reads even though WMMA consumes one row per lane.
    // Pad the LDS stride to avoid conflicts on the transposed read.
    __shared__ unsigned tile[64*R][33];
    #pragma unroll 1
    for(int b=0;b<3;b++){
        if(b)__syncthreads();
        auto words=reinterpret_cast<const unsigned*>(matrix)+(blockIdx.x*64*R*96+b*32);
        #pragma unroll
        for(int i=0;i<16*R;i++){
            int n=i*4+threadIdx.x/32;
            tile[n][lane]=words[n*96+lane];
        }
        __syncthreads();
        unsigned scale[R];
        #pragma unroll
        for(int r=0;r<R;r++)scale[r]=reinterpret_cast<const unsigned*>(matrix+Payload)[(row+16*r)*3+b];
        #pragma unroll 4
        for(int u=0;u<16;u++){
            NcB8 w[R];
            #pragma unroll
            for(int r=0;r<R;r++){
                unsigned word=tile[threadIdx.x/32*16*R+lane%16+16*r][2*u+lane/16];
                unsigned q=scale[r];
                #pragma unroll
                for(int j=0;j<4;j++){
                    auto pair=Fp4Perm{}.decode(word>>(8*j));
                    unsigned e=(q>>24)+((q>>(j*6+u/8*3))&7);
                    float factor=__uint_as_float(max(e<<23,0x00400000u));
                    w[r][2*j]=__bfloat16_as_short(__float2bfloat16(pair.x*factor));
                    w[r][2*j+1]=__bfloat16_as_short(__float2bfloat16(pair.y*factor));
                }
            }
            #pragma unroll
            for(int z=0;z<2;z++){
                if(z && len<=16)continue;
                unsigned group=g+z;
                auto a=reinterpret_cast<const NcB8*>(s[1+group/32].logits)[group%32*1536+(b*16+u)*32+lane];
                #pragma unroll
                for(int r=0;r<R;r++)
                    acc[r][z]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,w[r],acc[r][z]);
            }
        }
    }
    for(int z=0;z<2;z++)for(int k=0;k<8;k++){
        unsigned t=z*16+lane/16*8+k;
        if(t>=len)continue;
        unsigned id=s->idx_rank[(desc>>13)+t];
        for(int r=0;r<R;r++){
            float v=16.f*tanhf(fmaxf(0.f,acc[r][z][k])/16.f);
            unsigned i=row+16*r,p=i/2,d=(p&1024)|((p&31)<<5)|((p>>5)&31);
            auto out=rows[id/10].hidden+id%10*4096;
            if constexpr(Packed)
                reinterpret_cast<nc::B*>(out)[i]=__float2bfloat16(v*v);
            else out[d*2+i%2]=v*v;
        }
    }
}
#else
__device__ unsigned pair_bf(float a,float b){
    auto h=__floats2bfloat162_rn(a,b);
    return *reinterpret_cast<unsigned*>(&h);
}
template<class Row> __global__ void stage_expert(nc::Scratch* s,Row* rows,int count){
    auto tab=s->idx_rank+count;
    int g=blockIdx.y;
    if(g>=*tab)return;
    unsigned desc=tab[1+g],len=1+((desc>>9)&15);
    unsigned t=threadIdx.x/32,l=threadIdx.x%32;
    unsigned route=s->idx_rank[(desc>>13)+(t<len?t:0)];
    auto in=reinterpret_cast<const float2*>(rows[route/10].narrow);
    auto out=reinterpret_cast<unsigned*>(s[1+g/32].logits)+(g%32)*6144;
    int k=blockIdx.x*32+l;
    float2 v=in[k];
    out[(k/4)*64+t/8*32+t%8*4+k%4]=pair_bf(v.x,v.y);
}
// Each warp restores FP4 weights for 32 rows and applies them to the
// two adjacent groups of up to 16 routes. Inspired by spark.cu's
// weight-stationary W1 prefill (src/model.cu, fa5e35d). Keep the original
// per-route MMA order. Pack BF16 in K order only for tensor_down.
template<int R,bool Packed=false,class Row> __global__ void expert_tc(const unsigned char* bank,nc::Scratch* s,Row* rows,int count){
    auto tab=s->idx_rank+count;
    unsigned g=blockIdx.y;
    if(g>=*tab)return;
    unsigned desc=tab[1+g],len=paired_lengths(tab,count)[g];
    if(!len)return;
    auto matrix=expert_matrix(bank,desc&511,CompactBytes);
    int l=threadIdx.x%32, row=(blockIdx.x*4+threadIdx.x/32)*16*R;
    auto inputs=reinterpret_cast<const unsigned*>(s[1+g/32].logits)+(g%32)*6144+l;
    auto extra=reinterpret_cast<const unsigned*>(s[1+(g+1)/32].logits)+((g+1)%32)*6144+l;
    float acc[R][4][4]={};
    Fp4Perm fp4;
    #pragma unroll 1
    for(int b=0;b<3;b++){
        unsigned q[R*2];
        #pragma unroll
        for(int r=0;r<2*R;r++)q[r]=reinterpret_cast<const unsigned*>(matrix+Payload)[(row+r*8+l/4)*3+b];
        #pragma unroll 1
        for(int u=0;u<4;u++){
            unsigned word[2*R][2];
            #pragma unroll
            for(int r=0;r<2*R;r++){
                #pragma unroll
                for(int h=0;h<2;h++)word[r][h]=reinterpret_cast<const unsigned*>(matrix)[(row+r*8+l/4)*96+b*32+u*8+h*4+l%4];
            }
            #pragma unroll
            for(int j=0;j<4;j++){
                unsigned av[2*R][2];
                #pragma unroll
                for(int r=0;r<2*R;r++){
                    unsigned e=(q[r]>>24)+((q[r]>>(j*6+u/2*3))&7);
                    float scale=__uint_as_float(max(e<<23,0x00400000u));
                    #pragma unroll
                    for(int h=0;h<2;h++){
                        auto v=fp4.decode(word[r][h]>>(8*j));
                        av[r][h]=pair_bf(v.x*scale,v.y*scale);
                    }
                }
                #pragma unroll
                for(int i=0;i<R;i++){
                    #pragma unroll
                    for(int z=0;z<4;z++){
                        auto o=acc[i][z];
                        if(z>=2 && len<=16)continue;
                        auto x=(z<2?inputs:extra)+(b*32+j*8+u*2)*64+(z%2)*32;
                        unsigned input[2]={x[0],x[64]};
                        nc::mma_bf16(o,av[2*i],av[2*i+1],input);
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int z=0;z<4;z++)
    for(int k=0;k<4;k++){
        int t=z*8+l%4*2+k%2;
        if(t<len){
            unsigned id=s->idx_rank[(desc>>13)+t];
            for(int i=0;i<R;i++){
                float v=16.f*tanhf(fmaxf(0.f,acc[i][z][k])/16.f);
                int r=row+i*16+l/4+k/2*8;
                int p=r/2,d=(p&1024)|((p&31)<<5)|((p>>5)&31);
                if constexpr(Packed){
                    auto dst=reinterpret_cast<nc::B*>(rows[id/10].hidden+id%10*4096);
                    dst[r]=__float2bfloat16(v*v);
                }else rows[id/10].hidden[id%10*4096+d*2+r%2]=v*v;
            }
        }
    }
}
#endif
#ifdef __HIP__
// One block computes up to 32 routes x 128 output columns. Each wave uses
// the same 16x16 activation tile and a different panel of W2. Unlike
// grouped_down, this uses BF16 activations. Compact W1 supplies them
// in K order; the fallback converts transposed FP32 pairs here.
template<bool Packed=false,class Row>
__global__ void tensor_down(const unsigned char* bank,nc::Scratch* s,Row* rows,int count){
    auto table=s->idx_rank+count;
    if(blockIdx.y>=*table)return;
    unsigned desc=table[blockIdx.y+1],len=1+((desc>>9)&15);
    constexpr int Groups=Packed?2:1;
    if constexpr(Packed){
        len=paired_lengths(table,count)[blockIdx.y];
        if(!len)return; // The preceding block handles this half of the pair.
    }
    auto base=expert_matrix(bank,desc&511,CompactBytes);
    auto weights=reinterpret_cast<const unsigned*>(base);
    auto scales=reinterpret_cast<const unsigned*>(base+Payload);
    unsigned lane=threadIdx.x%32;
    unsigned col=blockIdx.x*128+threadIdx.x/32*16+lane%16;
    unsigned route=threadIdx.x/16;
    // Fill incomplete tiles from a valid route. Discard padded results below.
    auto ids=s->idx_rank+(desc>>13);
    unsigned id=ids[route<len?route:0];
    auto hidden=rows[id/10].hidden+(id%10)*4096;
    unsigned other=ids[route+16<len?route+16:0];
    auto high=rows[other/10].hidden+(other%10)*4096;
    __shared__ NcB8 tile[Groups][8][32];
    using F8=float __attribute__((ext_vector_type(8)));
    F8 acc[Groups]={};
    Fp4Perm fp4;
    for(int b=0;b<32;b++){
        NcB8 input,second;
        int u=threadIdx.x%16;
        if constexpr(Packed){
            second=reinterpret_cast<const NcB8*>(high)[b*16+u];
            input=reinterpret_cast<const NcB8*>(hidden)[b*16+u];
        }else for(int j=0;j<4;j++){
            // Undo the 32x32 pair transpose in expert_tc.
            int pair=b*64+u*4+j;
            int offset=(pair&1024)|((pair&31)<<5)|((pair>>5)&31);
            input[2*j]=__bfloat16_as_short(__float2bfloat16(hidden[offset*2]));
            input[2*j+1]=__bfloat16_as_short(__float2bfloat16(hidden[offset*2+1]));
        }
        __syncthreads();
        tile[0][u/2][route+16*(u%2)]=input;
        if constexpr(Packed)tile[1][u/2][route+16*(u%2)]=second;
        __syncthreads();
        // A compact scale word covers eight groups of 32 input features.
        unsigned code=scales[b/2*768+col];
        #pragma unroll
        for(int k=0;k<8;k++){
            NcB8 w;
            unsigned e=(code>>24)+((code>>(3*(b%2*4+k/2)))&7);
            float scale=__uint_as_float(max(0x00400000u,e<<23));
            for(int j=0;j<4;j++){
                unsigned pair=b*64+8*k+4*(lane/16)+j;
                auto v=fp4.decode(weights[pair*192+col/4]>>(8*(col%4)));
                w[2*j]=__bfloat16_as_short(__float2bfloat16(v.x*scale));
                w[2*j+1]=__bfloat16_as_short(__float2bfloat16(v.y*scale));
            }
            for(int z=0;z<Groups;z++)
                acc[z]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(tile[z][k][lane],w,acc[z]);
        }
    }
    for(int z=0;z<Groups;z++)for(unsigned k=0;k<8;k++){
        unsigned t=16*z+lane/16*8+k;
        if(t<len){
            unsigned slot=ids[t];
            rows[slot/10].parts[slot%10*768+col]=acc[z][k];
        }
    }
}

#else
// CUDA m16n8k16: A is up to two tiles of 16 routed activations.
// A warp reads one packed weight word for four interleaved B panels.
// Reuse each decoded panel across both halves of a paired expert group.
template<class Row>
__global__ void tensor_down(const unsigned char* bank,nc::Scratch* s,Row* rows,int count){
    auto table=s->idx_rank+count;
    unsigned g=blockIdx.y;
    if(g>=*table)return;
    unsigned len=paired_lengths(table,count)[g];
    if(!len)return;
    unsigned desc=table[g+1],lane=threadIdx.x%32;
    auto ids=s->idx_rank+(desc>>13);
    auto base=expert_matrix(bank,desc&511,CompactBytes);
    unsigned panel=blockIdx.x*4+threadIdx.x/32;
    auto weights=reinterpret_cast<const unsigned*>(base)+panel*8+lane/4;
    auto scales=reinterpret_cast<const uint4*>(base+Payload)+panel*8+lane/4;
    const unsigned* x[4];
    #pragma unroll
    for(unsigned z=0;z<4;z++){
        unsigned route=z*8+lane/4,id=ids[route<len?route:0];
        x[z]=reinterpret_cast<const unsigned*>(rows[id/10].hidden+(id%10)*4096)+lane%4;
    }
    float acc[2][4][4]={};
    Fp4Perm fp4;
    #pragma unroll 1
    for(int b=0;b<16;b++){
        uint4 q=scales[b*192];
        unsigned codes[]={q.x,q.y,q.z,q.w};
        #pragma unroll 1
        for(int u=0;u<8;u++){
            float scale[4];
            #pragma unroll
            for(int k=0;k<4;k++){
                unsigned e=(codes[k]>>24)+((codes[k]>>(3*u))&7);
                scale[k]=__uint_as_float(max(0x00400000u,e<<23));
            }
            #pragma unroll
            for(int j=0;j<2;j++){
                int offset=b*128+u*16+j*8;
                unsigned a[4][2],w[2];
                #pragma unroll
                for(int h=0;h<2;h++){
                    w[h]=weights[(offset+4*h+lane%4)*192];
                    #pragma unroll
                    for(int z=0;z<4;z++)a[z][h]=x[z][offset+4*h];
                }
                #pragma unroll
                for(int k=0;k<4;k++){
                    unsigned rhs[2];
                    #pragma unroll
                    for(int h=0;h<2;h++){
                        auto p=fp4.decode(w[h]>>(8*k));
                        rhs[h]=pair_bf(p.x*scale[k],p.y*scale[k]);
                    }
                    nc::mma_bf16(acc[0][k],a[0],a[1],rhs);
                    if(len>16)nc::mma_bf16(acc[1][k],a[2],a[3],rhs);
                }
            }
        }
    }
    #pragma unroll
    for(int z=0;z<4;z++){
        unsigned route=z*8+lane/4;
        if(route<len){
            unsigned id=ids[route];
            auto out=rows[id/10].parts+id%10*768+panel*32+(lane%4)*8;
            for(int k=0;k<4;k++)for(int h=0;h<2;h++)
                out[h*4+k]=acc[z/2][k][(z%2)*2+h];
        }
    }
}
#endif
bool tensor_down_enabled(int width){
    static const int mode=[]{
        const char* v=std::getenv("HAYASE_NC_W2_WMMA");
        return v ? int(std::strcmp(v,"1")==0) : -1;
    }();
    if(mode>=0)return mode==1;
#ifdef __HIP__
    return true;
#else
    // Keep sparse FP32 on short prompts. At 8K the average expert has
    // 160 routes, enough to amortize the paired BF16 panels.
    return width>=8192;
#endif
}
// Keep only the fields used by routed experts across tiles. The mixer
// and dense projections reuse a single 256-token window.
struct alignas(16) ExpertRow {
    float narrow[768], hidden[40960], parts[7680], weights[10];
    int ids[10];
};
// Reserve 256 full scratch pages for attention and the router. The next
// pages hold the route index and 32 groups of 16 inputs per page. Reuse
// them for the output projection after the expert kernels have finished.
constexpr int expert_offset(int width){
    return width>8192?640:512;
}
static_assert(256+1+(512+16384*10/16)/32<=expert_offset(16384));
static_assert(256+1+(512+8192*10/16)/32<=expert_offset(8192));
static_assert(16384*10+1+2*(512+16384*10/16)<=262144);
static_assert(expert_offset(8192)*sizeof(nc::Scratch)+8192*sizeof(ExpertRow)<=2048*sizeof(nc::Scratch));
static_assert(expert_offset(16384)*sizeof(nc::Scratch)+16384*sizeof(ExpertRow)<=3072*sizeof(nc::Scratch));
template<bool Save>
__global__ void move_routes(nc::Scratch* s,ExpertRow* rows){
    unsigned t=blockIdx.x;
    for(unsigned i=threadIdx.x;i<768;i+=blockDim.x){
        if constexpr(Save)rows[t].narrow[i]=s[t].narrow[i];
        else s[t].narrow[i]=rows[t].narrow[i];
    }
    if constexpr(Save)if(threadIdx.x<10){
        rows[t].ids[threadIdx.x]=s[t].ids[threadIdx.x];
        rows[t].weights[threadIdx.x]=s[t].weights[threadIdx.x];
    }
}
template<bool Split>
int wide_stage(const nc::Mixer* m,const nc::Feed* f,const nc::Edit* e,
               nc::Scratch* s,float* r,float* memory,unsigned pos,int width) {
    using namespace nc;
    constexpr int step=sizeof(Scratch)/4;
    constexpr int tile=256;
    // Only the last tile can be partial. Causal attention can overwrite
    // unused future KV rows, but GDP must stop at the logical prompt end.
    const int actual=width;
    width=(width+tile-1)/tile*tile;
    if(width<tile || width>(Split?16384:4096))return cudaErrorInvalidValue;
#ifdef NC_BLAS
    static_assert(expert_offset(8192)>=512);
    dense::Window projections(s,Split);
#endif
    auto rows=[&](){
        if constexpr(Split)return reinterpret_cast<ExpertRow*>(s+expert_offset(width));
        else return s;
    }();
    constexpr int stride=sizeof(*rows)/4;
    auto window=[&](int i){return Split?s:s+i;};
    auto table=Split?s+256:s;
    auto up=Split?s+256:s;
    if(f && f->router) {
        if constexpr(!Split)read_streams<<<width,256>>>(r,f->shortcut,f->scale,s->skip);
        constexpr int down=512/128, input=down+768/128;
#ifdef __HIP__
        if(f->router8)expand8<512,3072>(f->router,s,nc::tensor_prefill());
        else
#endif
        expand_projection<512><<<512,384>>>((const unsigned*)f->router,s,nullptr,nc::tensor_prefill());
#ifdef __HIP__
        if(f->projection8)expand8<768,3072>(f->down,s+down,nc::tensor_prefill());
        else
#endif
        expand_projection<768><<<768,384>>>((const unsigned*)f->down,s+down,nullptr,nc::tensor_prefill());
        for(int i=0;i<width;i+=tile) {
            if constexpr(Split)read_streams<<<tile,256>>>(r+i*9216,f->shortcut,f->scale,s->skip);
#ifdef __HIP__
            observe<3072>(window(i)->skip,f->gram_skip);
#endif
            stage_input<<<dim3(64,12),256>>>(window(i)->skip,s+input,nc::tensor_prefill());
            wide_projection<512,3072,true>(s,s+input,window(i)->scores);
            wide_projection<768>(s+down,s+input,window(i)->narrow);
            if constexpr(Split){
                select_routes<step><<<dim3(1,tile),32>>>(s->scores,f->bias,s->ids,s->weights);
                move_routes<true><<<tile,256>>>(s,rows+i);
            }
        }
        if constexpr(!Split)select_routes<step><<<dim3(1,width),32>>>(s->scores,f->bias,s->ids,s->weights);
#ifdef __HIP__
        group_routes<<<1,512>>>(table,rows,width*10,f->histogram);
#else
        group_routes<<<1,512>>>(table,rows,width*10);
#endif
        dim3 grid(256,512+10*width/16);
        const bool tensor_w2=f->compact_out && tensor_prefill() && tensor_down_enabled(width);
        if(tensor_prefill() && f->compact_in){
#ifdef __HIP__
            stage_expert<<<dim3(3,grid.y),512>>>
#else
            stage_expert<<<dim3(12,grid.y),512>>>
#endif
            (table,rows,width*10);
            // The tensor down projection already rounds each activation to BF16.
            // Store it once in K order for the six output panels to reuse.
            if(tensor_w2)
                expert_tc<2,true><<<dim3(32,grid.y),128>>>(f->first,table,rows,width*10);
            else
                expert_tc<2><<<dim3(32,grid.y),128>>>(f->first,table,rows,width*10);
        }else if(f->compact_in) grouped_input<true><<<grid,128>>>(f->first,table,rows,width*10);
        else grouped_input<false><<<grid,128>>>(f->first,table,rows,width*10);
#ifdef __HIP__
        if(tensor_w2){
            if(f->compact_in)
                tensor_down<true><<<dim3(6,grid.y),256>>>(f->second,table,rows,width*10);
            else
                tensor_down<<<dim3(6,grid.y),256>>>(f->second,table,rows,width*10);
        }else
#else
        if(f->compact_in && tensor_w2){
            tensor_down<<<dim3(6,grid.y),128>>>(f->second,table,rows,width*10);
        }else
#endif
        {
            grid=dim3(6,2*grid.y);
            if(f->compact_out) grouped_down<true><<<grid,1024>>>(f->second,table,rows,width*10);
            else grouped_down<false><<<grid,1024>>>(f->second,table,rows,width*10);
        }
        reduce<stride><<<dim3(3,width),256>>>(rows->parts,rows->weights,rows->narrow);
        norm<stride><<<dim3(1,width),256>>>(rows->narrow,f->norm);
    }
    if(m && m->cq){
#ifdef __HIP__
        if(!m->q){
            expand_projection<9216,3072,false,false,true><<<9216,384>>>(m->low[1],s+recurrent_pages::key,nullptr,nc::tensor_prefill());
            expand_projection<4608,3072,false,false,true><<<4608,384>>>(m->low[2],s+recurrent_pages::value,nullptr,nc::tensor_prefill());
            expand_projection<3072,3072,false,false,true><<<3072,384>>>(m->low[0],s+recurrent_pages::query,nullptr,nc::tensor_prefill());
            expand_projection<1536,3072,false,false,true><<<1536,384>>>(m->low[3],s+recurrent_pages::gate,nullptr,nc::tensor_prefill());
        }else
#endif
        {
            expand_projection<9216,3072,false,true><<<9216,384>>>((const unsigned*)m->k,s+recurrent_pages::key,nullptr,nc::tensor_prefill());
            expand_projection<4608,3072,false,true><<<4608,384>>>((const unsigned*)m->v,s+recurrent_pages::value,nullptr,nc::tensor_prefill());
            expand_projection<3072,3072,false,true><<<3072,384>>>((const unsigned*)m->q,s+recurrent_pages::query,nullptr,nc::tensor_prefill());
            expand_projection<1536,3072,false,true><<<1536,384>>>((const unsigned*)m->gate,s+recurrent_pages::gate,nullptr,nc::tensor_prefill());
        }
#ifdef __HIP__
        if(m->q8)expand8<3072,1536>(m->o,s+recurrent_pages::output,nc::tensor_prefill());
        else
#endif
        expand_projection<3072,1536><<<3072,192>>>((const unsigned*)m->o,s+recurrent_pages::output,nullptr,nc::tensor_prefill());
    }
    // Finish the mixer before its scratch pages become feed weights.
    if(m)for(int i=0;i<width;i+=tile)
        if(int err=mixer<tile>(m,e,window(i),r+i*9216,memory,pos+i,s,min(tile,actual-i)))return err;
    auto project_up=[&](Scratch* w){
#ifdef __HIP__
        observe<768>(w->narrow,f->gram_up);
#endif
        auto input=up+3072/128;
        stage_input<<<dim3(64,3),256>>>(w->narrow,input,tensor_prefill());
        wide_projection<3072,768>(up,input,w->extra);
    };
    if(f && f->router){
#ifdef __HIP__
        if(f->projection8)expand8<3072,768>(f->up,up,nc::tensor_prefill());
        else
#endif
        expand_projection<3072,768><<<3072,96>>>((const unsigned*)f->up,up,nullptr,nc::tensor_prefill());
        if constexpr(!Split)for(int i=0;i<width;i+=tile)project_up(window(i));
    }
    if(f){
        if(f->router)prepare_feed<4096>(f,s);
        else prepare_feed<12288>(f,s);
        for(int i=0;i<width;i+=tile){
            if constexpr(Split)if(f->router){
                move_routes<false><<<tile,256>>>(s,rows+i);
                project_up(s);
            }
            if(int err=feed<tile>(f,e,window(i),r+i*9216,s))return err;
        }
    }
#ifdef NC_BLAS
    if(projections.failed)return cudaErrorUnknown;
#endif
    return cudaGetLastError();
}
extern "C" int nc_prompt_stage(const nc::Mixer* m,const nc::Feed* f,const nc::Edit* e,
                                nc::Scratch* s,float* r,float* memory,unsigned pos,unsigned width) {
    if(width>2048 && width<=16384)return wide_stage<true>(m,f,e,s,r,memory,pos,width);
    if(width>=96 && width<=2048)return wide_stage<false>(m,f,e,s,r,memory,pos,width);
    switch(width) {
    case 2: return prompt_stage<2>(m,f,e,s,r,memory,pos);
    case 5: return prompt_stage<5>(m,f,e,s,r,memory,pos);
    case 9: return prompt_stage<9>(m,f,e,s,r,memory,pos);
    case 13: return prompt_stage<13>(m,f,e,s,r,memory,pos);
    case 3: return prompt_stage<3>(m,f,e,s,r,memory,pos);
    case 32: return prompt_stage<32>(m,f,e,s,r,memory,pos);
    case 16: return prompt_stage<16>(m,f,e,s,r,memory,pos);
    case 4: return prompt_stage<4>(m,f,e,s,r,memory,pos);
    default: return cudaErrorInvalidValue;
    }
}
// Q2 screens all tokens. Rescore one winner per ID modulo 4096 with
// original weights, reusing dead attention and FFN scratch after the layer.
namespace nc {
template<int Rows> __global__ void shortlist_head(Scratch* s){
    s+=blockIdx.y;
    unsigned i=blockIdx.x*256+threadIdx.x;
    float best=s->logits[i];
    unsigned id=i;
    #pragma unroll 4
    for(int j=i+Rows;j<262144;j+=Rows){
        float value=s->logits[j];
        if(value>best){best=value;id=j;}
    }
    reinterpret_cast<unsigned*>(s->k)[i]=id;
}
__global__ void patch_head(Scratch* s){
    s+=blockIdx.y;
    unsigned i=blockIdx.x*256+threadIdx.x;
    s->logits[reinterpret_cast<unsigned*>(s->k)[i]]=s->ffn[i];
}
template<int N,int Rows> void rerank_head(const B* head,Scratch* s){
    dim3 grid(Rows/256,N);
    shortlist_head<Rows><<<grid,256>>>(s);
    for(int t=0;t<N;t++)
        packed_dense<1,262144,3072,false,true,false,ProjectionGroup::Single,true><<<Rows/4,128>>>((const unsigned*)head,s[t].x,s[t].ffn,reinterpret_cast<unsigned*>(s[t].k));
    patch_head<<<grid,256>>>(s);
}
__global__ void make_two(const B* raw,unsigned* dst){
    int row=blockIdx.x,l=threadIdx.x%32,b=threadIdx.x/32;
    unsigned u=0;
    for(int k=0;k<8;k++){
        auto p=raw+row*3072+b*512+k*64+l;
        float x=__bfloat162float(p[0]),y=__bfloat162float(p[32]);
        float scale=__shfl_sync(NC_MASK,warp_sum(fabsf(x)+fabsf(y)),0)*(.62f/64.f);
        float best=0;
        int a=0,c=0;
        for(int r=0;r<3;r++){
            int i=(x>0?1:-1)*(fabsf(x)>2*scale?3:1);
            int j=(y>0?1:-1)*(fabsf(y)>2*scale?3:1);
            float xy=__shfl_sync(NC_MASK,warp_sum(x*i+y*j),0),xx=__shfl_sync(NC_MASK,warp_sum(float(i*i+j*j)),0);
            scale=xy/xx;
            if(xy*scale>=best){best=xy*scale;a=i;c=j;if(!l)dst[262144*192+row*48+b*8+k]=__float_as_uint(scale);}
        }
        u|=unsigned(((a+3)/2)|((c+3)*2))<<(4*k);
    }
    dst[row*192+b*32+l]=u;
}
extern "C" int nc_two(const B* raw,unsigned* dst){
    make_two<<<262144,192>>>(raw,dst);
    return cudaGetLastError();
}
template<int Batch> __global__ void head_screen(const unsigned* w,const float* x,float* y){
    constexpr int stride=sizeof(Scratch)/4;
    int row=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    float sum[Batch]={};
    #pragma unroll 2
    for(int t=0;t<6;t++){
        unsigned word=w[row*192+t*32+l];
        auto sc=reinterpret_cast<const float*>(w+262144*192+row*48+t*8);
        #pragma unroll
        for(int k=0;k<8;k++){
            float a=float(int((word>>(4*k))&3)*2-3),v=float(int((word>>(4*k+2))&3)*2-3);
            #pragma unroll
            for(int j=0;j<Batch;j++){
                auto vec=x+j*stride+t*512+k*64+l;
                sum[j]=fmaf(fmaf(vec[32],v,vec[0]*a),sc[k],sum[j]);
            }
        }
    }
    for(int i=0;i<Batch;i++){
        float v=warp_sum(sum[i]); if(!l)y[i*stride+row]=v;
    }
}
template<int N> void approx_head(const B* head,const unsigned* head2,Scratch* s){
    head_screen<N><<<65536,128>>>(head2,s->x,s->logits);
    rerank_head<N,4096>(head,s);
}
}
extern "C" int nc_finish(const nc::B* read,const nc::B* scale,const nc::B* head,unsigned head8,const unsigned* screen,
                          nc::Scratch* s,float* streams,unsigned* token) {
    nc::read_streams<<<1,256>>>(streams,read,scale,s->x);
    if(head8)nc::eight<1,262144,3072><<<65536,128>>>((const unsigned*)head,s->x,s->logits);
    else if(screen)nc::approx_head<1>(head,screen,s);
    else nc::batch_mv<1,262144,3072,true>(head,s->x,s->logits);
    nc::argmax<false><<<256,256>>>(s->logits,s->partial,nullptr);
    nc::argmax<true><<<1,256>>>(s->logits,token,s->partial);
    return cudaGetLastError();
}
extern "C" int nc_copy_logits(const nc::Scratch* s, float* host) {
    return cudaMemcpy(host, s->logits, sizeof(s->logits), cudaMemcpyDeviceToHost);
}

// Captures use the per-thread stream. Keep the position in device storage so
// the same graph may execute at any point within the bounded KV allocation.
namespace nc {
__global__ void set_position(Scratch* s,unsigned pos) { s[threadIdx.x].position=pos+threadIdx.x; }
}
extern "C" int nc_begin_graph() {
    auto err=nc::branch.init();
    if(!err) err=cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal);
    if(err) nc::branch.clear();
    return err;
}
extern "C" int nc_end_graph(cudaGraphExec_t* result) {
    cudaGraph_t graph=nullptr;
    auto err=cudaStreamEndCapture(cudaStreamPerThread,&graph);
    nc::branch.clear();
    if(err!=cudaSuccess) return err;
    if(result) err=cudaGraphInstantiate(result,graph,0);
    cudaGraphDestroy(graph);
    return err;
}
extern "C" int nc_replay(cudaGraphExec_t graph,nc::Scratch* work,unsigned pos,unsigned width) {
    if(pos>=262144 || !width || !nc_verification(width) || pos+width>262144) return cudaErrorInvalidValue;
    nc::set_position<<<1,width>>>(work,pos);
    return cudaGraphLaunch(graph,cudaStreamPerThread);
}
extern "C" void nc_destroy_graph(cudaGraphExec_t graph) {
    cudaGraphExecDestroy(graph);
}

namespace nc {
struct Mtp {
    const B *linear,*norm_e,*norm_h,*norm;
    Mixer mixer;
    Feed feed;
    float *cache,*last,*draft;
    unsigned *list;
};
// Drafts only. Combine recent context, one local winner per vocabulary
// group from the prior target pass, and a prefix of the tokenizer vocabulary.
// The target always checks every vocabulary row and resolves ties normally.
constexpr unsigned Context=2048, Groups=4096, Prefix=8192;
constexpr unsigned DraftRows=Context+Groups+Prefix;
static_assert(DraftRows%1024==0 && DraftRows<=262144);
extern "C" unsigned nc_draft_rows() { return DraftRows; }
__global__ void recent(unsigned* list,unsigned pos,const unsigned* id) {
    unsigned token=id[threadIdx.x];
    list[(pos+threadIdx.x)%Context]=token>=262144?10:token;
}
__global__ void shortlist(unsigned* list,const float* logits,unsigned pos) {
    unsigned t=blockIdx.x*256+threadIdx.x;
    if(t<Context) list[Context+t]=(t<=pos && t>0)?list[t]:0;
    if(t<Prefix) list[2*Context+Groups+t]=t;
    if(t<Groups) {
        // Prefix rows are already guaranteed a slot.
        unsigned best=t+Prefix;
        float score=logits[best];
        for(unsigned i=Prefix/Groups+1;i<262144/Groups;i++) {
            unsigned j=t+i*Groups;
            if(logits[j]>score) {best=j;score=logits[j];}
        }
        list[2*Context+t]=best;
    }
}
// The MTP ring contains committed positions 1..end, modulo Context.
// Match at least four tokens and keep two known successors. Prefer the
// longest match, then the most recent. Never inspect a previous prompt.
__global__ void lookup_suffix(const unsigned* ring,unsigned end,unsigned* ids,Scratch* s,unsigned cap) {
    __shared__ unsigned rank;
    unsigned t=threadIdx.x;
    if(!t)rank=0;
    __syncthreads();
    unsigned first=end>=Context?end+1-Context:1;
    unsigned best=0;
    for(unsigned j=first+3+t;j+2<=end;j+=256) {
        unsigned n=0;
        while(n<32 && j>=first+n && ring[(j-n)%Context]==ring[(end-n)%Context])++n;
        if(n>=4)best=max(best,n*Context+j-first);
    }
    if(best)atomicMax(&rank,best);
    __syncthreads();
    if(!t) {
        ids[13]=0;
        if(rank) {
            unsigned j=first+rank%Context;
            // Keep short suffixes on the pair path even after full acceptance.
            unsigned available=rank/Context>=12 ? min(cap,end-j) : 2;
            unsigned depth=available>=12 ? 12 : available>=8 ? 8 : available>=4 ? 4 : 2;
            // Slot 13 returns the draft depth. Preserve proposals beyond
            // the predictions overwritten by nc_verify_head.
            unsigned start=depth==2?4:14;
            for(unsigned i=0;i<depth;i++)
                ids[i+1]=ids[start+i]=ring[(j+1+i)%Context];
            if(depth==2)ids[7]=0;
            s[2].sibling=0;
            ids[13]=depth;
        }
    }
}
// The shortlist can contain the same token more than once. Compare distinct
// predictions and spend the second slot on a sibling for close decisions.
__global__ void fork_candidate(const unsigned* list,const float* logits,unsigned* ids,
                               Scratch* s,unsigned pos,float gap) {
    __shared__ float score[256];
    __shared__ unsigned tok[256];
    int t=threadIdx.x;
    unsigned winner=list[ids[1]];
    float best=-CUDART_INF_F;
    unsigned alt=~0u;
    for(unsigned j=t;j<DraftRows;j+=256) {
        if(list[j]!=winner && logits[j]>best) {
            best=logits[j];
            alt=list[j];
        }
    }
    score[t]=best;
    tok[t]=alt;
    for(int d=128;d;d>>=1) {
        __syncthreads();
        if(t<d && score[t+d]>score[t]) {
            score[t]=score[t+d];
            tok[t]=tok[t+d];
        }
    }
    __syncthreads();
    bool pair=logits[ids[1]]-score[0]<gap && tok[0]!=~0u;
    if(!t) {
        ids[7]=s[2].sibling=pair;
        if(pair)ids[2]=ids[5]=tok[0];
    }
    // Dense attention has no index pass. Skip the first candidate's KV.
    unsigned count=pos+3;
    if(pair && count<=2048)
        for(unsigned j=t;j<count;j+=256)s[2].selected[j]=j+(j+1==count);
}
extern "C" int nc_clear_branch(Scratch* s) {
    return cudaMemsetAsync(&s[2].sibling,0,sizeof(unsigned));
}
extern "C" int nc_keep_second(float* kv,float* keys,unsigned dest){
    if(auto e=cudaMemcpyAsync(kv+dest*512,kv+(dest+1)*512,512*4,cudaMemcpyDeviceToDevice))return e;
    if(keys){nc::keep_key<<<1,128>>>(reinterpret_cast<nc::IndexPage*>(keys),dest);return cudaGetLastError();}
    return cudaSuccess;
}
__global__ void map_token(unsigned* ids,unsigned i,const unsigned* list) {
    // Preserve the proposal when verification overwrites ids[0..depth].
    ids[i]=ids[3+i]=list[ids[i]];
}
void mtp_input(const Mtp* m,const B* embed,const unsigned* id,const float* h,Scratch* s,const float* images=nullptr) {
    // On the second draft h aliases x, the normalized output of the first.
    // Consume it before the embedding overwrites x.
    plain_norm<<<1,256>>>(h,m->norm_h,s->ffn+3072);
    nc::embed<1><<<12,32>>>(embed,id,s->x
#ifdef __HIP__
        ,m->mixer.embed8
#else
        ,0
#endif
        ,images);
    plain_norm<<<1,256>>>(s->x,m->norm_e,s->ffn);
    mv<3072,6144>(m->linear,s->ffn,m->draft);
}
template<int N> void verify_logits(const B* head,const unsigned* screen,Scratch* s) {
    if(screen)return approx_head<N>(head,screen,s);
    batch_mv<N,262144,3072,true>(head,s->x,s->logits);
}
}
// Prompt states are already known. Pair each embedding with the preceding
// target state and read the MTP projection weights once per prompt tile.
extern "C" int nc_mtp_prompt32(const nc::Mtp* m,const nc::B* embed,const unsigned* ids,
                               nc::Scratch* s,unsigned pos,const nc::B* read,
                               const nc::B* norm,const float* streams,const float* images) {
    using namespace nc;
    if(!pos || pos>262144-32) return cudaErrorInvalidValue;
    read_streams<<<32,256>>>(streams,read,norm,s->skip);
    recent<<<1,32>>>(m->list,pos,ids);
    nc::embed<1><<<dim3(12,32),32>>>(embed,ids,s->x
#ifdef __HIP__
        ,m->mixer.embed8
#else
        ,0
#endif
        ,images);
    plain_norm<<<32,256>>>(s->x,m->norm_e,s->ffn);
    plain_norm<<<32,256>>>(s->skip,m->norm_h,s->ffn+3072,m->last);
    batch_mv<32,3072,6144>(m->linear,s->ffn,s->update);
    plain_norm<<<32,256>>>(s->update,m->mixer.residual.scale,s->x);
    batch_mv<32,256,3072>(m->mixer.k,s->x,s->k);
    batch_mv<32,256,3072>(m->mixer.v,s->x,s->v);
    if(m->mixer.keys) index_keys<32>(&m->mixer,s,pos-1);
    save_batch<<<32,256>>>(m->cache,s,pos-1);
    read_streams<<<1,256>>>(streams+31*9216,read,norm,m->last);
    return cudaGetLastError();
}
extern "C" int nc_mtp_prime(const nc::Mtp* m,const nc::B* embed,const unsigned* id,
                             nc::Scratch* s,unsigned pos,const float* images=nullptr) {
    using namespace nc;
    if(pos>=262144-1) return cudaErrorInvalidValue;
    recent<<<1,1>>>(m->list,pos+1,id);
    mtp_input(m,embed,id,m->last,s,images);
    plain_norm<<<1,256>>>(m->draft,m->mixer.residual.scale,s->x);
    mv<256,3072>(m->mixer.k,s->x,s->k);
    mv<256,3072>(m->mixer.v,s->x,s->v);
    if(m->mixer.keys) index_keys<1>(&m->mixer,s,pos);
    save_kv<<<1,256>>>(m->cache,s->k,s->v,pos,nullptr);
    return cudaGetLastError();
}
extern "C" int nc_mtp_remember(const nc::Mtp* m,const nc::B* read,const nc::B* norm,const float* streams) {
    nc::read_streams<<<1,256>>>(streams,read,norm,m->last);
    return cudaGetLastError();
}
extern "C" int nc_mtp_draft(const nc::Mtp* m,const nc::B* embed,const nc::B* head,unsigned head8,
                            unsigned* ids,nc::Scratch* s,unsigned pos,unsigned depth,float gap,unsigned cap,unsigned* used) {
    using namespace nc;
    constexpr unsigned rows=DraftRows;
    if(depth<1 || depth>2 || pos>=262144-depth) return cudaErrorInvalidValue;
    Edit no_edit{};
    recent<<<1,1>>>(m->list,pos+1,ids);
    *used=0;
    if(cap>=2 && depth==2 && pos>=5) {
        lookup_suffix<<<1,256>>>(m->list,pos+1,ids,s,cap);
        if(auto e=cudaMemcpy(used,ids+13,4,cudaMemcpyDeviceToHost))return e;
        if(*used)return nc_mtp_prime(m,embed,ids,s,pos);
    }
    shortlist<<<Prefix/256,256>>>(m->list,s->logits,pos+1);
    for(unsigned i=0;i<depth;i++) {
        mtp_input(m,embed,ids+i,i?s->x:m->last,s);
        plain_norm<<<1,256>>>(m->draft,m->feed.scale,s->skip);
        if(int err=mixer<1>(&m->mixer,&no_edit,s,m->draft,m->cache,pos+i)) return err;
        if(int err=feed<1>(&m->feed,&no_edit,s,m->draft)) return err;
        plain_norm<<<1,256>>>(m->draft,m->norm,s->x);
        if(head8)eight<1,262144,3072,true><<<rows/4,128>>>((const unsigned*)head,s->x,s->logits,m->list+Context);
        else packed_dense<1,262144,3072,false,true,false,ProjectionGroup::Single,true><<<rows/4,128>>>((const unsigned*)head,s->x,s->logits,m->list+Context);
        if(auto err=cudaMemsetAsync(s->partial+rows/1024,0,4*(256-rows/1024))) return err;
        nc::argmax<false><<<rows/1024,256>>>(s->logits,s->partial,nullptr);
        nc::argmax<true><<<1,256>>>(s->logits,ids+i+1,s->partial);
        if(depth==2 && !i)fork_candidate<<<1,256>>>(m->list+Context,s->logits,ids,s,pos,gap);
        map_token<<<1,1>>>(ids,i+1,m->list+Context);
        if(depth==2 && !i){
            unsigned pair;
            if(auto e=cudaMemcpy(&pair,ids+7,4,cudaMemcpyDeviceToHost))return e;
            if(pair)break;
        }
    }
    return cudaGetLastError();
}
extern "C" int nc_verify_head(const nc::B* read,const nc::B* norm,const nc::B* head,unsigned head8,const unsigned* screen,
                              nc::Scratch* s,float* streams,unsigned* ids,unsigned width) {
    if(width<2 || !nc_verification(width)) return cudaErrorInvalidValue;
    nc::read_streams<<<width,256>>>(streams,read,norm,s->x);
    if(head8){
        if(width==2) nc::eight<2,262144,3072><<<65536,128>>>((const unsigned*)head,s->x,s->logits);
        else if(width==5) nc::eight<5,262144,3072><<<65536,128>>>((const unsigned*)head,s->x,s->logits);
        else if(width==9) nc::eight<9,262144,3072><<<65536,128>>>((const unsigned*)head,s->x,s->logits);
        else if(width==13) nc::eight<13,262144,3072><<<65536,128>>>((const unsigned*)head,s->x,s->logits);
        else nc::eight<3,262144,3072><<<65536,128>>>((const unsigned*)head,s->x,s->logits);
    }else if(width==2) nc::verify_logits<2>(head,screen,s);
    else if(width==5) nc::verify_logits<5>(head,screen,s);
    else if(width==9) nc::verify_logits<9>(head,screen,s);
    else if(width==13) nc::verify_logits<13>(head,screen,s);
    else nc::verify_logits<3>(head,screen,s);
#ifdef __HIP__
    // A verification window shares two launches across all candidate rows.
    nc::argmax<false,true><<<dim3(256,width),256>>>(s->logits,s->partial,nullptr);
    nc::argmax<true,true><<<dim3(1,width),256>>>(s->logits,ids,s->partial);
#else
    for(unsigned i=0;i<width;i++){
        nc::argmax<false><<<256,256>>>(s[i].logits,s[i].partial,nullptr);
        nc::argmax<true><<<1,256>>>(s[i].logits,ids+i,s[i].partial);
    }
#endif
    return cudaGetLastError();
}
extern "C" int nc_restore_gdp(nc::History* h,unsigned accepted) {
    if(accepted>11) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(h,h+accepted+1,sizeof(*h),cudaMemcpyDeviceToDevice);
}
