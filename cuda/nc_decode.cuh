// Single sequence. Up to 2048 keys the sparse indexer selects the entire prefix.
namespace nc {
using B = __nv_bfloat16;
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

__global__ void embed(const B* table, const unsigned* token, float* streams) {
    unsigned i = blockIdx.x*256+threadIdx.x;
    float v = __bfloat162float(table[size_t(*token)*3072+i]);
    for (int j=0; j<3; ++j) streams[j*3072+i]=v;
}

__global__ void read_streams(const float* s, const B* logits, const B* weight, float* x) {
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
    float v=u[i]+(extra ? extra[i] : 0.f);
    for(int j=0;j<3;++j){
        float keep=1.f-.1f*sigmoid(-__bfloat162float(retention[j]));
        s[j*3072+i]=keep*s[j*3072+i]+2.f*sigmoid(write[j])*v;
    }
}

// Causal depthwise convolution, with the newest activation at tap 3.
__global__ void conv(float* x,const B* w,float* history) {
    int i=blockIdx.x*256+threadIdx.x;
    float* h=history+3*i;
    float v=x[i]*__bfloat162float(w[4*i+3]);
    for(int j=0;j<3;++j) v+=h[j]*__bfloat162float(w[4*i+j]);
    h[0]=h[1];h[1]=h[2];h[2]=x[i];
    x[i]=v*sigmoid(v);
}

__device__ float warp_all(float v) { return __shfl_sync(0xffffffff,warp_sum(v),0); }
// One warp per value channel. Apply decay once and three successive delta
// updates, then query the resulting 128-dimensional state.
__global__ void delta(float* state,const float* q,const float* k,const float* v,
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
        state[lane+32*i]=s[i];
    }
    float result=warp_all(dot)*rsqrtf(128.f*(warp_all(ss)+1e-6f));
    if(!lane) y[channel]=result*gate[channel]*sigmoid(gate[channel]);
}
__global__ void group_norm(float* y,const B* w){
    int i=blockIdx.x*64+threadIdx.x;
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
__global__ void attend(const float* cache,const float* q,float* y,unsigned count,const unsigned* current) {
    if(current) count=*current+1;
    __shared__ float scores[2048];
    __shared__ float partial[8];
    unsigned i=threadIdx.x, head=blockIdx.x;
    float maxval=-CUDART_INF_F;
    for(unsigned j=i/32;j<count;j+=8){
        float dot=0;
        for(int d=i%32;d<256;d+=32) dot+=q[head*256+d]*cache[j*512+d];
        float s=warp_all(dot)/16.f;
        if(i%32==0) scores[j]=s;
        maxval=fmaxf(s,maxval);
    }
    if(i%32==0) partial[i/32]=maxval;
    __syncthreads();
    for(int d=0;d<8;++d) maxval=fmaxf(maxval,partial[d]);
    float sum=0;
    for(unsigned j=i;j<count;j+=256) {
        float p=expf(scores[j]-maxval);
        scores[j]=p;sum+=p;
    }
    float denom=block_sum(sum);
    float out=0;
    #pragma unroll 8
    for(unsigned j=0;j<count;++j) out+=scores[j]*cache[j*512+256+i];
    y[head*256+i]=out/denom;
}

template<bool Final>
__global__ void argmax(const float* logits,unsigned* token,const unsigned* partial) {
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
__global__ void plain_norm(const float* x,const B* scale,float* y) {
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
};
struct Feed {
    Connection residual;
    const B *in,*out;
    const B *shortcut,*scale,*router;
    const float* bias;
    const B *down,*norm,*up;
    const unsigned char *first,*second;
};
struct alignas(128) Scratch {
    float x[3072], skip[3072], update[3072], extra[3072];
    float q[4096], k[9216], v[4608], gate[1536], beta[72], decay[24], attention[4096];
    float ffn[12288], narrow[768], scores[512], weights[10], hidden[40960], parts[7680];
    int ids[10];
    float logits[262144];
    unsigned partial[256];
    unsigned position;
};
struct History {
    float q[3072*3], k[9216*3], v[4608*3], state[24*64*128];
};
// A warp rewrites one 256-element tile in place. Use three 128-byte
// transactions for the common exponent range. A flag keeps exceptional tiles
// verbatim in four transactions. The unused fourth sector remains allocated.
__global__ void pack(const unsigned short* w,unsigned* dst,unsigned* flags,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count/8) return;
    int lane=i%32,b=i/32;
    unsigned v[8],original[8];
    bool bad=false;
    for(int j=0;j<8;j++) {
        unsigned a=original[j]=w[b*256+j*32+lane];
        v[j]=(a&32767)-(108<<7);
        bad|=v[j]>=2048;
        v[j]|=(a>>15)<<11;
    }
    bool raw=__any_sync(0xffffffff,bad);
    __syncwarp();
    if(!lane && raw) atomicOr(flags+b/32,1u<<(b%32));
    if(raw) {
        for(int k=0;k<4;k++) dst[b*128+lane+k*32]=original[k*2]|original[k*2+1]<<16;
    } else {
        dst[b*128+lane]=v[0]|v[1]<<12|v[2]<<24;
        dst[b*128+lane+32]=v[3]|v[4]<<12|(v[2]>>8)<<24|v[5]<<28;
        dst[b*128+lane+64]=v[6]|v[7]<<12|(v[5]>>4)<<24;
    }
}
__device__ float unpack(unsigned a) {
    return __uint_as_float((((a&2047)+(108<<7))<<16)|((a&2048)<<20));
}

extern "C" int nc_pack_bf16(unsigned* data,int count) {
    if(count<=0 || count%256) return cudaErrorInvalidValue;
    unsigned* flags=data+count/2;
    auto err=cudaMemsetAsync(flags,0,((count/256+31)/32)*sizeof(unsigned));
    if(err!=cudaSuccess) return err;
    pack<<<(count+2047)/2048,256>>>(reinterpret_cast<unsigned short*>(data),data,flags,count);
    return cudaGetLastError();
}
__device__ __forceinline__ void unpack_tile(const unsigned* w,const unsigned* flags,
                                             int b,int l,float (&v)[8]) {
    const unsigned* p=w+b*128+l;
    unsigned a=p[0],c=p[32],d=p[64];

    if((flags[b/32]>>(b%32))&1) {
        unsigned r[]={a,c,d,p[96]};
        for(int k=0;k<4;k++) {
            v[k*2]=__uint_as_float(r[k]<<16);
            v[k*2+1]=__uint_as_float(r[k]&0xffff0000);
        }
    } else {
        v[0]=unpack(a);v[1]=unpack(a>>12);v[2]=unpack((a>>24)|(c>>16&3840));
        v[3]=unpack(c);v[4]=unpack(c>>12);v[5]=unpack(c>>28|(d>>20&4080));
        v[6]=unpack(d);v[7]=unpack(d>>12);
    }
}

// Exercise the same warp layout as packed_dense without rounding through a dot product.
__global__ void unpack_test(const unsigned* data,unsigned* out,int count) {
    int tile=blockIdx.x,lane=threadIdx.x;
    float v[8];
    unpack_tile(data,data+count/2,tile,lane,v);
    for(int j=0;j<8;j++) out[tile*256+j*32+lane]=__float_as_uint(v[j]);
}
extern "C" int nc_unpack_test(const unsigned* data,unsigned* out,int count) {
    unpack_test<<<count/256,32>>>(data,out,count);
    return cudaGetLastError();
}
template<int Batch,int N,int K,bool Sigmoid=false>
__global__ void packed_dense(const unsigned* w,const float* x,float* y) {
    static_assert(K%256==0 && N%4==0);
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    const unsigned* flags=w+N*K/2;
    int row=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    float sums[Batch]={};
    #pragma unroll 4
    for(int j=0;j<K/256;j++) {
        int b=row*(K/256)+j;
        float v[8];
        unpack_tile(w,flags,b,l,v);
        #pragma unroll
        for(int k=0;k<8;k++) {
            #pragma unroll
            for(int t=0;t<Batch;t++) sums[t]=fmaf(v[k],x[t*stride+j*256+k*32+l],sums[t]);
        }
    }
    for(int t=0;t<Batch;t++) {
        float result=warp_sum(sums[t]);
        if(!l)y[t*stride+row]=Sigmoid ? sigmoid(result) : result;
    }
}
template<int N,int K> void mv(const B* w,const float* x,float* y) {
    packed_dense<1,N,K><<<N/4,128>>>(reinterpret_cast<const unsigned*>(w),x,y);
}
}
extern "C" size_t nc_temp_bytes() { return sizeof(nc::Scratch); }
extern "C" size_t nc_history_bytes() { return sizeof(nc::History); }
extern "C" int nc_start(const nc::B* table, const unsigned* token,float* streams) {
    nc::embed<<<12,256>>>(table,token,streams);
    return cudaGetLastError();
}
namespace nc {
// Share each BF16 weight across consecutive prompt tokens. Each lane accumulates
// the identical FP32 FMA chain and warp reduction as the single-token kernel.
template<int Batch,int N,int K> void batch_mv(const B* w,const float* x,float* y) {
    packed_dense<Batch,N,K><<<N/4,128>>>(reinterpret_cast<const unsigned*>(w),x,y);
}
}
template<int Batch> int mixer(const nc::Mixer* m, const nc::Edit* edit, nc::Scratch* s,
                         float* streams,float* memory,unsigned pos) {
    using namespace nc;
    for(int j=0;j<Batch;j++) m->residual.input(streams+j*9216,s[j].x);
    if (m->cq) {
        auto* h=reinterpret_cast<History*>(memory);
        batch_mv<Batch,3072,3072>(m->q,s->x,s->q);
        batch_mv<Batch,9216,3072>(m->k,s->x,s->k);
        batch_mv<Batch,4608,3072>(m->v,s->x,s->v);
        batch_mv<Batch,1536,3072>(m->gate,s->x,s->gate);
        batch_mv<Batch,72,3072>(m->beta,s->x,s->beta);
        batch_mv<Batch,24,3072>(m->decay,s->x,s->decay);
        for(int j=0;j<Batch;j++) {
            conv<<<12,256>>>(s[j].q,m->cq,h->q);
            conv<<<36,256>>>(s[j].k,m->ck,h->k);
            conv<<<18,256>>>(s[j].v,m->cv,h->v);
            delta<<<384,128>>>(h->state,s[j].q,s[j].k,s[j].v,s[j].beta,s[j].decay,m->a,m->bias,s[j].gate,s[j].attention);
            group_norm<<<24,32>>>(s[j].attention,m->norm);
            // Widths 2 and 3 are exclusive to speculative verification.
            // Save the post-token state including convolution history at each possible rejection.
            if constexpr(Batch==2 || Batch==3) {
                if(j+1<Batch) {
                    auto err=cudaMemcpyAsync(h+j+1,h,sizeof(History),cudaMemcpyDeviceToDevice);
                    if(err!=cudaSuccess) return err;
                }
            }
        }
        batch_mv<Batch,3072,1536>(m->o,s->attention,s->update);
    } else {
        const unsigned* current = pos==~0u ? &s->position : nullptr;
        if(!current && pos>=2048) return cudaErrorInvalidValue;
        batch_mv<Batch,4096,3072>(m->q,s->x,s->q);
        batch_mv<Batch,256,3072>(m->k,s->x,s->k);
        batch_mv<Batch,256,3072>(m->v,s->x,s->v);
        for(int j=0;j<Batch;j++) {
            save_kv<<<1,256>>>(memory,s[j].k,s[j].v,pos+j,current);
            attend<<<16,256>>>(memory,s[j].q,s[j].attention,pos+j+1,current);
        }
        batch_mv<Batch,3072,4096>(m->o,s->attention,s->update);
    }
    for(int j=0;j<Batch;j++) {
        edit->apply(s[j].update);
        m->residual.output(streams+j*9216,s[j].update);
    }
    return cudaGetLastError();
}
extern "C" int nc_shortcut(const nc::Feed* f,nc::Scratch* s,float* streams) {
    nc::read_streams<<<1,256>>>(streams,f->shortcut,f->scale,s->skip);
    return cudaGetLastError();
}
template<int Batch> int feed(const nc::Feed* f,const nc::Edit* edit,nc::Scratch* s,float* streams) {
    using namespace nc;
    for(int j=0;j<Batch;j++) f->residual.input(streams+j*9216,s[j].x);
    if (f->router) {
        batch_mv<Batch,4096,3072>(f->in,s->x,s->ffn);
        for(int j=0;j<Batch;j++) activate<<<16,256>>>(s[j].ffn);
        batch_mv<Batch,3072,4096>(f->out,s->ffn,s->update);
        packed_dense<Batch,512,3072,true><<<128,128>>>(
            reinterpret_cast<const unsigned*>(f->router),s->skip,s->scores);
        batch_mv<Batch,768,3072>(f->down,s->skip,s->narrow);
        for(int j=0;j<Batch;j++) {
            select_routes<<<1,32>>>(s[j].scores,f->bias,s[j].ids,s[j].weights);
        }
        if constexpr(Batch==1) {
            if(int err=nc_w1(f->first,s->ids,s->narrow,s->hidden)) return err;
            if(int err=nc_down(f->second,s->ids,s->weights,s->hidden,s->parts,s->narrow)) return err;
        } else {
            // Keep the same strip of rows hot across all prompt routes.
            // Every projection still writes its original slot for ordered reduction.
            constexpr int stride=sizeof(Scratch)/4;
            project<4096,768,stride><<<dim3(16,10*Batch,64),128>>>(f->first,s->ids,s->narrow,s->hidden);
            for(int j=0;j<Batch;j++) activate<<<160,256>>>(s[j].hidden);
            project<768,4096,stride><<<dim3(4,10*Batch,48),128>>>(f->second,s->ids,s->hidden,s->parts);
            for(int j=0;j<Batch;j++) reduce<<<3,256>>>(s[j].parts,s[j].weights,s[j].narrow);
        }
        for(int j=0;j<Batch;j++) {
            norm<<<1,256>>>(s[j].narrow,f->norm);
        }
        batch_mv<Batch,3072,768>(f->up,s->narrow,s->extra);
        for(int j=0;j<Batch;j++) edit->apply(s[j].extra);
    } else {
        batch_mv<Batch,12288,3072>(f->in,s->x,s->ffn);
        for(int j=0;j<Batch;j++) activate<<<48,256>>>(s[j].ffn);
        batch_mv<Batch,3072,12288>(f->out,s->ffn,s->update);
    }
    for(int j=0;j<Batch;j++) {
        edit->apply(s[j].update);
        f->residual.output(streams+j*9216,s[j].update,f->router?s[j].extra:nullptr);
    }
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
    if(pos>2048-PromptWidth) return cudaErrorInvalidValue;
    if(f && f->router) for(int j=0;j<PromptWidth;j++) {
        if(int err=nc_shortcut(f,s+j,r+j*9216)) return err;
    }
    if(m) {
        if(int err=mixer<PromptWidth>(m,e,s,r,memory,pos)) return err;
    }
    return f ? feed<PromptWidth>(f,e,s,r) : cudaSuccess;
}
extern "C" int nc_prompt_stage(const nc::Mixer* m,const nc::Feed* f,const nc::Edit* e,
                                nc::Scratch* s,float* r,float* memory,unsigned pos,unsigned width) {
    switch(width) {
    case 2: return prompt_stage<2>(m,f,e,s,r,memory,pos);
    case 3: return prompt_stage<3>(m,f,e,s,r,memory,pos);
    case 32: return prompt_stage<32>(m,f,e,s,r,memory,pos);
    case 16: return prompt_stage<16>(m,f,e,s,r,memory,pos);
    case 4: return prompt_stage<4>(m,f,e,s,r,memory,pos);
    default: return cudaErrorInvalidValue;
    }
}
extern "C" int nc_finish(const nc::B* read,const nc::B* scale,const nc::B* head,
                          nc::Scratch* s,float* streams,unsigned* token) {
    nc::read_streams<<<1,256>>>(streams,read,scale,s->x);
    nc::mv<262144,3072>(head,s->x,s->logits);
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
__global__ void set_position(unsigned* position,unsigned pos) { *position=pos; }
}
extern "C" int nc_begin_graph() {
    return cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal);
}
extern "C" int nc_end_graph(cudaGraphExec_t* result) {
    cudaGraph_t graph=nullptr;
    auto err=cudaStreamEndCapture(cudaStreamPerThread,&graph);
    if(err!=cudaSuccess) return err;
    if(result) err=cudaGraphInstantiate(result,graph,0);
    cudaGraphDestroy(graph);
    return err;
}
extern "C" int nc_replay(cudaGraphExec_t graph,nc::Scratch* work,unsigned pos) {
    if(pos>=2048) return cudaErrorInvalidValue;
    nc::set_position<<<1,1>>>(&work->position,pos);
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
};
__global__ void embed_one(const B* w,const unsigned* id,float* out) {
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=__bfloat162float(w[size_t(*id)*3072+i]);
}
void mtp_input(const Mtp* m,const B* embed,const unsigned* id,const float* h,Scratch* s) {
    embed_one<<<12,256>>>(embed,id,s->x);
    plain_norm<<<1,256>>>(s->x,m->norm_e,s->ffn);
    plain_norm<<<1,256>>>(h,m->norm_h,s->ffn+3072);
    mv<3072,6144>(m->linear,s->ffn,m->draft);
}
template<int N> void verify_logits(const B* head,Scratch* s) {
    batch_mv<N,262144,3072>(head,s->x,s->logits);
}
}
extern "C" int nc_mtp_prime(const nc::Mtp* m,const nc::B* embed,const unsigned* id,
                             nc::Scratch* s,unsigned pos) {
    using namespace nc;
    if(pos>=2048) return cudaErrorInvalidValue;
    mtp_input(m,embed,id,m->last,s);
    plain_norm<<<1,256>>>(m->draft,m->mixer.residual.scale,s->x);
    mv<256,3072>(m->mixer.k,s->x,s->k);
    mv<256,3072>(m->mixer.v,s->x,s->v);
    save_kv<<<1,256>>>(m->cache,s->k,s->v,pos,nullptr);
    return cudaGetLastError();
}
extern "C" int nc_mtp_remember(const nc::Mtp* m,const nc::B* read,const nc::B* norm,const float* streams) {
    nc::read_streams<<<1,256>>>(streams,read,norm,m->last);
    return cudaGetLastError();
}
extern "C" int nc_mtp_draft(const nc::Mtp* m,const nc::B* embed,const nc::B* head,
                            unsigned* ids,nc::Scratch* s,unsigned pos,unsigned depth) {
    using namespace nc;
    if(depth<1 || depth>2 || pos>2048-depth) return cudaErrorInvalidValue;
    Edit no_edit{};
    for(unsigned i=0;i<depth;i++) {
        mtp_input(m,embed,ids+i,i?m->draft:m->last,s);
        plain_norm<<<1,256>>>(m->draft,m->feed.scale,s->skip);
        if(int err=mixer<1>(&m->mixer,&no_edit,s,m->draft,m->cache,pos+i)) return err;
        if(int err=feed<1>(&m->feed,&no_edit,s,m->draft)) return err;
        plain_norm<<<1,256>>>(m->draft,m->norm,s->x);
        mv<262144,3072>(head,s->x,s->logits);
        nc::argmax<false><<<256,256>>>(s->logits,s->partial,nullptr);
        nc::argmax<true><<<1,256>>>(s->logits,ids+i+1,s->partial);
    }
    return cudaGetLastError();
}
extern "C" int nc_verify_head(const nc::B* read,const nc::B* norm,const nc::B* head,
                              nc::Scratch* s,float* streams,unsigned* ids,unsigned width) {
    if(width!=2 && width!=3) return cudaErrorInvalidValue;
    for(unsigned i=0;i<width;i++)
        nc::read_streams<<<1,256>>>(streams+9216*i,read,norm,s[i].x);
    if(width==2) nc::verify_logits<2>(head,s);
    else nc::verify_logits<3>(head,s);
    for(unsigned i=0;i<width;i++){
        nc::argmax<false><<<256,256>>>(s[i].logits,s[i].partial,nullptr);
        nc::argmax<true><<<1,256>>>(s[i].logits,ids+i,s[i].partial);
    }
    return cudaGetLastError();
}
extern "C" int nc_restore_gdp(nc::History* h,unsigned accepted) {
    if(accepted>1) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(h,h+accepted+1,sizeof(*h),cudaMemcpyDeviceToDevice);
}
