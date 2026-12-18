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
struct Connection {
    const B *read, *scale, *keep, *write;
    void input(float* streams,float* x) const {
        read_streams<<<1,256>>>(streams,read,scale,x);
    }
    void output(float* streams,float* x,float* extra=nullptr) const {
        write_streams<<<12,256>>>(streams,keep,write,x,extra);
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
struct Scratch {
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
template<int N,int K> void mv(const B* w,const float* x,float* y) {
    dense<K,false><<<N/4,128>>>(w,x,y);
}
}
extern "C" size_t nc_temp_bytes() { return sizeof(nc::Scratch); }
extern "C" size_t nc_history_bytes() { return sizeof(nc::History); }
extern "C" int nc_start(const nc::B* table, const unsigned* token,float* streams) {
    nc::embed<<<12,256>>>(table,token,streams);
    return cudaGetLastError();
}
extern "C" int nc_mixer(const nc::Mixer* m, const nc::Edit* edit, nc::Scratch* s,
                         float* streams,float* memory,unsigned pos) {
    using namespace nc;
    m->residual.input(streams,s->x);
    if (m->cq) {
        auto* h=reinterpret_cast<History*>(memory);
        mv<3072,3072>(m->q,s->x,s->q);
        mv<9216,3072>(m->k,s->x,s->k);
        mv<4608,3072>(m->v,s->x,s->v);
        mv<1536,3072>(m->gate,s->x,s->gate);
        mv<72,3072>(m->beta,s->x,s->beta);
        mv<24,3072>(m->decay,s->x,s->decay);
        conv<<<12,256>>>(s->q,m->cq,h->q);
        conv<<<36,256>>>(s->k,m->ck,h->k);
        conv<<<18,256>>>(s->v,m->cv,h->v);
        delta<<<384,128>>>(h->state,s->q,s->k,s->v,s->beta,s->decay,m->a,m->bias,s->gate,s->attention);
        group_norm<<<24,32>>>(s->attention,m->norm);
        mv<3072,1536>(m->o,s->attention,s->update);
    } else {
        const unsigned* current = pos==~0u ? &s->position : nullptr;
        if(!current && pos>=2048) return cudaErrorInvalidValue;
        mv<4096,3072>(m->q,s->x,s->q);
        mv<256,3072>(m->k,s->x,s->k);
        mv<256,3072>(m->v,s->x,s->v);
        save_kv<<<1,256>>>(memory,s->k,s->v,pos,current);
        attend<<<16,256>>>(memory,s->q,s->attention,pos+1,current);
        mv<3072,4096>(m->o,s->attention,s->update);
    }
    edit->apply(s->update);
    m->residual.output(streams,s->update);
    return cudaGetLastError();
}
extern "C" int nc_shortcut(const nc::Feed* f,nc::Scratch* s,float* streams) {
    nc::read_streams<<<1,256>>>(streams,f->shortcut,f->scale,s->skip);
    return cudaGetLastError();
}
extern "C" int nc_feed(const nc::Feed* f,const nc::Edit* edit,nc::Scratch* s,float* streams) {
    using namespace nc;
    f->residual.input(streams,s->x);
    if (f->router) {
        mv<4096,3072>(f->in,s->x,s->ffn);
        activate<<<16,256>>>(s->ffn);
        mv<3072,4096>(f->out,s->ffn,s->update);
        int err=nc_route(f->router,s->skip,f->bias,s->scores,s->ids,s->weights);
        if(err) return err;
        if((err=nc_latent_in(f->down,s->skip,s->narrow))) return err;
        if((err=nc_w1(f->first,s->ids,s->narrow,s->hidden))) return err;
        if((err=nc_down(f->second,s->ids,s->weights,s->hidden,s->parts,s->narrow))) return err;
        if((err=nc_latent_out(f->up,f->norm,s->narrow,s->extra))) return err;
        edit->apply(s->extra);
    } else {
        mv<12288,3072>(f->in,s->x,s->ffn);
        activate<<<48,256>>>(s->ffn);
        mv<3072,12288>(f->out,s->ffn,s->update);
    }
    edit->apply(s->update);
    f->residual.output(streams,s->update,f->router?s->extra:nullptr);
    return cudaGetLastError();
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
