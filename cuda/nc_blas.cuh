// Included in namespace nc. For wide prompts only, the routing table and
// dense projections run in separate phases on the same per-thread stream.
// Borrow the table's storage for contiguous BF16 matrices without extra Lt workspace.
namespace dense {
constexpr size_t page=1<<20;
constexpr size_t workspace=0;
static_assert(281*page<=256*sizeof(Scratch)); // Up projection input starts at page 280.

struct Plan {
    int n=0,k=0;
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t w=nullptr,x=nullptr,y=nullptr;
    cublasLtMatmulHeuristicResult_t choice{};
    ~Plan(){
        if(y)cublasLtMatrixLayoutDestroy(y);
        if(x)cublasLtMatrixLayoutDestroy(x);
        if(w)cublasLtMatrixLayoutDestroy(w);
        if(op)cublasLtMatmulDescDestroy(op);
    }
    bool init(cublasLtHandle_t handle,cublasLtMatmulPreference_t pref,int rows,int cols){
        n=rows;k=cols;
        auto transpose=CUBLAS_OP_T;
        int count=0;
        bool ok=!cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F)
            && !cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose))
            && !cublasLtMatrixLayoutCreate(&w,CUDA_R_16BF,k,n,k)
            && !cublasLtMatrixLayoutCreate(&x,CUDA_R_16BF,k,256,k)
            && !cublasLtMatrixLayoutCreate(&y,CUDA_R_32F,n,256,sizeof(Scratch)/4);
        if(!ok)return false;
        // The 64x64 router tile changed accumulation order on GB10.
        // Keep the native prefill if Lt cannot offer the validated tile.
        cublasLtMatmulHeuristicResult_t candidates[16];
        if(cublasLtMatmulAlgoGetHeuristic(handle,op,w,x,y,y,pref,n==512?16:1,candidates,&count))
            return false;
        for(int i=0;i<count;i++){
            auto& candidate=candidates[i];
            if(candidate.state!=CUBLAS_STATUS_SUCCESS)continue;
            if(n==512){
                int tile=0;
                size_t bytes=0;
                if(cublasLtMatmulAlgoConfigGetAttribute(&candidate.algo,CUBLASLT_ALGO_CONFIG_TILE_ID,
                   &tile,sizeof(tile),&bytes) || tile!=CUBLASLT_MATMUL_TILE_64x104)continue;
            }
            choice=candidate;
            return true;
        }
        return false;
    }
};

struct Context {
    cublasLtHandle_t handle=nullptr;
    static constexpr int shapes[][2]={
        {9216,3072},{4608,3072},{3072,3072},{1536,3072},{3072,1536},
        {4096,3072},{3072,4096},{12288,3072},{3072,12288},
        {512,3072},{768,3072},{3072,768}
    };
    Plan plans[sizeof(shapes)/sizeof(shapes[0])];
    bool ready=false;
    Context(){
        cublasLtMatmulPreference_t pref=nullptr;
        if(cublasLtCreate(&handle) || cublasLtMatmulPreferenceCreate(&pref))return;
        ready=!cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &workspace,sizeof(workspace));
        int i=0;
        for(auto& p:plans){
            if(!ready)break;
            ready=p.init(handle,pref,shapes[i][0],shapes[i][1]);
            ++i;
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }
    ~Context(){if(handle)cublasLtDestroy(handle);}
};

struct Window;
static thread_local Window* current=nullptr;
struct Window {
    Scratch* base;
    Context* ctx=nullptr;
    bool failed=false;
    Window(const Window&)=delete;
    Window& operator=(const Window&)=delete;
    Window(Scratch* root,bool split):base(root){
        if(split && tensor_prefill()){
            static thread_local Context context;
            if(context.ready){
                ctx=&context;
                current=this;
            }
        }
    }
    ~Window(){current=nullptr;}
    unsigned char* arena()const{return reinterpret_cast<unsigned char*>(base+256);}
    B* linear(const Scratch* p)const{
        // page_rows<K> * K BF16 elements fit one page, including K=4096.
        return reinterpret_cast<B*>(arena()+(p-base)*page);
    }
    bool run(int n,int k,const Scratch* weights,const Scratch* inputs,float* y){
        for(auto& p:ctx->plans)if(p.n==n && p.k==k){
            float alpha=1,beta=0;
            return !cublasLtMatmul(ctx->handle,p.op,&alpha,linear(weights),p.w,linear(inputs),p.x,
                                   &beta,y,p.y,y,p.y,&p.choice.algo,nullptr,
                                   workspace,cudaStreamPerThread);
        }
        return false;
    }
};
__global__ void apply_sigmoid(float* y,int n){
    int i=blockIdx.x*256+threadIdx.x;
    float& v=y[i/n*(sizeof(Scratch)/4)+i%n];
    v=sigmoid(v);
}
} // namespace dense

struct ProjectionTarget {
    Scratch* pages;
    B* linear;
    ProjectionTarget(Scratch* p):pages(p),linear(dense::current?dense::current->linear(p):nullptr){}
    __device__ Scratch& operator[](int i)const{return pages[i];}
};
