// Isolated gfx1201 regression check. Build with hipcc -O3 -std=c++17
// --offload-arch=gfx1201 -fgpu-default-stream=per-thread -x hip.
#define NC_SERVER
#include "../cuda/nemochonk.cu"
#include <cstdio>
#include <vector>
#include <random>

#define CHECK(call) do { auto e=(call); if(e!=hipSuccess){ \
    std::fprintf(stderr,"%d: %s\n",__LINE__,hipGetErrorString(e));return 1; } } while(0)

int main(){
    constexpr int rows=3, experts=30;
    using nc::Scratch;
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    auto host=std::vector<Scratch>(rows);
    Scratch* device=nullptr;
    unsigned char *data=nullptr,**table=nullptr;
    CHECK(hipMalloc(&device,rows*sizeof(Scratch)));
    CHECK(hipMalloc(&table,experts*sizeof(*table)));
    CHECK(hipMalloc(&data,experts*CompactBytes));
    std::mt19937 gen(147);
    std::vector<unsigned char> matrix(CompactBytes);
    std::vector<unsigned char*> addresses(experts);
    for(int i=0;i<experts;++i){
        for(auto& x:matrix)x=gen();
        for(int k=Payload+3;k<CompactBytes;k+=4)matrix[k]=118+gen()%10;
        addresses[i]=data+i*CompactBytes;
        CHECK(hipMemcpy(addresses[i],matrix.data(),CompactBytes,hipMemcpyHostToDevice));
    }
    CHECK(hipMemcpy(table,addresses.data(),experts*sizeof(*table),hipMemcpyHostToDevice));
    int checked=0;
    for(int batch:{2,3})for(int shift:{0,4,10})for(int density:{0,1,17,100}){
        for(int t=0;t<batch;t++){
            for(int i=0;i<10;i++)host[t].ids[i]=t*shift+(i+3*t)%10;
            for(auto& x:host[t].hidden)x=gen()%100<density?(int(gen()%2049)-1024)*0.001f:0.f;
        }
        CHECK(hipMemcpy(device,host.data(),rows*sizeof(Scratch),hipMemcpyHostToDevice));
        auto bank=reinterpret_cast<const unsigned char*>(table);
        dim3 grid(6,10*batch);
        sparse_down<stride,true><<<grid,1024>>>(bank,device->ids,device->hidden,device->parts);
        CHECK(hipGetLastError());
        std::vector<float> ref(batch*7680),got(7680);
        for(int t=0;t<batch;t++){
            CHECK(hipMemcpy(ref.data()+t*7680,device[t].parts,sizeof(host[t].parts),hipMemcpyDeviceToHost));
            CHECK(hipMemset(device[t].parts,255,sizeof(host[t].parts)));
        }
        if(batch==2)shared_sparse_down<2><<<grid,1024>>>(bank,device);
        else shared_sparse_down<3><<<grid,1024>>>(bank,device);
        CHECK(hipGetLastError());
        for(int t=0;t<batch;t++){
            CHECK(hipMemcpy(got.data(),device[t].parts,sizeof(host[t].parts),hipMemcpyDeviceToHost));
            if(std::memcmp(got.data(),ref.data()+t*7680,sizeof(host[t].parts)))return 2;
            checked+=7680;
        }
    }
    std::printf("W2 exact: %d floats\n",checked);
    CHECK(hipFree(data));
    CHECK(hipFree(table));
    CHECK(hipFree(device));
}
