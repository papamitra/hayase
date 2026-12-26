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
    // Compare both MTP verification widths, including shared routes.
    int w1_checked=0;
    for(int batch:{2,3})for(int shift:{0,4,10}){
        for(int t=0;t<batch;t++){
            for(int i=0;i<10;i++)host[t].ids[i]=t*shift+(i+3*t)%10;
            for(auto& x:host[t].narrow)x=(int(gen()%2049)-1024)*0.001f;
        }
        CHECK(hipMemcpy(device,host.data(),rows*sizeof(Scratch),hipMemcpyHostToDevice));
        auto bank=reinterpret_cast<const unsigned char*>(table);
        project<4096,768,stride,true,true><<<dim3(16,10*batch,64),128>>>(
            bank,device->ids,device->narrow,device->hidden);
        activate<stride><<<dim3(160,batch),256>>>(device->hidden);
        CHECK(hipGetLastError());
        std::vector<float> ref(batch*40960),got(40960);
        for(int t=0;t<batch;t++){
            CHECK(hipMemcpy(ref.data()+t*40960,device[t].hidden,sizeof(host[t].hidden),hipMemcpyDeviceToHost));
            CHECK(hipMemset(device[t].hidden,255,sizeof(host[t].hidden)));
        }
        verify_w1<<<dim3(8,10*batch,64),128>>>(bank,device);
        CHECK(hipGetLastError());
        for(int t=0;t<batch;t++){
            CHECK(hipMemcpy(got.data(),device[t].hidden,sizeof(host[t].hidden),hipMemcpyDeviceToHost));
            if(std::memcmp(got.data(),ref.data()+t*40960,sizeof(host[t].hidden)))return 4;
            w1_checked+=40960;
        }
    }
    std::printf("W1 exact: %d floats\n",w1_checked);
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
    // Dyadic inputs and bounded scales keep all FP32 sums exact. Exercise
    // every tail length plus full tiles, changing route order per token.
    std::vector<ExpertRow> prompt(33);
    ExpertRow* drows=nullptr;
    CHECK(hipMalloc(&drows,prompt.size()*sizeof(ExpertRow)));
    for(int i=0;i<10;i++){
        for(auto& x:matrix)x=gen();
        for(int k=Payload+3;k<CompactBytes;k+=4)matrix[k]=120;
        CHECK(hipMemcpy(addresses[i],matrix.data(),CompactBytes,hipMemcpyHostToDevice));
    }
    for(int t=0;t<33;t++){
        for(int k=0;k<10;k++)prompt[t].ids[k]=(t+k)%10;
        for(auto& x:prompt[t].hidden)x=float(int(gen()%3)-1);
    }
    auto bank=reinterpret_cast<const unsigned char*>(table);
    int compared=0;
    auto ref=prompt,got=prompt,packed=prompt;
    // Convert the FP32 pair transpose back to the compact W1 output order.
    for(int t=0;t<33;t++)for(int slot=0;slot<10;slot++){
        auto src=prompt[t].hidden+slot*4096;
        auto dst=reinterpret_cast<nc::B*>(packed[t].hidden+slot*4096);
        for(int i=0;i<4096;i++){
            int p=i/2,d=(p&1024)|((p&31)<<5)|((p>>5)&31);
            dst[i]=__float2bfloat16(src[2*d+i%2]);
        }
    }
    for(int batch=17;batch<=33;batch++){
        int count=batch*10;
        size_t bytes=batch*sizeof(ExpertRow);
        CHECK(hipMemcpy(drows,prompt.data(),bytes,hipMemcpyHostToDevice));
        group_routes<<<1,512>>>(device,drows,count);
        grouped_down<true><<<dim3(6,60),1024>>>(bank,device,drows,count);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(ref.data(),drows,bytes,hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(drows,prompt.data(),bytes,hipMemcpyHostToDevice));
        tensor_down<<<dim3(6,30),256>>>(bank,device,drows,count);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(got.data(),drows,bytes,hipMemcpyDeviceToHost));
        for(int t=0;t<batch;t++)for(int k=0;k<7680;k++){
            if(got[t].parts[k]!=ref[t].parts[k])return 3;
        }
        CHECK(hipMemcpy(drows,packed.data(),bytes,hipMemcpyHostToDevice));
        tensor_down<true><<<dim3(6,30),256>>>(bank,device,drows,count);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(got.data(),drows,bytes,hipMemcpyDeviceToHost));
        for(int t=0;t<batch;t++)for(int k=0;k<7680;k++){
            if(got[t].parts[k]!=ref[t].parts[k])return 5;
            compared++;
        }
    }
    std::printf("W2 prompt exact on dyadic inputs: %d floats\n",compared);
    CHECK(hipFree(drows));
    CHECK(hipFree(data));
    CHECK(hipFree(table));
    CHECK(hipFree(device));
}
