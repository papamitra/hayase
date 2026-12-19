// Synthetic, single-dispatch test of the R9700 memory counters.
// hipcc -O3 --offload-arch=gfx1201 tools/r9700_read_probe.hip -o probe
// rocprofv3 --pmc FETCH_SIZE --kernel-include-regex read_probe -f csv -d probe-dir -- ./probe
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define TRY(call) do { auto status = call; if (status != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status)); return 1; } } while (0)

__global__ void read_probe(const uint4* __restrict__ data, unsigned count,
                           unsigned* __restrict__ out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = i;
    for (; i < count; i += blockDim.x * gridDim.x) {
        const uint4 x = data[i];
        sum += (x.x + x.y) + (x.z + x.w);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

int main() {
    constexpr unsigned blocks = 1024, threads = 256;
    constexpr size_t max_bytes = 512u << 20;
    uint4* src = nullptr;
    unsigned* dst = nullptr;
    TRY(hipMalloc(&src, max_bytes));
    TRY(hipMalloc(&dst, blocks * threads * sizeof(unsigned)));
    TRY(hipMemset(src, 1, max_bytes));
    hipEvent_t start, end;
    TRY(hipEventCreate(&start));
    TRY(hipEventCreate(&end));
    for (unsigned mib : {512u, 0u, 128u, 256u, 512u}) {
        unsigned count = (mib << 20) / sizeof(uint4);
        TRY(hipEventRecord(start));
        read_probe<<<blocks, threads>>>(src, count, dst);
        TRY(hipGetLastError());
        TRY(hipEventRecord(end));
        TRY(hipEventSynchronize(end));
        float ms = 0;
        TRY(hipEventElapsedTime(&ms, start, end));
        unsigned value;
        TRY(hipMemcpy(&value, dst, sizeof(value), hipMemcpyDeviceToHost));
        if (value != count / (blocks * threads) * 4u * 0x01010101u) return 2;
        std::printf("%3u MiB, %.4f ms, %.2f GB/s logical reads\n",
                    mib, ms, double(mib << 20) / (ms * 1e6));
    }
    TRY(hipEventDestroy(start));
    TRY(hipEventDestroy(end));
    TRY(hipFree(dst));
    TRY(hipFree(src));
}
