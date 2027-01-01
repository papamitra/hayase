#pragma once
#include <hip/hip_ext.h>

// HIP default stream only. As in
// https://github.com/WANAB3/r9700x2-extreme/blob/4c8ec8720032745ee48e4a73cf38676553ebf448/libr4d/r4d_chain.h
// relax the consumer dispatch barrier, never the producer's. Each engine owns
// one counter per position. A later ordered producer cannot advance a counter
// until all consumers have finished. Unsigned wrap is intentional.
struct AqlPair {
    unsigned* device;
    unsigned* host;
};

namespace {
struct PairTarget {
    unsigned* device;
    unsigned value[6];
};

__device__ inline void publish_row(unsigned* device, unsigned row) {
    if (!threadIdx.x)
        __hip_atomic_fetch_add(device + row, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline void await_row(PairTarget target, unsigned row) {
    if (!threadIdx.x) {
        unsigned spins = 0;
        while (__hip_atomic_load(target.device + row, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_AGENT) != target.value[row]) {
            // Fail closed on a lost dispatch rather than consuming stale data.
            if (++spins == 1048576) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// Snapshot the host counters into the kernel arguments before returning.
// The producer has already been submitted in the same stream.
template<class Kernel, class... Args>
int launch_consumer(AqlPair pair, unsigned rows, unsigned blocks, const unsigned* tiles,
                    Kernel kernel, dim3 grid, unsigned threads, Args... args) {
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    PairTarget target{pair.device, {}};
    for (unsigned i = 0; i < rows; ++i) {
        pair.host[i] += blocks * (tiles ? tiles[i] : 1);
        target.value[i] = pair.host[i];
    }
    void* params[] = {&args..., &target};
    return hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grid, dim3(threads),
                              params, 0, nullptr, nullptr, nullptr, hipExtAnyOrderLaunch);
}
}
