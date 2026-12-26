// Wave32 compatibility for the NC kernels on gfx1201.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#define CUDART_INF_F INFINITY
#define __nv_bfloat16 __hip_bfloat16
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaError_t hipError_t
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecord hipEventRecord
#define cudaEvent_t hipEvent_t
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphInstantiate(exec, graph, flags) hipGraphInstantiateWithFlags(exec, graph, flags)
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraph_t hipGraph_t
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyFromSymbol(dst,sym,n) hipMemcpyFromSymbol(dst,&sym,n,0,hipMemcpyDeviceToHost)
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamPerThread hipStreamPerThread
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

#define NC_MASK 0xffffffffULL

extern "C" {
int nc_alloc(void** ptr, size_t bytes) { return hipMalloc(ptr,bytes); }
int nc_free(void* ptr) { return hipFree(ptr); }
int nc_copy(void* dst,const void* src,size_t bytes,int kind) {
    return hipMemcpy(dst,src,bytes,static_cast<hipMemcpyKind>(kind));
}
int nc_set(void* ptr,int value,size_t bytes) { return hipMemset(ptr,value,bytes); }
int nc_mem_info(size_t* free,size_t* total) { return hipMemGetInfo(free,total); }
// The host pointer owns the allocation. Only the mapped alias goes into kernels.
int nc_alloc_bank(void** gpu,void** host,size_t bytes) {
    auto err=hipHostMalloc(host,bytes,hipHostMallocMapped);
    if(err!=hipSuccess) return err;
    err=hipHostGetDevicePointer(gpu,*host,0);
    if(err!=hipSuccess) (void)hipHostFree(*host);
    return err;
}
int nc_free_bank(void* host) { return hipHostFree(host); }
}
