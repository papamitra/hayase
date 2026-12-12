#include <cuda_runtime.h>

#include "stories-kernel.h"

extern "C" int stories_forward(const float* weights, float* cache, float* logits,
                               int token, int position) {
    forward<<<1, Vocab>>>(weights, cache, logits, token, position);
    return cudaGetLastError();
}

extern "C" int stories_alloc(void** buffer, size_t bytes) {
    return cudaMalloc(buffer, bytes);
}

extern "C" void stories_free(void* buffer) {
    (void)cudaFree(buffer);
}

extern "C" int stories_upload(void* dst, const void* src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

extern "C" int stories_download(void* dst, const void* src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}
