#include <hip/hip_runtime.h>

#include "stories-kernel.h"

extern "C" int stories_forward(const float* weights, float* cache, float* logits,
                               int token, int position) {
    forward<<<1, Vocab>>>(weights, cache, logits, token, position);
    return hipGetLastError();
}

extern "C" int stories_alloc(void** buffer, size_t bytes) {
    return hipMalloc(buffer, bytes);
}

extern "C" void stories_free(void* buffer) {
    (void)hipFree(buffer);
}

extern "C" int stories_upload(void* dst, const void* src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
}

extern "C" int stories_download(void* dst, const void* src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
}
