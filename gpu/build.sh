#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
backend=${1:-hip}
case "$backend" in
    hip|cuda) ;;
    *) echo 'usage: gpu/build.sh [hip|cuda]' >&2; exit 2 ;;
esac
out=${2:-"target/packed-$backend"}
mkdir -p "$out"
if [ "$backend" = hip ]; then
    "${HIPCC:-hipcc}" -std=c++17 -O3 -x hip --offload-arch=gfx1201 -shared -fPIC \
        gpu/backend.cu -o "$out/libinference_packed_gpu.so"
else
    cuda_root=${CUDA_HOME:-/usr/local/cuda}
    "$cuda_root/bin/nvcc" -std=c++17 -O3 -arch=sm_121 -shared -Xcompiler=-fPIC \
        "-Xlinker=-rpath" "-Xlinker=$cuda_root/lib64" \
        gpu/backend.cu -lcuda -lcublas -o "$out/libinference_packed_gpu.so"
fi
