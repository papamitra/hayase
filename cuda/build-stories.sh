#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
backend=${1:-cuda}
case "$backend" in
    cuda|hip) ;;
    *) echo 'usage: build-stories.sh [cuda|hip]' >&2; exit 2 ;;
esac
out="target/stories-$backend"
mkdir -p "$out"
if [ "$backend" = cuda ]; then
    cuda_root=${CUDA_HOME:-/usr/local/cuda}
    "$cuda_root/bin/nvcc" -O3 -arch=sm_121 -shared -Xcompiler=-fPIC \
        "-Xlinker=-rpath" "-Xlinker=$cuda_root/lib64" \
        cuda/backend-$backend.cu -o "$out/libstories_gpu.so"
else
    "${HIPCC:-hipcc}" -O3 -x hip --offload-arch=gfx1201 -shared -fPIC \
        cuda/backend-$backend.cu -o "$out/libstories_gpu.so"
fi
rustc --edition 2024 -O cuda/stories.rs -L "native=$out" -l dylib=stories_gpu \
    '-Clink-arg=-Wl,-rpath,$ORIGIN' -o "$out/stories-$backend"
