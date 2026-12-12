# GB10とR9700でStories260Kを動かす

GB10ではCUDA 13とRustを用意し、プロジェクトルートで実行する。

```sh
mkdir -p weights
base=https://huggingface.co/karpathy/tinyllamas/resolve/cbffbc90324256436c13dc6b4592c82c1e716354/stories260K
curl -fLS "$base/stories260K.bin" -o weights/stories260K.bin
curl -fLS "$base/tok512.bin" -o weights/tok512.bin
./cuda/build-stories.sh
./target/stories-cuda/stories-cuda weights/stories260K.bin weights/tok512.bin 64
```

Rustがチェックポイントを読み込み、greedy生成する。CUDAカーネルが
Transformerの全層とlogitsを計算し、KVキャッシュをGPUに保持する。

対応する重みはllama2.c形式のFP32 Stories260Kのみ。
[重みと語彙の配布元](https://huggingface.co/karpathy/tinyllamas/tree/cbffbc90324256436c13dc6b4592c82c1e716354/stories260K)

## プロンプトの続きを生成する

```sh
./target/stories-cuda/stories-cuda weights/stories260K.bin weights/tok512.bin 64 \
    --prompt 'Once upon a time, there was a dragon'
printf '%s' 'The little girl opened the door' |
    ./target/stories-cuda/stories-cuda weights/stories260K.bin weights/tok512.bin 64 --stdin
```

入力はUTF-8で渡す。Rustがモデル付属の `tok512.bin` で入力をトークン化し、
GPUが入力を処理してから続きを生成する。標準出力には生成した続きだけを表示する。
入力を省略するとBOSから生成する。コンテキストの上限は512トークンで、
入力が長いときは残りの枠に合わせて出力トークン数を減らす。

## R9700で実行する

同じ重みと語彙を使う。ROCm 10.1.0の開発環境で `hipcc` にパスを通すか、
`HIPCC` で指定する。

```sh
./cuda/build-stories.sh hip
./target/stories-hip/stories-hip weights/stories260K.bin weights/tok512.bin 64
```

R9700でも同じ `--prompt` と `--stdin` を使える。

CUDAとHIPのランタイム呼び出しは、それぞれ `backend-cuda.cu` と
`backend-hip.cu` に置く。Rustの生成処理とGPU上のモデル計算は共通で、
ビルド時に選んだバックエンドだけをリンクする。
