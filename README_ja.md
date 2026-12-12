# Hayase

[英語版](README.md)

HayaseはLinuxのamd64（x86_64）とaarch64を対象としたRust製の実験的なLLM推論エンジンです。

Hayaseは、推論処理の設計と高速化で [Abyss](https://github.com/zephel01/Abyss) の実装を大いに参考にしています。

## ビルド

Rust、Cargo、対象GPUの開発環境を用意し、リポジトリのルートで該当するコマンドを実行してください。

```sh
# R9700 with ROCm 10.1.0
cargo build --locked --release --features hip --target-dir target

# GB10 with CUDA 13
cargo build --locked --release --features cuda --target-dir target
```

## 拒否抑制を使う

`first_shard` にDeepSeek V4.1 Flash 1017の最初のGGUF分割ファイルを、`tokenizer_json` に公式トークナイザーのパスを設定してください。リポジトリのルートで次のコマンドを実行します。[公式トークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json)

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --uncensor assets/abl/v41-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

mrfakenameが公開した `abliteration-edit.npz` をAbyssのABL1形式に変換して同梱しています。`--uncensor` を指定した実行で有効になります。[出典とチェックサム](assets/abl/README.md) · [MITライセンス（Copyright (c) 2023 DeepSeek）](assets/abl/LICENSE)

## ライセンス

Hayase本体はMITライセンスです。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付しています。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE)

[実行手順](gpu/README.md)
