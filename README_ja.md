# Hayase

[英語版](README.md)

HayaseはLinuxのamd64（x86_64）とaarch64を対象としたRust製の実験的なLLM推論エンジンです。

Hayaseは、推論処理の設計と高速化で [Abyss](https://github.com/zephel01/Abyss) の実装を大いに参考にしています。

## 実機テスト環境

両機種で DeepSeek V4.1 Flash 1017（GGUF、`UD-IQ2_XXS`）を使い、合成入力で推論をテストしました。

| ハードウェア | OS | メモリ | ストレージ | バックエンド |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS（x86_64） | RAM 128 GB + VRAM 32 GB | NVMe SSD 2台 | HIP（`gfx1201`） |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS（aarch64） | 統合メモリ 128 GB | NVMe SSD 1台 | CUDA 13.0（`sm_121`） |

## ビルド

Rust、Cargo、対象GPUの開発環境を用意し、リポジトリのルートで該当するコマンドを実行してください。

```sh
# R9700 with ROCm 10.1.0
cargo build --locked --release --features hip --target-dir target

# GB10 with CUDA 13
cargo build --locked --release --features cuda --target-dir target
```

## SSDからのexpert読み出しを減らす

Q8のexpertキャッシュを使う場合、`--disk-keep 3 --disk-skip-below 0.15` で上位3件と寄与率15%以上の経路を残せます。キャッシュにないexpertを使うすべての位置で、順位が4位以下かつ寄与率が15%未満のときだけ読み出しを省きます。共有expertとキャッシュにあるexpertはすべて計算し、残した経路の重みは変えません。

CUDAの既定では6件すべてを使います。HIPのQ8キャッシュ利用時は既定で `--tail-skip-w 0.02` が有効です。このしきい値は `--tail-skip-w 0` で無効にできます。`--disk-keep 2` だけを指定すると、未キャッシュの経路は上位2件だけを保護します。入力処理、デコード、投機候補の本体検証に適用する近似で、キャッシュの状態や処理の区切りによって出力が変わります。`--max-cold-share` とは併用できません。TOMLでは `[engine]` の `disk_keep` と `disk_skip_below` を使います。`--timing` の `skipped_disk_routes` は不採用の検証位置も含む省略経路数です。

両方の設定を指定すると、単一トークンの処理と投機候補の検証では `--ssd-tail-keep` と任意の `--ssd-skip-coverage-pct` を優先します。複数トークンの入力処理には引き続き `--disk-keep` と `--disk-skip-below` を使います。

`configs/gb10-fast.toml` でDSparkを使う近似デコードを選べます。モデル、expertの配置表、ドラフト重みのパスを別途指定してください。デコードと投機検証ではキャッシュにある経路をすべて残します。各位置で6経路の重み合計のうちキャッシュが15%以上を占める場合、その位置ではSSDだけにある経路をすべて省きます。15%未満なら、検証区間のいずれかの位置で1位になったexpertも残します。共有expertは常に計算します。省略する重みが15%を超えることがあります。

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
