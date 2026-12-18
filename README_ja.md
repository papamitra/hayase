# Hayase

[English](README.md) · [設定ガイド](CONFIGURATION_ja.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはDeepSeek V4.1 Flash 1214向けの実験的なRust製推論エンジンです。Linux（x86_64・aarch64）上でGPUメモリ、システムRAM、NVMe SSDを使って推論します。

| GPU | 動作確認済みGGUF | メモリ | ビルド |
|---|---|---|---|
| Radeon AI PRO R9700 | [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_M) | 128 GB 統合メモリ | CUDA 13 |

## R9700のベンチマーク

| 32K入力処理 | 32Kの初回予測まで | 6ターンの生成速度 | 平均KL |
|---:|---:|---:|---:|
| 1,001 tok/s | 32.75秒 | 30.46 tok/s | 0.0726 nats |

Ryzen 5 7500F、NVMe SSD 1台、UD-IQ2_XXS、[無印](configs/r9700.toml)で測定しました。DSparkと外部のexpert頻度表（しきい値0.25%）を使用し、拒否抑制は無効です。頻度表は同梱していません。

- **入力処理**はKVを再利用せず、32,768トークンの入力10件で測定しました。長文では上層の計算を一部省略します。
- **生成速度**は会話とコード作成を含む合成6ターンを2回測定した値です。KVを再利用し、各回1,920トークンを生成しました。各ターンの初動待ちを含めると20.12 tok/sです。
- **KL**は[Anemoneの参照分布](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden)と全語彙の確率を比較した値です。18問、計2,080地点で参照モデルのトークン列を入力しました。

## OpenAI互換サーバーの起動

RustとGPU用の開発ツールをインストールします。GGUFの全分割ファイルを同じディレクトリに置き、公式の[トークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)と同じモデル用のDSpark重みを用意してください。以下のパスを置き換え、リポジトリのルートで実行します。

```sh
cargo build --locked --release --features hip,deepseek-recipe --target-dir target

export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_CHAT_BACKEND=recipe
./target/release/hayase-server --config auto \
  --model /path/to/first-shard.gguf \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

GB10では `hip` を `cuda` に置き換え、起動コマンドに `--expert-profile /path/to/profile.json` を追加します。R9700用の配置表は同梱しています。

`http://127.0.0.1:8091/health` で起動を確認できます。`/v1/models` と `/v1/chat/completions` には `HAYASE_API_KEY` をBearerトークンとして指定してください。思考モードは既定で有効です。

Qualityプリセット、サンプリング、ツール、画像入力、拒否抑制については[設定ガイド](CONFIGURATION_ja.md)を参照してください。

## ライセンス

Hayaseは、推論処理の設計と高速化にあたり、[Abyss](https://github.com/zephel01/Abyss) と [Strata-DS](https://github.com/Jackwwg83/Strata-DS) の実装を参考にしています。

Hayase本体はMITライセンスです。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付しています。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
