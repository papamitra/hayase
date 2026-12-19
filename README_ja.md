# Hayase

[English](README.md) · [設定ガイド](CONFIGURATION_ja.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinux（x86_64・aarch64）向けの実験的なRust製推論エンジンです。

| GPU | 主な対象モデル | メモリ | ビルド |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB 統合メモリ | CUDA 13 |

## ベンチマーク

| GPU・モデル | 入力処理（32K） | 生成速度 | 平均KL |
|---|---:|---:|---:|
| R9700・DeepSeek V4.1 Flash 1214 | 1,001 tok/s | 30.46 tok/s | [0.0726 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| GB10・NemoChonk | 283.0 tok/s | 45.43 tok/s | — |

**NemoChonkでは、公式モデルの精度を保つことを目標に、メモリ使用量を抑えて高速化しています。**

入力処理は32,768トークンを初めて読み込むときの速度です。生成速度には応答が始まるまでの待ち時間を含みません。

両機とも拒否抑制は無効です。R9700では別途用意したexpert頻度表を使い、GB10ではgreedyで生成しました。

## GB10でNemoChonkを起動

公式の重みと `tekken.json` を同じディレクトリに置きます。

```sh
cargo build --locked --release --no-default-features --features nc-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --nc /path/to/NemoChonk --graph --mtp 2
```

NemoChonkは `127.0.0.1:8091/v1` でモデル `hayase-nemochonk-nano-95b-a7b` を提供します。テキスト専用、同時1件、入力と出力の合計は最大32,768トークンです。

拒否抑制を使う場合は、[編集ファイル（約1 MB）](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors)をダウンロードし、起動時に `--uncensor /path/to/abliteration_edit.safetensors` を追加します。

NemoChonkのチャットAPIは、指定なしではgreedyです。サンプリングの例は `{"temperature":0.8,"top_p":0.95,"seed":42}` です。`temperature: 0` は最大スコアの候補を選びます。温度の指定がなく、候補を絞るフィルターのみ指定した場合は温度1を使います。ほかに`top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`を指定できます。

## R9700でDeepSeekのOpenAI互換サーバーを起動

RustとGPU用の開発ツールをインストールします。GGUFの全分割ファイルを同じディレクトリに置き、公式の[トークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)と同じモデル用のDSpark重みを用意してください。以下のパスを置き換え、リポジトリのルートで実行します。

```sh
cargo build --locked --release --features hip,deepseek-recipe --bin hayase-server --target-dir target

export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_CHAT_BACKEND=recipe
./target/release/hayase-server --config auto \
  --model /path/to/first-shard.gguf \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

DeepSeek Flash 1214で拒否抑制を使う場合は、起動時に同梱のベクトルを `--uncensor assets/abl/v41-1214-mrfakename.abl` で指定します。

`http://127.0.0.1:8091/health` で起動を確認できます。`/v1/models` と `/v1/chat/completions` には `HAYASE_API_KEY` をBearerトークンとして指定してください。思考モードは既定で有効です。

Qualityプリセット、サンプリング、ツール、画像入力、拒否抑制については[設定ガイド](CONFIGURATION_ja.md)を参照してください。

## ライセンス

Hayaseは、推論処理の設計と高速化にあたり、[Abyss](https://github.com/zephel01/Abyss) と [Strata-DS](https://github.com/Jackwwg83/Strata-DS) の実装を参考にしています。

Hayase本体はMITライセンスです。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付しています。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
