# Hayase

[English](README.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinux（x86_64・aarch64）向けの実験的なRust製推論エンジンである。

| GPU | 主な対象モデル | メモリ | ビルド |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB 統合メモリ | CUDA 13 |

## ベンチマーク

| GPU・モデル | 入力処理（32K） | 生成速度 | 平均KL |
|---|---:|---:|---:|
| R9700・DeepSeek V4.1 Flash 1214 | 1,001 tok/s | 30.46 tok/s | [0.0726 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| GB10・Mistral 5 Nano | 608.3 tok/s | 45.26 tok/s | — |

**Mistral 5 Nanoでは、公式モデルの重みを追加で量子化せず、元の精度を維持する。**

入力処理は32,768トークンを初めて読み込むときの速度を示す。生成速度には応答が始まるまでの待ち時間を含まない。

両機とも拒否抑制を無効にした。R9700では別途用意したexpert頻度表を使い、GB10ではgreedyで生成した。

## GB10でMistral 5 Nanoを起動

公式の重みと `tekken.json` を同じディレクトリに置く。

```sh
cargo build --locked --release --features nc-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --nc /path/to/model --graph --mtp 2
```

Mistral 5 Nanoは `127.0.0.1:8091/v1` でモデル `hayase-nemochonk-nano-95b-a7b` を提供する。テキスト専用で、同時に処理できるリクエストは1件。入力と出力は合計262,144トークンまで。サーバーの稼働中は、別の会話でもシステム指示やツール定義、直近の入力のうち先頭から一致する部分を再利用できる。

拒否抑制を使う場合は、[編集ファイル（約1 MB）](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors)をダウンロードし、起動時に `--uncensor /path/to/abliteration_edit.safetensors` を追加する。

Mistral 5 NanoのチャットAPIは、既定でgreedyを使う。サンプリングを使うには、例えば `{"temperature":0.8,"top_p":0.95,"seed":42}` を指定する。`temperature: 0` は最大スコアの候補を選ぶ。温度の指定がなく、候補を絞るフィルターのみ指定した場合は温度1を使う。ほかに `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty` も指定できる。

## GB10でMuse-Glimmerを起動

```sh
cargo build --locked --release --features muse-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --muse /path/to/Muse-Glimmer-1.5-30B-NVFP4
```

モデル名は `Muse-Glimmer-1.5-30B-NVFP4`。接続先は `http://127.0.0.1:8092/v1`。Bearer認証で `/chat/completions` と `/completions` を使える。チャットには公式の `chat_template.jinja` が必要。画像を含む入力と出力を合わせて8,192トークンまで。関数の定義を `tools` で渡し、実行結果を `tool_call_id` 付きの `tool` メッセージで返せる。

画像はユーザーの `content` 配列に `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` として渡す。PNGとJPEGを複数指定できる。1枚あたり最大4,096画像トークン、リクエスト全体で16 MiBまで。外部URLと動画には未対応。画像付きのリクエストでは前回のKVキャッシュを使わない。

既定はgreedy。DFlash-2を使う場合は起動前に `HAYASE_MUSE_ASSISTANT` に補助モデルのディレクトリを指定する。サンプリング時は本体だけで生成する。チャットの `reasoning_effort` は `low`、`medium`、`high`、`xhigh`（既定）から選べる。思考は `reasoning_content`、本文は `content` に返す。

拒否抑制を使う場合は、[Muse-Glimmer専用の編集ファイル（約5.6 MB）](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated/resolve/main/abliteration-edit.npz)をダウンロードし、起動時に `--uncensor /path/to/abliteration-edit.npz` を追加する。既定は無効。

## R9700でDeepSeekのOpenAI互換サーバーを起動

RustとGPU用の開発ツールをインストールする。GGUFの全分割ファイルを同じディレクトリに置き、公式の[トークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)と同じモデル用のDSpark重みを用意する。以下のパスを置き換え、リポジトリのルートで実行する。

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

DeepSeek Flash 1214で拒否抑制を使う場合は、起動時に同梱のベクトルを `--uncensor assets/abl/v41-1214-mrfakename.abl` で指定する。

`http://127.0.0.1:8091/health` で起動を確認できる。`/v1/models` と `/v1/chat/completions` には `HAYASE_API_KEY` をBearerトークンとして指定する。思考モードは既定で有効。

## ライセンス

Hayaseは、推論処理の設計と高速化にあたり、[Abyss](https://github.com/zephel01/Abyss) と [Strata-DS](https://github.com/Jackwwg83/Strata-DS) の実装を参考にしている。

Hayase本体にはMITライセンスを適用する。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付している。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
