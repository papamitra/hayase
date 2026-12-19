# Hayase

[English](README.md) · [設定ガイド](CONFIGURATION_ja.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinux（x86_64・aarch64）向けの実験的なRust製推論エンジンです。

| GPU | 主な対象モデル | メモリ | ビルド |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB 統合メモリ | CUDA 13 |

## R9700のベンチマーク

| 32K入力処理 | 32Kの初回予測まで | 6ターンの生成速度 | 平均KL |
|---:|---:|---:|---:|
| 1,001 tok/s | 32.75秒 | 30.46 tok/s | 0.0726 nats |

Ryzen 5 7500F、NVMe SSD 1台、UD-IQ2_XXS、[無印](configs/r9700.toml)で測定しました。DSparkと外部のexpert頻度表（しきい値0.25%）を使用し、拒否抑制は無効です。頻度表は同梱していません。

- **入力処理**はKVを再利用せず、32,768トークンの入力10件で測定しました。長文では上層の計算を一部省略します。
- **生成速度**は会話とコード作成を含む合成6ターンを2回測定した値です。KVを再利用し、各回1,920トークンを生成しました。各ターンの初動待ちを含めると20.12 tok/sです。
- **KL**は[Anemoneの参照分布](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden)と全語彙の確率を比較した値です。18問、計2,080地点で参照モデルのトークン列を入力しました。

## GB10の簡易ベンチマーク（NemoChonk）

| 32K入力処理 | 32Kの初回予測まで | 6ターンの生成速度 |
|---:|---:|---:|
| 283.0 tok/s | 115.78秒 | 45.43 tok/s |

公式BF16/MXFP4重み、greedy、MTP深さ2、CUDA Graph有効、拒否抑制なし。モデル読み込みとHTTP通信を除いたエンジン内部の測定値です。

- **入力処理**は[合成10問](tools/nc_pp32.py)を各32,768トークン、推論強度lowで測定。KVを再利用せず、全層を計算しました。
- **生成速度**は[会話とコード作成の6ターン](tools/nc_session_tasks.py)を推論強度highで2回測定。各回1,920トークンを生成し、各ターンの初動待ちを除きました。最初の4,091トークンの入力から初回予測までは約14.8秒です。

NemoChonkの最適化では、最適化前のHayaseとの**ビット完全一致**を目標にしています。重みは可逆圧縮し、固定入力32位置で全語彙のlogitsが参照値とビット単位で一致することを確認しました。別の6ターン試験ではMTPの有無で全1,920個の生成トークンIDが一致しました。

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
