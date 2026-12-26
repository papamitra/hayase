# Hayase

[English](README.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinux（x86_64・aarch64）向けの実験的なRust製推論エンジンです。ローカルでモデルを実行し、OpenAI互換APIで利用できます。

| GPU | 対応モデル | メモリ | 開発環境 |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214、Mistral 5 Nano | 32 GB VRAM + 128 GB RAM | ROCm 10.1.0（gfx1201対応の `hipcc`） |
| NVIDIA GB10 | Mistral 5 Nano、Muse-Glimmer 1.5 30B | 128 GB 統合メモリ | CUDA 13（MuseにはcuBLASも必要） |

## 起動方法

Rust、OpenSSL、上の表にあるGPU用の開発ツールを用意します。リポジトリのルートでAPIキーを生成し、表示された値をクライアントの設定用に控えてください。

```sh
export HAYASE_API_KEY="$(openssl rand -hex 32)"
printf '%s\n' "$HAYASE_API_KEY"
```

同じ端末で、使うモデルとGPUに合うコマンドを1つ実行します。`/path/to/...` は実際のパスに置き換えてください。初回はCargoがサーバーをビルドします。

### DeepSeek V4.1 Flash 1214 (R9700)

次のファイルを元の名前のまま同じディレクトリに置き、最初の分割ファイルを指定して起動します。

- [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS)の全6ファイル
- 公式の[トークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)（`tokenizer.json`）
- [Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)の `DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf`

```sh
cargo run --locked --release --features hip,deepseek-recipe --bin hayase-server -- \
  --model /path/to/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf
```

### Mistral 5 Nano

[Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)の公式重み（BF16/MXFP4）、`params.json`、`tekken.json` を同じディレクトリに置きます。

#### R9700

```sh
cargo run --locked --release --features nc-hip-server --bin hayase-server -- \
  --nc /path/to/model
```

#### GB10

```sh
cargo run --locked --release --features nc-server --bin hayase-server -- \
  --nc /path/to/model
```

### Muse-Glimmer 1.5 30B (GB10)

[Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)の公式モデル（NVFP4）を `chat_template.jinja` と一緒にダウンロードします。モデルのディレクトリ内に `assistant` ディレクトリを作り、[DFlash-2の補助モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)をそこに保存します。

```sh
cargo run --locked --release --features muse-server --bin hayase-server -- \
  --muse /path/to/Muse-Glimmer-1.5-30B-NVFP4
```

## クライアントの接続

OpenAI互換クライアントに次の接続先とモデル名を設定します。APIキーには起動前に生成した `HAYASE_API_KEY` の値を使います。

| モデル | 接続先 | モデル名 |
|---|---|---|
| DeepSeek V4.1 Flash 1214 | `http://127.0.0.1:8091/v1` | `hayase-deepseek-v4.1-flash-1214` |
| Mistral 5 Nano | `http://127.0.0.1:8091/v1` | `hayase-nemochonk-nano-95b-a7b` |
| Muse-Glimmer 1.5 30B | `http://127.0.0.1:8092/v1` | `Muse-Glimmer-1.5-30B-NVFP4` |

## ベンチマーク

| GPU・モデル | 入力処理の長さ | 入力処理 | 生成速度 | 平均KL |
|---|---:|---:|---:|---:|
| R9700・DeepSeek V4.1 Flash 1214 (UD-IQ2_XXS) | 32K | 1,027.50 tok/s | 34.40 tok/s | [0.0667 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| R9700・DeepSeek V4.1 Flash 1214 (UD-IQ1_S) | 32K | 1,151.43 tok/s | 44.68 tok/s | 0.1545 nats |
| R9700・DeepSeek V4.1 Flash 1214 (GSQ-1.75、通常配置) | 32K | 1,257.16 tok/s | 45.11 tok/s | 0.2104 nats |
| R9700・Mistral 5 Nano | 32K | 2,096.50 tok/s | 89.10 tok/s | 0.004552 nats[^nc-kl] |
| GB10・Mistral 5 Nano | 32K | 1,311.92 tok/s | 69.82 tok/s | — |
| GB10・Muse-Glimmer 1.5 30B (NVFP4) | 32K | 1,050.9 tok/s | 50.63 tok/s | 0.000523 nats |

各モデルと重みの組み合わせごとに、既定の推論設定で測定しました。入力処理では先頭部分を再利用せず、生成速度には最初のトークンが届くまでの時間を含めていません。KLはモデルごとに比較基準が異なります。

[^nc-kl]: R9700のMistral 5 Nanoでは、追加量子化の影響を測るため、追加量子化を無効にしたHayaseを基準に平均KLを求めました。合成入力4件を各64位置で評価し、全256位置のうち251位置で最上位のトークンが一致しました。DeepSeekとは基準と評価データが異なるため、KLの値は直接比較できません。

[モデル別の設定と測定条件](SETTINGS_ja.md)

## ライセンス

Hayase本体にはMITライセンスを適用します。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付しています。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
