# Hayase

[English](README.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinux（x86_64・aarch64）向けの実験的なRust製推論エンジンである。

| GPU | 主な対象モデル | メモリ | ビルド |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) / UD-IQ1_S / [GSQ-1.75](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| Radeon AI PRO R9700 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB 統合メモリ | CUDA 13 |
| NVIDIA GB10 | [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · NVFP4 / Q8_0 | 128 GB 統合メモリ | CUDA 13 + cuBLAS |

## ベンチマーク

| GPU・モデル | 入力処理の長さ | 入力処理 | 生成速度 | 平均KL |
|---|---:|---:|---:|---:|
| R9700・DeepSeek V4.1 Flash 1214 (UD-IQ2_XXS) | 32K | 1,027.50 tok/s | 34.40 tok/s | [0.0667 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| R9700・DeepSeek V4.1 Flash 1214 (UD-IQ1_S) | 32K | 1,151.43 tok/s | 44.68 tok/s | 0.1545 nats |
| R9700・DeepSeek V4.1 Flash 1214 (GSQ-1.75、通常配置) | 32K | 1,257.16 tok/s | 45.11 tok/s | 0.2104 nats |
| R9700・Mistral 5 Nano | 32K | 2,114.54 tok/s | 92.80 tok/s | 0.004552 nats[^nc-kl] |
| GB10・Mistral 5 Nano | 32K | 1,286.7 tok/s | 69.98 tok/s | — |
| GB10・Muse-Glimmer 1.5 30B (NVFP4) | 32K | 1,050.9 tok/s | 50.63 tok/s | 0.000523 nats |

[^nc-kl]: R9700のMistral 5 Nanoでは、追加量子化の影響を測るため、追加量子化を無効にしたHayaseを基準に平均KLを求めた。合成入力4件を各64位置で評価し、全256位置のうち251位置で最上位のトークンが一致した。DeepSeekとは基準と評価データが異なるため、KLの値は直接比較できない。

GB10では、Mistral 5 Nanoの入力処理に既定でBF16を使い、生成時に一部の重みを低ビット化して使う。これらの機能の有無によって生成内容が変わることがある。

R9700のMistral 5 Nanoは公式の重みを使い、HIP Graphと深さ2のMTPを有効にしてgreedyで生成した。入力処理はコンテキスト上限を32Kに設定し、32,768トークンの入力10件で測った。生成速度はコンテキスト上限を9,216トークンに設定し、6ターンの合成会話を2回（各1,920トークン）実行して測った。コンテキスト上限を大きくすると、VRAMに置けるexpertが減る。

入力処理は先頭部分を再利用せずに測定した。生成速度には応答開始までの待ち時間を含めない。Muse-Glimmerの生成速度はDFlash-2を使った合成会話2回（各1,920トークン）の合計から算出した。

Muse-Glimmerの平均KLは、公式のNVFP4重みをBF16に展開したTransformers 5.17.0を基準に、短い合成入力4件の計512位置で全語彙を対象に測定した。DeepSeekとは基準も入力も異なるため、KLの値は直接比較できない。

R9700のDeepSeekでは3種類の重みすべてで内蔵のexpert頻度表 `builtin:hayase-1214` と1214用のQ2K-Q4K版DSparkを使った。UD-IQ2_XXSには `configs/r9700.toml`、GSQ-1.75の通常配置には `configs/r9700-gsq.toml` を指定した。UD-IQ1_Sは、現行の `configs/r9700-ud-iq1-s.toml` と同じ設定で採用前の試作版を測定した。平均KLはそれぞれ `adopt` の18問、計2,080位置で評価した。

両機とも拒否抑制を無効にした。GB10ではgreedyで生成した。

## Mistral 5 Nanoを起動

公式の重みと `tekken.json` を同じディレクトリに置く。

### R9700

```sh
export HAYASE_API_KEY="$(openssl rand -hex 32)"
cargo run --locked --release --features nc-hip-server --bin hayase-server -- --nc /path/to/model --graph --mtp 2
```

gfx1201に対応した `hipcc` を使う。実行ファイルを直接起動する場合は、同じビルドの `libnc_hip.so` を実行ファイルと同じディレクトリに置く。起動時に一部の重みをメモリ上でQ4とQ8に変換する。元のファイルは変更しない。変換によって生成内容が変わることがある。[精度の設定](tools/expert-profile/README.md#fixed-matrices-on-r9700)を参照。

### GB10

```sh
cargo build --locked --release --features nc-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --nc /path/to/model --graph --mtp 2
```

GB10では、入力処理と生成を高速化するために、次の2つの機能が既定で有効になる。設定によって生成内容が変わることがある。個別に無効にするには、上の例の `hayase-server` を起動する前に、該当するコマンドを実行する。

| 既定の動作 | 無効にするコマンド |
|---|---|
| 入力処理では、Tensor Coreを使って一部の行列積をBF16で計算する。 | `export HAYASE_NC_TENSOR_PREFILL=0` |
| 生成時に一部の重みの低ビット版を使う。無効にすると低ビット版を保持する必要がなくなり、メモリ使用量が約2.1 GiB減る。 | `export HAYASE_NC_LOW_BIT_DECODE=0` |

### 両機種共通のチャットAPI

Mistral 5 Nanoは `127.0.0.1:8091/v1` でモデル `hayase-nemochonk-nano-95b-a7b` を提供する。テキスト専用で、同時に処理できるリクエストは1件。入力と出力は合計262,144トークンまで。サーバーの稼働中は、別の会話でもシステム指示やツール定義、直近の入力のうち先頭から一致する部分を再利用できる。

拒否抑制を使う場合は、[編集ファイル（約1 MB）](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors)をダウンロードし、起動時に `--uncensor /path/to/abliteration_edit.safetensors` を追加する。

Mistral 5 NanoのチャットAPIは、既定でgreedyを使う。サンプリングを使うには、例えば `{"temperature":0.8,"top_p":0.95,"seed":42}` を指定する。`temperature: 0` は最大スコアの候補を選ぶ。温度の指定がなく、候補を絞るフィルターのみ指定した場合は温度1を使う。ほかに `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty` も指定できる。

## GB10でMuse-Glimmerを起動

[公式のNVFP4モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)を用意する。ベンチマークと同じ設定で生成するには、[DFlash-2の補助モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)も別のディレクトリに置く。補助モデルを使わない場合は `HAYASE_MUSE_ASSISTANT` の行を省く。

```sh
cargo build --locked --release --features muse-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_MUSE_ASSISTANT=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
./target/release/hayase-server --muse /path/to/Muse-Glimmer-1.5-30B-NVFP4
```

OpenAI互換クライアントの接続先は `http://127.0.0.1:8092/v1`、モデル名は `Muse-Glimmer-1.5-30B-NVFP4`。APIキーには `HAYASE_API_KEY` の値を使う。入力と出力は合計262,144トークンまで。このうち画像には合計8,192トークンまで使える。チャットには公式の `chat_template.jinja` が必要。

[UnslothのQ8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)の `Muse-Glimmer-1.5-30B-Q8_0.gguf` を公式ディレクトリに置くと、テキストにはQ8_0を優先する。別の場所に置く場合は `HAYASE_MUSE_Q8_0` にパスを指定する。`off` にするとNVFP4に戻る。画像処理とトークナイザーは公式版を使う。APIのモデル名は `Muse-Glimmer-1.5-30B-Q8_0` になり、従来の名前でもリクエストを受け付ける。

既定はgreedy。サンプリング時は本体だけで生成する。チャットでは `tools` による関数呼び出しと、`image_url` に埋め込んだPNG・JPEGに対応する。思考の強度は `reasoning_effort` で `low`、`medium`、`high`、`xhigh`（既定）から選べる。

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

UD-IQ1_Sでは、上のコマンドの `--model` に `DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` のパスを指定する。`--config auto` が全expertをVRAMとRAMに配置する `configs/r9700-ud-iq1-s.toml` を選ぶ。メモリが足りない場合は `--config configs/r9700.toml` に切り替える。

### R9700でGSQ-1.75を使う

[ISTA-DASLabのGSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)（GSQ-1.75）は本体5ファイルと別配布のIQ4_NL Engramを同じディレクトリに置く。上のビルドと環境変数の設定を済ませ、次のコマンドで起動する。`--model` には先頭ファイル、`--ple`（設定では `paths.ple`）にはEngramを指定する。

```sh
GSQ=/path/to/gsq
./target/release/hayase-server --config auto \
  --model "$GSQ/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf" \
  --ple "$GSQ/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

`--dspark` には1214用のQ2K-Q4K版か、同じ配布元の `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` を指定できる。MXFP4版はメモリを多く使う。R9700で試す場合は `--vram-cache-mib 21824 --host-expert-cache-mib 100800 --dspark-host-cache-mib 6900` を追加すると、本体からドラフターへメモリを振り分けられる。

冒頭のGSQのベンチマークではUnslothの1214用Q2K-Q4K DSparkを使った。入力処理の速度は32Kトークンの入力10件で測った。生成速度の測定には6ターンの合成会話を使った。途中でサーバーを再起動して計2回測定し、各回で1,920トークンを生成した。平均KLは `adopt` の18問、計2,080位置で評価した。この値から長文の精度は判断できない。

- `--config auto` は先頭ファイル名が上の例と同じ場合に `configs/r9700-gsq.toml` を選ぶ。ファイル名を変えた場合は `--config configs/r9700-gsq.toml` を指定する。通常配置ではDSparkの閾値は0.30で、検証時にRAM経路を上位5件に絞る。
- `configs/r9700-gsq-resident.toml` は本体の全expertをVRAMとRAMに常駐させる。各層の交換枠は最大32個。全expertが収まらず起動できない場合は `--resident-exchange-slots`（1〜384）の値を下げるか、`configs/r9700-gsq.toml` に切り替える。DSparkの閾値は0.30で、検証時にはRAM経路を上位4件に絞る。

両GSQ設定とも整数内積の幅を広げ、Attentionのスコア計算にWMMAを使う。512トークン以上の入力バッチでは各トークンの6経路のうち最大3経路を省略するため、生成内容が変わり得る。従来の `auto` と同じ設定で入力処理の各層の全6経路を使うには `--config configs/r9700.toml` を指定する。DSparkの検証時には経路を省略することがある。

## ライセンス

Hayase本体にはMITライセンスを適用する。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付している。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
