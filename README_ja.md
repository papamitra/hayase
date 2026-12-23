# Hayase

[English](README.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinux（x86_64・aarch64）向けの実験的なRust製推論エンジンである。

| GPU | 主な対象モデル | メモリ | ビルド |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB 統合メモリ | CUDA 13 |
| NVIDIA GB10 | [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · NVFP4 | 128 GB 統合メモリ | CUDA 13 + cuBLAS |

## ベンチマーク

| GPU・モデル | 入力処理の長さ | 入力処理 | 生成速度 | 平均KL |
|---|---:|---:|---:|---:|
| R9700・DeepSeek V4.1 Flash 1214 | 32K | 992 tok/s | 34.24 tok/s | [0.0723 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| GB10・Mistral 5 Nano | 32K | 608.3 tok/s | 45.26 tok/s | — |
| GB10・Muse-Glimmer 1.5 30B | 32K | 1,050.9 tok/s | 50.63 tok/s | 0.000523 nats |

**Mistral 5 Nanoでは、公式モデルの重みを追加で量子化せず、元の精度を維持する。**

入力処理は先頭部分を再利用せずに測定した。生成速度には応答開始までの待ち時間を含めない。Muse-Glimmerの生成速度はDFlash-2を使った合成会話2回（各1,920トークン）の合計から算出した。

Muse-Glimmerの平均KLは、公式のNVFP4重みをBF16に展開したTransformers 5.17.0を基準に、短い合成入力4件の計512位置で全語彙を対象に測定した。DeepSeekとは基準も入力も異なるため、KLの値は直接比較できない。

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

[公式のNVFP4モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)を用意する。ベンチマークと同じ設定で生成するには、[DFlash-2の補助モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)も別のディレクトリに置く。補助モデルを使わない場合は `HAYASE_MUSE_ASSISTANT` の行を省く。

```sh
cargo build --locked --release --features muse-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_MUSE_ASSISTANT=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
./target/release/hayase-server --muse /path/to/Muse-Glimmer-1.5-30B-NVFP4
```

OpenAI互換クライアントの接続先は `http://127.0.0.1:8092/v1`、モデル名は `Muse-Glimmer-1.5-30B-NVFP4`。APIキーには `HAYASE_API_KEY` の値を使う。入力と出力は合計262,144トークンまで。このうち画像には合計8,192トークンまで使える。チャットには公式の `chat_template.jinja` が必要。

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

[ISTA-DASLabのGSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) は本体5ファイルとEngramが別々に配布されている。5ファイルを同じディレクトリに置き、`--model` に先頭ファイルを指定する。上のコマンドに `--ple /path/to/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` を追加する。設定ファイルでは `paths.ple` で指定できる。Engramを含むモデルでは省略する。

`--dspark` には1214用のQ2K-Q4K版か、同じ配布元の `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` を指定できる。MXFP4版はメモリを多く使う。R9700で試す場合は `--vram-cache-mib 21824 --host-expert-cache-mib 100800 --dspark-host-cache-mib 6900` を追加すると、本体からドラフターへメモリを振り分けられる。

R9700でGSQ-RCO IQ1_Mを使う場合は、最初の分割ファイルを `--model`、別配布のEngram表を `--ple` で指定する。実験用の `--config configs/r9700-gsq.toml` は整数内積の幅を広げ、Attentionのスコア計算にWMMAを使う。512トークン以上の入力バッチでは各トークンの6経路のうち最大3経路を省略するため、生成内容が変わり得る。DSparkの検証とメモリ予算は通常設定と同じ。入力時に6経路を使うには `--config auto` に戻す。

HIPで本体の全expertをVRAMと匿名RAMキャッシュに常駐させるには `--config configs/r9700-gsq-resident.toml` を使う。各層のVRAMに最大32個の交換枠を確保する。`--resident-exchange-slots`（1〜384）で枠を増やすと必要なRAMも増える。全expertが収まらない場合は起動を中止するため、枠を減らすか `configs/r9700-gsq.toml` に戻す。配置の変更により生成内容が変わり得る。この設定はDSparkの閾値を0.30にし、検証時に残すRAM経路を上位4件に絞る。配置だけを変えて従来の検証設定を使うには `--dspark-confidence 0.35 --host-tail-keep 5` を追加する。

R9700の実験用設定を試すには、上の `--config auto` を `--config configs/r9700-sparse.toml` に置き換える。DSparkとRAM 128 GBを想定し、メモリ固定が無効のときは空きRAMから9 GiBを引いた範囲で最大105 GiBをexpertキャッシュに使う。512トークン以上の入力バッチでは各トークンの6経路のうち最大3経路を省略する。投機検証では同じexpertへの経路をまとめて評価し、残す重みの合計に下限を設ける。特に長い入力では生成内容が変わり得る。既定設定に戻すには `--config auto` を使う。

R9700の通常設定と実験用設定は、expertの初期配置とDSpark検証に `builtin:hayase-1214` を使う。どちらもFlash 1214 UD-IQ2_XXSで[公開コーパス40.5万トークン](tools/expert-profile/README.md)を処理した同じ集計から作成した。VRAMとRAMへの配置は全トークンの選択回数順。検証時の低頻度表には、6分野の選択率を均等に平均して0.25%未満のexpertを載せる。経路の省略によって生成内容が変わり得る。

両設定とも `--route-history` が有効。生成中にRAMから再読込できるexpertをVRAMから退避すると決まった場合、ClassLRUが最終利用時点と利用頻度からその中のどれを退避するか選ぶ。同じexpertの利用は検証窓ごとに最大1回と数え、本体が処理する128位置を半減期として減衰させる。入力処理とSSDからしか読めないexpertの退避規則は従来どおり。

この設定では `--dspark-cold-map none` で低頻度表だけを無効にできる。外部の表を使うには `--dspark-cold-map /path/to/map.json` を指定する。以前の配置に戻す `--expert-profile builtin:strata-ds` など、別の配置を指定すると低頻度表の自動選択も解除される。

R9700の通常設定でDSparkを使う場合、`--dspark-skip-lone-ssd` で生成中のSSD読み出しを減らせる。2〜5位置の検証で、ある層のSSD読み出しを必要とする経路が1件だけのとき、2位以下で係数が小さく、同じ位置に十分な係数和が残る場合にその経路を省く。生成結果が変わり得る。既定は無効で、実験用設定の適応検証とは併用できない。

Linuxによるexpertのページ移動で[GPUキューが停止する場合](https://github.com/papamitra/hayase/issues/1)は、CLIまたはサーバーの起動時に `HAYASE_PIN_HOST_EXPERTS=1` を試せる。`io_uring` を使い、1 GiB以上の匿名メモリ上のexpertキャッシュを固定する。既定は無効。固定したRAMはキャッシュの使用中にOSが回収できず、起動時間が延びる場合がある。

メモリ固定を指定した場合、実験用設定も含めて、空きRAMから最低16 GiBを差し引いてキャッシュ容量を決める。RAM 128 GBのR9700では、固定上限に余裕があってもキャッシュが大きすぎると起動時に停止した。容量が小さくなるとSSD読み出しが増えたり、経路の選択が変わったりする場合がある。固定してもGPUキューの退避を完全には防げない。

`RLIMIT_MEMLOCK` には本体とDSparkの両方のキャッシュが収まる上限が必要。R9700の既定設定とDSparkを使った試験では、検証プロセスの上限を112 GiBにした。上限は `ulimit -l`（BashではKiB単位）、実際の固定量は `/proc/PID/status` の `VmPin` で確認できる。固定に失敗したキャッシュは警告を出して従来のHIP登録または確保に戻る。ファイルを直接マップしたキャッシュは対象外。

DeepSeek Flash 1214で拒否抑制を使う場合は、起動時に同梱のベクトルを `--uncensor assets/abl/v41-1214-mrfakename.abl` で指定する。

`http://127.0.0.1:8091/health` で起動を確認できる。`/v1/models` と `/v1/chat/completions` には `HAYASE_API_KEY` をBearerトークンとして指定する。思考モードは既定で有効。

## ライセンス

Hayaseは、推論処理の設計と高速化にあたり、[Abyss](https://github.com/zephel01/Abyss) と [Strata-DS](https://github.com/Jackwwg83/Strata-DS) の実装を参考にしている。

Hayase本体にはMITライセンスを適用する。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付している。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
