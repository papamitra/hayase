# モデル別の設定と測定条件

[README](README_ja.md)

## サーバーの診断記録

起動前に `HAYASE_REQUEST_METRICS` に書き込み先のファイルパスを指定すると、サーバーはリクエストごとにJSONを1行追記する。親ディレクトリは事前に作成する。入力と出力の本文は記録しない。

`queue_ms` は処理開始までの待ち時間、`prepare_ms` は入力の準備にかかった時間を示す。DeepSeekでは `prefill_ms` は入力処理の開始から最初の生成トークンまで、`decode_ms` はそれ以降の時間を示す。中断時は計測できた範囲のみを記録する。`prompt_tokens` は入力全体のトークン数で、このうちKVキャッシュを再利用した数が `cached_tokens` となる。ストリーミングではHTTP 200を返した後でも中断することがあるため、`result` と `phase` も確認する。

## Mistral 5 Nanoの設定

サーバーでは既定でGraphと深さ2のMTPを使う。Graphを無効にするには `--no-graph`、MTPを無効にするには `--mtp 0` を指定する。

### R9700

gfx1201に対応した `hipcc` を使う。実行ファイルを直接起動する場合は、同じビルドの `libnc_hip.so` を実行ファイルと同じディレクトリに置く。起動時に一部の重みをメモリ上でQ4とQ8に変換する。元のファイルは変更しない。変換によって生成内容が変わることがある。[精度の設定](tools/expert-profile/README.md#fixed-matrices-on-r9700)を参照。

### GB10

GB10では、入力処理と生成を高速化するために、次の2つの機能が既定で有効になる。設定によって生成内容が変わることがある。個別に無効にするには、READMEの `hayase-server` を起動する前に、該当するコマンドを実行する。

| 既定の動作 | 無効にするコマンド |
|---|---|
| 入力処理では、Tensor Coreを使って一部の行列積をBF16で計算する。 | `export HAYASE_NC_TENSOR_PREFILL=0` |
| 生成時に一部の重みの低ビット版を使う。無効にすると低ビット版を保持する必要がなくなり、メモリ使用量が約2.1 GiB減る。 | `export HAYASE_NC_LOW_BIT_DECODE=0` |

長文入力でcuBLASLtを試すには、GB10の起動コマンドで `--features nc-server` を `--features nc-cublaslt` に変更する。CUDA 13のcuBLASLtが必要になる。1回に処理する入力が2,048トークンを超えると、一部のBF16行列積にcuBLASLtを使う。入力処理のTensor Coreを無効にした場合や、必要な計算手順をライブラリが提供しない場合は、従来の処理を使う。ライブラリのバージョンによって丸め誤差が変わることがある。

### 両機種共通のチャットAPI

Mistral 5 Nanoは `127.0.0.1:8091/v1` でモデル `hayase-nemochonk-nano-95b-a7b` を提供する。同時に処理できるリクエストは1件。入力と出力は合計262,144トークンまで。サーバーの稼働中は、別の会話でもシステム指示やツール定義、直近の入力のうち先頭から一致する部分を再利用できる。

ユーザーメッセージの `content` 配列に、Chat Completionsでは `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`、Responsesでは `{"type":"input_image","image_url":"data:image/png;base64,..."}` を入れる。ほかに `image/jpeg`、`image/webp`、`image/gif` を指定できる。アニメーションは最初のフレームだけを使う。外部URLは取得しない。会話履歴を含む1リクエストにつき最大16枚、本文は16 MiBまで。画像の合計はGB10で48,400トークン（3,025トークン×16枚）、R9700で8,192トークンまで。画像を含む場合は入力を毎回計算し直す。

拒否抑制を使う場合は、[編集ファイル（約1 MB）](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors)をダウンロードし、起動時に `--uncensor /path/to/abliteration_edit.safetensors` を追加する。

Mistral 5 NanoのチャットAPIは、既定でgreedyを使う。サンプリングを使うには、例えば `{"temperature":0.8,"top_p":0.95,"seed":42}` を指定する。`temperature: 0` は最大スコアの候補を選ぶ。温度の指定がなく、候補を絞るフィルターのみ指定した場合は温度1を使う。ほかに `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty` も指定できる。

## Muse-Glimmerの設定（GB10）

起動時にモデルの `assistant` サブディレクトリからDFlash-2を読み込む。このディレクトリがなければ本体だけで生成する。補助モデルを別の場所に置く場合は `HAYASE_MUSE_ASSISTANT` にそのパスを指定する。`off` を指定すると補助モデルを使わない。

OpenAI互換クライアントの接続先は `http://127.0.0.1:8092/v1`、モデル名は `Muse-Glimmer-1.5-30B-NVFP4`。APIキーには `HAYASE_API_KEY` の値を使う。入力と出力は合計262,144トークンまで。このうち画像には合計8,192トークンまで使える。チャットには公式の `chat_template.jinja` が必要。

[UnslothのQ8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)の `Muse-Glimmer-1.5-30B-Q8_0.gguf` を公式ディレクトリに置くと、テキストにはQ8_0を優先する。別の場所に置く場合は `HAYASE_MUSE_Q8_0` にパスを指定する。`off` にするとNVFP4に戻る。画像処理とトークナイザーは公式版を使う。APIのモデル名は `Muse-Glimmer-1.5-30B-Q8_0` になり、従来の名前でもリクエストを受け付ける。

既定はgreedy。サンプリング時は本体だけで生成する。チャットでは `tools` による関数呼び出しと、`image_url` に埋め込んだPNG・JPEGに対応する。思考の強度は `reasoning_effort` で `low`、`medium`、`high`、`xhigh`（既定）から選べる。

拒否抑制を使う場合は、[Muse-Glimmer専用の編集ファイル（約5.6 MB）](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated/resolve/main/abliteration-edit.npz)をダウンロードし、起動時に `--uncensor /path/to/abliteration-edit.npz` を追加する。既定は無効。

## DeepSeekの設定（R9700）

R9700のサーバーでは、配布時の先頭ファイル名からUD-IQ2_XXS、UD-IQ1_S、GSQ-1.75の設定と1214のモデル名を自動で選ぶ。設定ファイルを指定しない場合は、重みと同じディレクトリにある `tokenizer.json`、Q2K-Q4K版DSpark、GSQ用のEngramも検出する。DSparkは `extra` サブディレクトリも探す。パスを明示した場合はその指定を優先する。ファイル名を変えた場合は、設定とモデル名を明示する。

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

### DeepSeekのAPI

公式テンプレートを使う場合の指定方法を示す。サーバーとGPUライブラリは同じビルドのものを使う。

- Chat Completionsの `stop` には文字列または最大64件の配列を指定する。各文字列は1〜1024バイト。回答本文で一致すると、その直前までを返して生成を止める。推論欄とツール引数は対象外。使用量には停止の判定までに計算したトークンも含む。
- `logit_bias` にはトークンIDをキー、−100〜100の加算値を値とするオブジェクトを指定する。思考を無効にするには `"thinking":{"type":"disabled"}` を使う。`reasoning_effort` の `xhigh` は `max` と同じ強度になる。
- 関数を必ず呼ぶには `"tool_choice":"required"`、特定の関数を呼ぶには `"tool_choice":{"type":"function","function":{"name":"lookup"}}` を使う。Responsesでは `{"type":"function","name":"lookup"}` を指定する。強制時は思考を使わない。思考を明示的に有効にするとHTTP 400になる。`parallel_tool_calls` が `false` のときは最初の呼び出しだけを返す。
- Chat Completionsの `response_format` とResponsesの `text.format` で `json_object` と `json_schema` を指定できる。生成後に検証するため、ストリーミングでも本文は検証後にまとめて届く。検証に失敗するとエラーを返す。出力上限でJSONが途切れた場合は不完全な本文を渡さず、上限に達したことを通知する。
- `POST /v1/responses/input_tokens` にResponsesと同じ入力を送ると、生成せずにテンプレート適用後のトークン数を返す。入力がコンテキスト上限に達すると、生成要求にはHTTP 400と `context_length_exceeded` を返す。
- Responsesは会話履歴を保存しない。毎回履歴を送る。自動圧縮、複数候補の同時生成、トークンごとの対数確率の取得には対応していない。

### R9700のGSQ-1.75（Obsolete）

GSQ-1.75は保守と性能測定の対象から外した。以下に既存環境向けの手順を残す。

[ISTA-DASLabのGSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)（GSQ-1.75）は本体5ファイルと別配布のIQ4_NL Engramを同じディレクトリに置く。上のビルドと環境変数の設定を済ませ、次のコマンドで起動する。`--model` には先頭ファイル、`--ple`（設定では `paths.ple`）にはEngramを指定する。

```sh
GSQ=/path/to/gsq
./target/release/hayase-server --config auto \
  --model "$GSQ/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf" \
  --ple "$GSQ/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

UnslothのQ8_0版を使うには、`--dspark` に [`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf) のパスを指定する。固定行列はQ8_0、ルーターが選ぶexpertはMXFP4で、既定のQ2K-Q4K版より多くのメモリを使う。

`--dspark` には1214用のQ2K-Q4K版と `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` も指定できる。MXFP4版はメモリを多く使う。R9700で試す場合は `--vram-cache-mib 21824 --host-expert-cache-mib 100800 --dspark-host-cache-mib 6900` を追加すると、本体からドラフターへメモリを振り分けられる。

- `--config auto` は先頭ファイル名が上の例と同じ場合に `configs/r9700-gsq.toml` を選ぶ。ファイル名を変えた場合は `--config configs/r9700-gsq.toml` を指定する。通常配置ではDSparkの閾値は0.30で、検証時にRAM経路を上位5件に絞る。
- `configs/r9700-gsq-resident.toml` は本体の全expertをVRAMとRAMに常駐させる。各層の交換枠は最大32個。全expertが収まらず起動できない場合は `--resident-exchange-slots`（1〜384）の値を下げるか、`configs/r9700-gsq.toml` に切り替える。DSparkの閾値は0.30で、検証時にはRAM経路を上位4件に絞る。

両GSQ設定とも整数内積の幅を広げ、Attentionのスコア計算にWMMAを使う。512トークン以上の入力バッチでは各トークンの6経路のうち最大3経路を省略するため、生成内容が変わり得る。従来の `auto` と同じ設定で入力処理の各層の全6経路を使うには `--config configs/r9700.toml` を指定する。DSparkの検証時には経路を省略することがある。

## DeepSeek V4.1 Flash 1214 UD-IQ1_Sの設定（GB10）

GB10でDeepSeekを使う場合は、次のようにビルドして設定ファイルを指定する。モデル本体の先頭ファイル、公式の `tokenizer.json`、1214用のDSpark Q2K-Q4Kを用意する。

```sh
cargo build --locked --release --features cuda,deepseek-recipe --bin hayase-server
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_CHAT_BACKEND=recipe
export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
./target/release/hayase-server --config configs/gb10-ud-iq1-s.toml \
  --model /path/to/first-shard.gguf \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

この設定では `cache.resident_experts_only = true` と `cache.compact_cold_experts = true` を指定している。本体のexpertは全15,360件をメモリに置く。計算対象の各層でルーターが選んだ6件を元の係数で使う。ただし、低頻度のexpertではニューロンを8個単位で選び、そのexpertの1/8か1/4だけを残す。残りの寄与をゼロにするため、生成結果が変わることがある。GGUFファイルは変更しない。

起動時の空きメモリと[UD-IQ1_S専用の表](tools/expert-profile/README.md#gb10-placement-for-flash-1214-ud-iq1_s)から、圧縮するexpertを決める。この表は、公開データで集計したルーター係数の合計を使って作成した。本体の80%以上とDSparkの全件を元のまま保持できなければ起動を中止する。起動後は本体のGGUFファイルの先読みを抑える。Engramとトークン埋め込みは引き続きSSDから読み出す。

- `cache.compact_cold_experts = false` にすると、順位の高いexpertからメモリに置き、収まらないexpertは丸ごと省く。本体は各層で最低6件、全体の80%以上をメモリに置く必要がある。
- さらに `cache.resident_experts_only = false` にすると、起動後もexpertをSSDから読み出せる。この場合は `gpu.split_q6_attention = false` も指定すると、約2.4 GiBの重みの複製を避けられる。

`--expert-io-stats` を付けると、起動時の常駐数とニューロンを残した割合ごとの件数、入力処理と生成での読み出し量を標準エラーに出力する。本体のexpert、DSparkのexpert、Engram、トークン埋め込みの各値はGGUFへの要求量を表す。プロセス全体のストレージ読み出し量も別に表示する。

`nonresident_weight` を `route_weight` で割ると、本体が選んだ経路の係数のうち、メモリにないexpertの分が占める割合が分かる。`routed_rows` はトークンと層の組の数を表す。選んだexpertのうち先頭の1件がメモリになかった組を `first_nonresident_rows`、全件がなかった組を `all_nonresident_rows` に数える。生成時は投機検証の候補も含む。

## ベンチマークの測定条件

入力処理は先頭部分を再利用せずに測定した。生成速度には応答開始までの待ち時間を含めない。Muse-Glimmerの生成速度はDFlash-2を使った合成会話2回（各1,920トークン）の合計から算出した。

両機とも拒否抑制を無効にした。GB10ではgreedyで生成した。

### Mistral 5 Nano

GB10では、Mistral 5 Nanoの入力処理に既定でBF16を使い、生成時に一部の重みを低ビット化して使う。これらの機能の有無によって生成内容が変わることがある。

両機種とも公式の重みを使い、コンテキスト上限をサーバーと同じ262,144トークンに設定した。Graphと深さ2のMTPを使い、greedyで生成した。入力処理はウォームアップ後に32,768トークンの入力10件で測った。生成速度は6ターンの合成会話を2回（各1,920トークン）実行して測った。

R9700のMistral 5 Nanoでは、追加量子化の影響を測るため、追加量子化を無効にしたHayaseを基準に平均KLを求めた。合成入力4件を各64位置で評価し、全256位置のうち251位置で最上位のトークンが一致した。DeepSeekとは基準と評価データが異なるため、KLの値は直接比較できない。

### Muse-Glimmer

Muse-Glimmerの平均KLは、公式のNVFP4重みをBF16に展開したTransformers 5.17.0を基準に、短い合成入力4件の計512位置で全語彙を対象に測定した。DeepSeekとは基準も入力も異なるため、KLの値は直接比較できない。

### DeepSeek

R9700ではUD-IQ2_XXSに `configs/r9700.toml`、UD-IQ1_Sに `configs/r9700-ud-iq1-s.toml` を使った。どちらも内蔵のexpert頻度表 `builtin:hayase-1214` とLuceboxの1214用Q2K-Q4K版DSparkを使った。

入力処理はウォームアップ後に32,768トークンの入力10件で測った。生成速度は6ターンの合成会話を2回実行し、合計3,840トークンを生成時間の合計で割って求めた。2回目の前にサーバーを再起動した。平均KLは拒否抑制を無効にし、`adopt` の18問、計2,080位置で評価した。この値から長文の精度は判断できない。
