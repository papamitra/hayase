# Hayase

[英語版](README.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinuxのamd64（x86_64）とaarch64を対象としたRust製の実験的なLLM推論エンジンです。

**現在のHayaseは、ほぼ DeepSeek V4.1 Flash 1017 の `UD-IQ2_XXS`（GGUF）専用です。** 開発と実機検証はこの構成を中心に行っており、他のモデルや量子化形式での動作は保証していません。

Hayaseは、推論処理の設計と高速化にあたり、[Abyss](https://github.com/zephel01/Abyss) と [Strata-DS](https://github.com/Jackwwg83/Strata-DS) の実装を参考にしています。

## 実機テスト環境

両機種で DeepSeek V4.1 Flash 1017（GGUF、`UD-IQ2_XXS`）を使い、合成入力と公開データで推論をテストしました。

| ハードウェア | OS | メモリ | ストレージ | バックエンド |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS（x86_64） | RAM 128 GB + VRAM 32 GB | NVMe SSD 2台 | HIP（`gfx1201`） |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS（aarch64） | 統合メモリ 128 GB | NVMe SSD 1台 | CUDA 13.0（`sm_121`） |

## プリセット別の速度とKL

Hayase 0.3.0で各設定を1回ずつ計測しました。速度の単位はtok/sです。平均KLには以前の計測値を参考として掲載しています。

| GPU | 設定 | PP4K | PP16K | Decode | 過去の平均KL (nat/token) ↓ |
|---|---|---:|---:|---:|---:|
| R9700 | [`r9700.toml`](configs/r9700.toml)（既定） | 322.64 | 403.83 | 42.23 | 0.3315 |
| R9700 | [`r9700-fast.toml`](configs/r9700-fast.toml) | 503.33 | 653.38 | 41.54 | 0.3761 |
| R9700 | [`r9700-direct.toml`](configs/r9700-direct.toml) | 236.54 | 253.74 | 16.11 | 0.2271 |
| GB10 | [`gb10.toml`](configs/gb10.toml)（既定） | 40.56 | 41.94 | 7.86 | 0.2341 |
| GB10 | [`gb10-fast.toml`](configs/gb10-fast.toml) | 128.57 | 132.40 | 22.67 | 0.3655 |

- **PP4K・PP16K**　合成の会話、HayaseのRustコード、合成の業務報告をそれぞれ4,096トークンと16,384トークンで処理しました。入力長ごとに3件の総入力トークン数を、最初の1トークンを計算するまでの合計時間で割りました。
- **Decode**　4Kの各入力に対してgreedyで最大256トークンを生成しました。最初の1トークンを除いた実際の生成数を、その生成にかかった合計時間で割りました。16Kでは最初の1トークンで終了します。
- **KL**　[brandonmusicの公開logits](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits/tree/68379d81e1d7c4fd7569b8499adc3ff7c7179362)（[DeepSeek公式重み](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170)で算出）を参照し、別の計測で各入力の続き128位置を公開トークン列に固定しました。全語彙で求めた KL(参照 ‖ Hayase) の512位置平均です。小さいほど参照分布に近く、タスクの正答率とは異なります。DSparkの候補検証はKL計測に含みません。

GB10の既定は6経路すべてを使い、DSparkとSSD上のexpertの省略を無効にしています。R9700の `r9700-direct.toml` はSSD上だけにある寄与率2%未満のexpertを省きます。

<details>
<summary>計測手順とデータの出典</summary>

リポジトリの0.3.0で、各設定を1プロセス、1ストリームで実行しました。モデルの読み込みと512トークンのウォームアップを計測から除き、4Kの3件、16Kの3件の順に処理します。SSDからの読み出し時間を含みます。どの設定でもDecodeの対象は765トークン（3件 × 255）です。

```sh
cargo build --locked --release --features hip,server --target-dir target --bins
python3 tools/speed_bench.py ./target/release/hayase "$tokenizer" \
  --config configs/r9700.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft"
```

GB10では `hip` を `cuda` に替え、`--expert-mirror` を外します。`--config` は表の設定に替え、`--dspark`（Q2K-Q4K）は `r9700.toml`、`r9700-fast.toml`、`gb10-fast.toml` だけに指定します。ABL1は無効です。各設定でプロセスを起動し直し、入力間でKVをリセットします。expertキャッシュは同一プロセス内で維持され、キャッシュの状態によって速度や近似結果が変わり得ます。

KLの計測では公開入力4件を各1,920トークンで区切りました。R9700の当時の `r9700-fast.toml` が現在の既定、当時の `r9700.toml` が現在のfastに対応します。 KL計測時のコミットはR9700が `541cee65beca6df58b402600f6077c7b53ae2530`、GB10が `f1c55e453b741447437b7c365addf512bf518eae` です。Python 3.11以降と参照データ用に約4.24 GBの空きが必要です。重み、expertプロファイル、SSD上の複製、ドラフトのパスを指定してください。

```sh
cargo build --locked --release --features hip,teacher-bench --target-dir target
python3 tools/teacher_bench.py --fetch target/teacher
./target/release/hayase --config configs/r9700.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft" \
  --max-tokens 128 --timing --teacher-dir target/teacher \
  >target/scores.jsonl 2>target/timing.jsonl
python3 tools/teacher_bench.py --summarize target/scores.jsonl target/timing.jsonl
```

共通の外部expertプロファイルのSHA-256は `2fe610def36128ecfb4e250d8d886b9586e86abcdf4c0b834f5bb3b148af72f5` です。公開logits（MIT）はスクリプトで取得し、SHA-256を検証します。元の入力データには各配布元の条件が適用されます。

[000 NVIDIA Agentic](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2), [076 Nebius SWE-agent](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), [248 NVIDIA Competitive Programming](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2), [296 NVIDIA Chat](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

</details>

## ビルド

Rust、Cargo、対象GPUの開発環境を用意し、リポジトリのルートで該当するコマンドを実行してください。

```sh
# R9700 with ROCm 10.1.0
cargo build --locked --release --features hip --target-dir target

# GB10 with CUDA 13
cargo build --locked --release --features cuda --target-dir target
```

HIP版ではAMD製CPUの待ち時間を短縮するため、`HSA_ENABLE_MWAITX=0` を既定にしています。消費電力が増える場合があります。ROCrの省電力動作に戻すには、起動時に `HSA_ENABLE_MWAITX=1` を指定してください。

## OpenAI互換のチャットAPI

任意機能の `server` を有効にすると、`hayase-server` をビルドできます。GB10では、モデルの先頭シャード、公式の `tokenizer.json`、expert配置表、DSparkの重みのパスをそれぞれ `first_shard`、`tokenizer`、`profile`、`draft` に設定します。テンプレートには同じモデルの信頼できるローカルファイルを指定してください。

```sh
cargo build --locked --release --features cuda,server --bin hayase-server --target-dir target
export HAYASE_CHAT_TEMPLATE=/path/to/chat_template.jinja
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --config configs/gb10-fast.toml \
  --model "$first_shard" --stream-json "$tokenizer" \
  --expert-profile "$profile" --dspark "$draft"
```

R9700では `hip,server` と `configs/r9700.toml` を選び、2台目のSSDを使う場合は `--expert-mirror` を追加します。既定の待受は `127.0.0.1:8091`、モデルIDは `hayase-deepseek-v4.1-flash-1017` です。`HAYASE_BIND` と `HAYASE_MODEL_ID` で変更できます。HTTPで通信するため、外部からの接続にはTLSを終端するプロキシなどを使ってください。

接続元を制限する場合は `HAYASE_ALLOWED_IPS` に許可するIPアドレスをカンマ区切りで指定します。制限はヘルスチェックにも適用します。未設定時はすべての接続元を受け付けます。systemdの `Type=notify` では、モデルの準備が整うまで起動完了を待ちます。ヘルスチェックは文脈長 `context` と、処理中または待機中の依頼があるかを示す `busy` を返します。

- 起動後は `GET /health` で確認できます。`GET /v1/models` と `POST /v1/chat/completions` には `Authorization: Bearer <HAYASE_API_KEYの値>` が必要です。
- 同時推論は1件で、最大2件が待機できます。待ち時間が30秒を超えるとHTTP 429を返します。生成はgreedy固定です。`max_tokens` または `max_completion_tokens` は起動設定と文脈の残りの範囲で適用します。`stream: true` でSSEを返し、切断時に処理を中断します。
- 思考モードは既定で有効です。`reasoning_effort` を省略するか、`null` または `"auto"` を指定すると、強度はチャットテンプレートの既定値になります。直接回答を得るには `"none"` または `chat_template_kwargs.enable_thinking: false` を指定します。
- 強度は `low`、`medium`、`high`、`max`（順に50、62、75、100）または1～100の整数で指定できます。思考は `reasoning_content`、回答は `content` に返します。関数ツールは `tool_choice` の `auto` と `none` に対応します。
- 同じプロセスのテキスト依頼では、別の会話でもトークン列が一致する先頭部分を再利用します。最初のユーザー発言より前のシステム指示やツール定義は128トークン単位で1組保持します。再利用数は `usage.prompt_tokens_details.cached_tokens` で確認できます。SSEでは `stream_options.include_usage` を有効にしてください。利用者間でキャッシュを共有したくない場合や詳細計測時には `--no-reuse-prefix` を指定します。
- 画像には外部のSVE1対応エンコーダーが必要です。`HAYASE_VISION_ENCODER` に実行ファイル、`HAYASE_MMPROJ` に投影重み、`HAYASE_VISION_MODEL` に同じモデルの先頭シャードを指定します。`image_url.url` はJPEG、PNG、WebPのBase64データURLに限ります。本文は24 MiBまで、画像は1枚10 MiBまで、最大16枚です。

## GPUのexpertキャッシュ

expertプロファイルを使うときは、従来の重みキャッシュ上限を `cache.placement_base_mib`（`--placement-base-mib`）、新しい上限を `cache.vram_mib`（`--vram-cache-mib`）に指定します。各層の従来の枠数と固定expertを維持し、枠に収まらない次のexpertを1バイトあたりの利用回数で比較します。追加枠はすべて入れ替え可能です。メモリの確保に失敗した場合は従来の上限で再試行し、必要に応じてさらに縮小します。

文脈長262,144のプリセットでは、FP16のKVキャッシュで節約した384 MiBを重みに回します。従来の上限に戻すにはGB10で `--vram-cache-mib 97100`、R9700で `--vram-cache-mib 24640` を指定します。`--placement-base-mib 0` を指定すると全容量で配置を計算し直します。確保した枠数は `--timing` の `routed_cache_slots` で確認できます。

## SSDからのexpert読み出しを減らす

Q8のexpertキャッシュを使う場合、`--disk-keep 3 --disk-skip-below 0.15` で上位3件と寄与率15%以上の経路を残せます。キャッシュにないexpertを使うすべての位置で、順位が4位以下かつ寄与率が15%未満のときだけ読み出しを省きます。共有expertとキャッシュにあるexpertはすべて計算し、残した経路の重みは変えません。

CUDAの既定では6件すべてを使います。HIPのQ8キャッシュ利用時は既定で `--tail-skip-w 0.02` が有効です。このしきい値は `--tail-skip-w 0` で無効にできます。`--disk-keep 2` だけを指定すると、未キャッシュの経路は上位2件だけを保護します。入力処理、デコード、投機候補の本体検証に適用する近似で、キャッシュの状態や処理の区切りによって出力が変わります。`--max-cold-share` とは併用できません。TOMLでは `[engine]` の `disk_keep` と `disk_skip_below` を使います。`--timing` の `skipped_disk_routes` は不採用の検証位置も含む省略経路数です。

両方の設定を指定すると、単一トークンの処理と投機候補の検証では `--ssd-tail-keep` と任意の `--ssd-skip-coverage-pct` を優先します。複数トークンの入力処理には引き続き `--disk-keep` と `--disk-skip-below` を使います。

`configs/gb10-fast.toml` でDSparkを使う近似デコードを選べます。モデル、expertの配置表、ドラフト重みのパスを別途指定してください。デコードと投機検証ではキャッシュにある経路をすべて残します。各位置で6経路の重み合計のうちキャッシュが15%以上を占める場合、その位置ではSSDだけにある経路をすべて省きます。15%未満なら、検証区間のいずれかの位置で1位になったexpertも残します。共有expertは常に計算します。省略する重みが15%を超えることがあります。

入力処理を速めるには `configs/gb10-prefill.toml` を選べます。複数トークンの入力バッチではキャッシュにある経路をすべて残します。SSD上のexpertは、いずれかの位置で上位2件に入るか、経路の重みの合計に占める割合が20%以上なら読み込みます。この近似で生成結果が変わることがあります。デコードと投機検証の経路選択は `gb10-fast.toml` と同じです。以前の4経路版は `--config configs/gb10-fast.toml --prefill-experts 4` で再現できます。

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
