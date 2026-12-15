# Hayase

[英語版](README.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinuxのamd64（x86_64）とaarch64を対象としたRust製の実験的なLLM推論エンジンです。

**現在のHayaseは、ほぼ DeepSeek V4.1 Flash 1017 の [`UD-IQ2_XXS`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ2_XXS)（GGUF）専用です。** 開発と実機検証はこの構成を中心に行っており、他のモデルや量子化形式での動作は保証していません。

Hayaseは、推論処理の設計と高速化にあたり、[Abyss](https://github.com/zephel01/Abyss) と [Strata-DS](https://github.com/Jackwwg83/Strata-DS) の実装を参考にしています。

## 実機テスト環境

両機種で DeepSeek V4.1 Flash 1017（GGUF、`UD-IQ2_XXS`）を使い、合成入力と公開データで推論をテストしました。

| ハードウェア | OS | メモリ | ストレージ | バックエンド |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS（x86_64） | RAM 128 GB + VRAM 32 GB | NVMe SSD 2台 | HIP（`gfx1201`） |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS（aarch64） | 統合メモリ 128 GB | NVMe SSD 1台 | CUDA 13.0（`sm_121`） |

## プリセット別の速度とKL

速度の単位はtok/sです。表のR9700のbalancedはどちらも旧設定の8192幅です。0.3.1の既定とclassicは各1回計測しました。ほかの行は0.3.0の速度と過去のKLです。— は未計測です。

| GPU | 設定 | PP4K | PP16K | Decode | 平均KL (nat/token) ↓ |
|---|---|---:|---:|---:|---:|
| R9700 | balanced（8K幅、履歴あり） | 458.57 | — | 35.36 | 0.2635 |
| R9700 | balanced、8K幅、`--no-route-history`（0.3.1の既定） | 453.32 | — | 35.87 | 0.2720 |
| R9700 | [`r9700-classic.toml`](configs/r9700-classic.toml)（0.3.0の既定） | 324.96 | — | 42.33 | 0.3315 |
| R9700 | [`r9700-fast.toml`](configs/r9700-fast.toml) | 503.33 | 653.38 | 41.54 | 0.3761 |
| R9700 | [`r9700-direct.toml`](configs/r9700-direct.toml) | 236.54 | 253.74 | 16.11 | 0.2271 |
| GB10 | [`gb10.toml`](configs/gb10.toml)（既定） | 40.56 | 41.94 | 7.86 | 0.2341 |
| GB10 | [`gb10-fast.toml`](configs/gb10-fast.toml) | 128.57 | 132.40 | 22.67 | 0.3655 |

R9700の既定はlong（`auto`、[`r9700.toml`](configs/r9700.toml)、[`r9700-long.toml`](configs/r9700-long.toml)）です。長文の中間区間で再構築できる上層計算を省き、計算する層はWMMAで6経路を維持します。従来の設定は `--config configs/r9700-balanced.toml` で選べます。表のbalancedの数値はlongには適用されません。

longとbalancedは入力を最大16,384トークンずつ処理し、重みキャッシュに22,080 MiBのVRAMを割り当てます。balancedで従来の幅と容量に戻すには `--prefill-chunk 8192 --vram-cache-mib 24640` を指定します。

別途、R9700でABL1とDSparkを有効にし、16K入力3件をKV再利用なしで各256トークン生成する試験を2回行いました。新設定でPP16Kは559.38から624.24 tok/sに上がり、平均初トークン時間は29.29秒から26.25秒に短縮しました。生成中のSSD読み出しは3件合計で11.09から12.70 GiBに増えました。

- **PP4K・PP16K**　合成の会話、HayaseのRustコード、合成の業務報告をそれぞれ4,096トークンと16,384トークンで処理しました。入力長ごとに3件の総入力トークン数を、最初の1トークンを計算するまでの合計時間で割りました。
- **Decode**　4Kの各入力に対してgreedyで最大256トークンを生成しました。最初の1トークンを除いた実際の生成数を、その生成にかかった合計時間で割りました。16Kでは最初の1トークンで終了します。
- **KL**　[brandonmusicの公開logits](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits/tree/68379d81e1d7c4fd7569b8499adc3ff7c7179362)（[DeepSeek公式重み](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170)で算出）を参照し、別の計測で各入力の続き128位置を公開トークン列に固定しました。全語彙で求めた KL(参照 ‖ Hayase) の512位置平均です。小さいほど参照分布に近く、タスクの正答率とは異なります。DSparkの候補検証はKL計測に含みません。

GB10の既定は6経路すべてを使い、DSparkとSSD上のexpertの省略を無効にしています。R9700の `r9700-direct.toml` はSSD上だけにある寄与率2%未満のexpertを省きます。

<details>
<summary>計測手順とデータの出典</summary>

各設定を1プロセス、1ストリームで計測しました。モデル読み込みと512トークンのウォームアップを除き、SSD読み出しを含みます。4K入力3件のDecodeは計765トークンです。R9700の8192幅の履歴ありのbalancedは eaf89a3 の `r9700.toml` に `--route-history` を追加した条件で、速度は2回目の値です。0.3.1の既定とclassicは 58070a6 で4Kまで測定し、ほかの行は0.3.0で続けて16K入力3件も測定しました。

```sh
cargo build --locked --release --features hip,server --target-dir target --bins
python3 tools/speed_bench.py ./target/release/hayase "$tokenizer" \
  --config configs/r9700-balanced.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft"
```

GB10では `hip` を `cuda` に替え、`--expert-mirror` を外します。`--config` は表の設定に替え、`--dspark`（Q2K-Q4K）は `r9700-balanced.toml`, `r9700-classic.toml`、`r9700-fast.toml`、`gb10-fast.toml` だけに指定します。ABL1は無効です。各設定でプロセスを起動し直し、入力間でKVをリセットします。expertキャッシュは同一プロセス内で維持され、キャッシュの状態によって速度や近似結果が変わり得ます。

KLは公開入力4件の各1,920トークンを使いました。58070a6 で0.3.1の既定を再現するには当時の `r9700.toml` に `--host-tail-keep 4 --wmma-dense --wmma-experts` を追加します。classicは当時の既定です。ほかのR9700のKLは 541cee6（現在のfastは当時の `r9700.toml`）、GB10は f1c55e4 で測定しました。Python 3.11以降と参照データ用に約4.24 GBの空きが必要です。重み、expertプロファイル、SSD上の複製、ドラフトのパスを指定してください。

```sh
cargo build --locked --release --features hip,teacher-bench --target-dir target
python3 tools/teacher_bench.py --fetch target/teacher
./target/release/hayase --config configs/r9700-balanced.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft" \
  --max-tokens 128 --timing --teacher-dir target/teacher \
  >target/scores.jsonl 2>target/timing.jsonl
python3 tools/teacher_bench.py --summarize target/scores.jsonl target/timing.jsonl
```

共通の外部expertプロファイルのSHA-256は `2fe610def36128ecfb4e250d8d886b9586e86abcdf4c0b834f5bb3b148af72f5` です。公開logits（MIT）はスクリプトで取得し、SHA-256を検証します。元の入力データには各配布元の条件が適用されます。

[000 NVIDIA Agentic](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2), [076 Nebius SWE-agent](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), [248 NVIDIA Competitive Programming](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2), [296 NVIDIA Chat](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

</details>

## ビルド

Rust、Cargo、対象GPUの開発環境を用意し、リポジトリのルートで該当するコマンドを実行してください。 GPUビルドにはROCmのhipCUBまたはCUDAのCUBヘッダーが必要です。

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

DeepSeek V4.1のプロンプトを公式の [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) で組み立てるには、`cuda,deepseek-recipe` または `hip,deepseek-recipe` でビルドし、`HAYASE_CHAT_BACKEND=recipe` を設定します。Jinjaファイルは不要です。バックエンド未指定時は `HAYASE_CHAT_TEMPLATE` があれば従来のJinjaを使い、なければ組み込みのRecipeを使います。Recipeでは本文中の特殊トークンと同じ文字列を通常の文字として扱うため、入力ID列が変わる場合があります。推論と出力の解析は引き続きHayaseが行います。

R9700では `hip,server` と `configs/r9700.toml` を選び、2台目のSSDを使う場合は `--expert-mirror` を追加します。既定の待受は `127.0.0.1:8091`、モデルIDは `hayase-deepseek-v4.1-flash-1017` です。`HAYASE_BIND` と `HAYASE_MODEL_ID` で変更できます。HTTPで通信するため、外部からの接続にはTLSを終端するプロキシなどを使ってください。

切り替え前のモデルIDを1つだけチャット要求で受け付けるには `HAYASE_MODEL_ALIAS` を指定します。応答と `/v1/models` には稼働中のIDだけを表示します。

接続元を制限する場合は `HAYASE_ALLOWED_IPS` に許可するIPアドレスをカンマ区切りで指定します。制限はヘルスチェックにも適用します。未設定時はすべての接続元を受け付けます。systemdの `Type=notify` では、モデルの準備が整うまで起動完了を待ちます。ヘルスチェックは文脈長 `context` と、処理中または待機中の依頼があるかを示す `busy` を返します。

- 起動後は `GET /health` で確認できます。`GET /v1/models` と `POST /v1/chat/completions` には `Authorization: Bearer <HAYASE_API_KEYの値>` が必要です。
- 同時推論は1件で、最大2件が待機できます。待ち時間が30秒を超えるとHTTP 429を返します。`max_tokens` または `max_completion_tokens` は起動設定と文脈の残りの範囲で適用します。`stream: true` でSSEを返し、切断時に処理を中断します。
- 思考モードは既定で有効です。`reasoning_effort` を省略するか、`null` または `"auto"` を指定すると、強度はチャットテンプレートの既定値になります。直接回答を得るには `"none"` または `chat_template_kwargs.enable_thinking: false` を指定します。
- 強度は `low`、`medium`、`high`、`max`（順に50、62、75、100）または1～100の整数で指定できます。思考は `reasoning_content`、回答は `content` に返します。関数ツールは `tool_choice` の `auto` と `none` に対応します。
- 同じプロセスのテキスト依頼では、別の会話でもトークン列が一致する先頭部分を再利用します。最初のユーザー発言より前のシステム指示やツール定義は128トークン単位で1組保持します。再利用数は `usage.prompt_tokens_details.cached_tokens` で確認できます。SSEでは `stream_options.include_usage` を有効にしてください。利用者間でキャッシュを共有したくない場合や詳細計測時には `--no-reuse-prefix` を指定します。
- 画像には外部のSVE1対応エンコーダーが必要です。`HAYASE_VISION_ENCODER` に実行ファイル、`HAYASE_MMPROJ` に投影重み、`HAYASE_VISION_MODEL` に同じモデルの先頭シャードを指定します。`image_url.url` はJPEG、PNG、WebPのBase64データURLに限ります。本文は24 MiBまで、画像は1枚10 MiBまで、最大16枚です。

### サンプリング

サーバーの既定は `HAYASE_SAMPLING_MODE` で変更できます。リクエストのトップレベルに `"sampling_mode": "custom"` などを指定すると、そのリクエストだけ切り替わります。CLIとベンチマークはgreedyのままです。

| モード | トークンの選び方 |
|---|---|
| `custom`（API既定） | Thinking中もクライアントの指定を優先します。温度とtop_pの省略時はRecipeの既定値を使います。V4.1 Flashではどちらも1.0で、Jinjaでも同じです。 |
| `recipe` | Recipeバックエンド専用。Thinking中の温度は1.0で、top_pの下限は0.95です。Thinking無効時は温度の指定を使い、top_pは1.0です。custom専用項目は無視します。 |
| `greedy` | サンプリング指定を無視して最大スコアのトークンを選びます。従来の動作です。 |

SillyTavernなどから送る設定例

```json
{"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.02, "seed": 42}
```

- `temperature` は0～2、`top_p` は0より大きく1以下です。customの温度0はペナルティ適用後の最大値を選びます。`seed` は0～2⁶³−1の整数です。省略時とcustomの−1では毎回乱数を初期化します。固定seedでも近似計算やキャッシュ状態で出力は変わり得ます。
- customでは入力と生成に出現したトークンに `repetition_penalty`（0.01～100、既定1）を適用します。生成中の出現回数に応じて `frequency_penalty`、一度でも出現した場合は `presence_penalty`（各−2～2、既定0）を引きます。履歴はリクエストごとに初期化します。
- GPUで上位 `top_k` 件（0、−1で無効）、最大確率に対する比率 `min_p`（0～1）、累積確率 `top_p` の順に絞って抽選します。top_kとmin_pはcustom専用で、既定は0です。DSparkの候補は本体の抽選結果と一致する間だけ採用します。設定によって採択率や生成速度が下がることがあります。

## SSDからのexpert読み出しを減らす

Q8のexpertキャッシュを使う場合、`--disk-keep 3 --disk-skip-below 0.15` で上位3件と寄与率15%以上の経路を残せます。キャッシュにないexpertを使うすべての位置で、順位が4位以下かつ寄与率が15%未満のときだけ読み出しを省きます。共有expertとキャッシュにあるexpertはすべて計算し、残した経路の重みは変えません。

CUDAの既定では6件すべてを使います。HIPのQ8キャッシュ利用時は既定で `--tail-skip-w 0.02` が有効です。このしきい値は `--tail-skip-w 0` で無効にできます。`--disk-keep 2` だけを指定すると、未キャッシュの経路は上位2件だけを保護します。入力処理、デコード、投機候補の本体検証に適用する近似で、キャッシュの状態や処理の区切りによって出力が変わります。`--max-cold-share` とは併用できません。TOMLでは `[engine]` の `disk_keep` と `disk_skip_below` を使います。`--timing` の `skipped_disk_routes` は不採用の検証位置も含む省略経路数です。

両方の設定を指定すると、単一トークンの処理と投機候補の検証では `--ssd-tail-keep` と任意の `--ssd-skip-coverage-pct` を優先します。複数トークンの入力処理には引き続き `--disk-keep` と `--disk-skip-below` を使います。

`configs/gb10-fast.toml` でDSparkを使う近似デコードを選べます。モデル、expertの配置表、ドラフト重みのパスを別途指定してください。デコードと投機検証ではキャッシュにある経路をすべて残します。各位置で6経路の重み合計のうちキャッシュが15%以上を占める場合、その位置ではSSDだけにある経路をすべて省きます。15%未満なら、検証区間のいずれかの位置で1位になったexpertも残します。共有expertは常に計算します。省略する重みが15%を超えることがあります。

入力処理を速めるには `configs/gb10-prefill.toml` を選べます。複数トークンの入力バッチではキャッシュにある経路をすべて残します。SSD上のexpertは、いずれかの位置で上位2件に入るか、経路の重みの合計に占める割合が20%以上なら読み込みます。この近似で生成結果が変わることがあります。デコードと投機検証の経路選択は `gb10-fast.toml` と同じです。以前の4経路版は `--config configs/gb10-fast.toml --prefill-experts 4` で再現できます。

## expertキャッシュと実験用の推論設定

R9700の長文向けには、balancedと同じモデル・プロファイル・ドラフトのパスで `--config configs/r9700-long.toml` を指定します。区間の境界を動かさずに `--skip-interior` を有効にします。1区間に収まる入力にはこの省略は効きません。デコードと投機検証では、利用対象のVRAM・RAM上のexpertが経路の重みの60%以上を占める位置では、SSD上だけにあるexpertをすべて省けます。60%未満では上位2位までが読み出し対象です。一括検証では複数の位置でexpertを共有する場合があります。

R9700のbalancedとlongが履歴キャッシュを既定で使います。`--no-route-history` またはTOMLの `[cache]` で `route_history = false` を指定すると0.3.1の置換方式に戻せます。以下のほかの項目はlongの `--skip-interior` を除き全プリセットで無効です。キャッシュに応じて経路を省く設定や一括検証では、キャッシュの内容や処理単位によって出力が変わることがあります。

| CLI | TOMLキー | 動作 |
| --- | --- | --- |
| `--skip-interior` | `engine.skip_interior` | `--prompt-skip` と併用します。長文の途中で条件を満たす区間を第20層のKVと索引キーの保存までで打ち切ります。システム指示は全層を保存します。編集時は次の区間で上層を再構築できる場合だけ途中の保存地点を再利用します。そこから先の入力が短いと、より前から処理し直すことがあります。キャッシュに残るexpertが変わり、近似デコードの出力が変わる場合があります。 |
| `--rebuild-upper-cache` | `engine.rebuild_upper_cache` | `--prompt-skip` が必要です。後続のテキスト区間で上層KVを作り直す際、第20層以降の入れ替え可能なexpertと経路履歴をクリアします。固定重みは残ります。`--skip-interior` の有無を比較する際は両方で有効にします。SSD読み出しが増え、近似デコードの結果が変わることがあります。既定は無効です。 |
| `--layer-lookahead` | `io.layer_lookahead` | expertプロファイルと直近の入力から必要な重みを予測し、Attention前に読み出します。GPU残差処理が必要です。HIPはio_uringとexpert先読みを有効にして入力幅2,048以上、CUDAはio_uringを無効にして並列直接読み出しと入力幅512以上を使います。予測が外れるとI/Oが増えます。 |
| `--route-history` | `cache.route_history` | 直近のルーティング重みでexpertキャッシュの置換対象を選びます。履歴はエンジン終了まで保持します。 |
| `--cost-draft` | `speculative.cost_draft` | 確定トークンあたりの実測時間でDSparkの候補数上限をリクエストごとに調整します。ドラフト重みが必要です。 |
| `--wide-iq-gate` | `gpu.wide_iq_gate` | R9700で `--wmma-experts` と併用すると、IQ2_XXSとIQ1_Sのgate/upを融合する129位置以上の処理にWMMAを使います。丸め順が変わり、生成結果が変わる場合があります。 |
| `--iq-reuse` | `gpu.iq_reuse` | HIPで少数行を処理するときに量子化重みを再利用します。 |
| `--cluster-index` | `engine.cluster_index` | HIPで24,576位置、CUDAで16,384位置を超えると上位層のAttentionの候補を2,048ブロックから1,024に絞る近似です。 |
| `--adaptive-iq-mib 512` | `cache.adaptive_iq_mib` | SSD上の一部のIQ expertについて符号・スケールと作業領域のRAM予算をMiBで指定します。expertプロファイルと匿名一時ファイル（`O_TMPFILE`）を作れる`TMPDIR`が必要です。補正データ用に予算の2倍までの空きを確保してください。寄与の低い経路では絶対値を近似します。 |

`--timing`の`predicted_expert_reads`は外れも含む予測先読みの発行件数です。`prefill_expert_wait_ns`と`decode_expert_wait_ns`はHIPの先読みまたはCUDAの直接読み出しでCPUが待った時間です。IQ補正など他のI/Oは含みません。`iq_base_uses`、`iq_upgrades`、`iq_refinement_bytes`はリクエストごとの近似読み込み回数、完全読み込み回数、補正の論理バイト数、`draft_width_counts`は候補上限別のDSpark計測回数です。

## 拒否抑制を使う

[UD-IQ2_XXSの分割ファイル](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ2_XXS)を6個すべて同じディレクトリに保存してください。`first_shard` にDeepSeek V4.1 Flash 1017の最初のGGUF分割ファイルを、`tokenizer_json` に公式トークナイザーのパスを設定してください。リポジトリのルートで次のコマンドを実行します。[公式トークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json)

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --uncensor assets/abl/v41-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

mrfakenameが公開した `abliteration-edit.npz` をAbyssのABL1形式に変換して同梱しています。`--uncensor` を指定した実行で有効になります。[出典とチェックサム](assets/abl/README.md) · [MITライセンス（Copyright (c) 2023 DeepSeek）](assets/abl/LICENSE)

## ライセンス

Hayase本体はMITライセンスです。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付しています。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE)

[実行手順](gpu/README.md)
