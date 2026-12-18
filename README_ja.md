# Hayase

[英語版](README.md) · [変更履歴](CHANGELOG_ja.md)

HayaseはLinuxのamd64（x86_64）とaarch64を対象としたRust製の実験的なLLM推論エンジンです。

**対応モデル**　DeepSeek V4.1 Flash 1214 の [`UD-IQ2_XXS`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS)（GGUF）に対応します。GB10では [`UD-IQ1_M`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_M) も使えます。ほかの量子化形式での動作は保証していません。

Hayaseは、推論処理の設計と高速化にあたり、[Abyss](https://github.com/zephel01/Abyss) と [Strata-DS](https://github.com/Jackwwg83/Strata-DS) の実装を参考にしています。

## 実機テスト環境

1214の実モデルで、R9700はUD-IQ2_XXS、GB10はUD-IQ1_Mを使って推論を確認しました。

| ハードウェア | OS | メモリ | ストレージ | バックエンド |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS（x86_64） | RAM 128 GB + VRAM 32 GB | NVMe SSD 2台 | HIP（`gfx1201`） |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS（aarch64） | 統合メモリ 128 GB | NVMe SSD 1台 | CUDA 13.0（`sm_121`） |

## GB10の性能

GB10 1台でDeepSeek V4.1 Flash 1214 [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_M) を[既定設定](configs/gb10.toml)で測定しました。拒否抑制は無効です。

| 初回Prefill | 初回の出力開始まで | 生成中 | 応答待ち込み | 平均KL |
|---:|---:|---:|---:|---:|
| 270.9 tok/s | 15.10秒 | **25.43 tok/s** | 17.87 tok/s | 0.1522 nats |

**速度**　会話とコード作成を含む合成セッションをウォームアップなしで1回実行しました。初回Prefillは4,090トークン、生成はKVを再利用した6ターンの合計1,920トークンです。生成速度は思考を含む最初の出力から配信終了までの合計時間で計算しました。応答待ち込みには各ターンの出力開始までの時間も含めます。モデルのロード時間は除きます。[計測条件と再現手順](BENCHMARK.md)

**精度**　別試験で[Anemoneの1214参照分布](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden)からHayaseへのKLダイバージェンスを測定しました。コード・数学・散文・要約の各1件で教師のトークン列を与え、先頭128位置の全語彙の確率を比較しました。Top-1一致率は466/512（91.02%）です。長文での精度は評価していません。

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
export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
export HAYASE_CHAT_TEMPLATE=/path/to/chat_template.jinja
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --config configs/gb10.toml \
  --model "$first_shard" --stream-json "$tokenizer" \
  --expert-profile "$profile" --dspark "$draft"
```

### R9700の初期配置

DefaultとFastは、[Strata-DSの順位表](src/models/deepseek41/strata/README.md)を内蔵しています。上の例でR9700を使う場合は `--expert-profile "$profile"` を省けます。明示する場合は `--expert-profile builtin:strata-ds` を指定します。手元のJSONを指定すると、従来の配置方式とその表を使います。GB10とR9700 Qualityの既定は変わりません。

[頻度表作成ツール](tools/expert-profile/README.md) で分野別の使用頻度を集計し、STRP v1形式に変換できます。自作した順位表のパスを `--expert-profile` で指定すると全層を通した順位で配置します。

R9700 DefaultのDSparkは最大3候補です。`speculative.dspark_cumulative = true` では、提案のたびに信頼度の積を1に戻し、積が `dspark_confidence`（0.35）を下回る候補の直前で打ち切ります。従来の候補ごとの判定には `--no-dspark-cumulative --dspark-confidence 0.55` を指定します。

検証時に追加で足切りするには `--dspark-cold-map FILE` または `paths.dspark_cold_map` で手元のJSONを指定します。配列は層順の40行で、各行に重複のないexpert ID（0〜383）を並べます。件数は層ごとに異なってもよく、空配列も使えます。[変換ツール](tools/expert-profile/README.md)で全層共通の選択率しきい値を適用できます。通常の足切り後、DSpark検証時に限り、一覧にある2位以下のSSD専用expertを追加で省きます。出力が変わる場合があります。一覧は任意指定で、同梱していません。`--dspark-skip-from` や `--dspark-cold-count` とは併用できません。

起動時は全層の順位に従ってVRAMを埋め、残りの上位をRAMに載せます。VRAMのexpertはすべて交換可能です。各層に1枠ずつ確保できない場合は従来の層別配分に戻ります。内蔵表には順位だけが入っています。層の先読みやadaptive IQには、使用回数を記録したJSONを指定してください。

### 手元のexpert使用回数表を取り込む

DeepSeek V4.1 Flashの版とexpertの番号が一致する表を用意します。各行は層番号（0〜39）に続けて、expert ID順に384個の使用回数（符号なし32ビット整数）を空白で区切ります。使用回数表は同梱せず、自動取得もしません。

```sh
./target/release/hayase --ds41-import-counts "$first_shard" /path/to/expert_counts.txt ./routing.local.json
```

変換すると対象のGGUFに合わせたプロファイルを新規作成します。`--expert-profile ./routing.local.json` を指定すると、VRAMとRAMに配置するexpertの優先順位に使用回数を反映します。GGUFのレイアウトが変わったら再変換してください。回数表だけでは元のモデルを識別できません。

Q8 expertモードでDSparkの検証時に省略条件を試すには、例として `--dspark-skip-from 4 --dspark-cold-count 64` を追加します。TOMLでは `speculative.dspark_skip_from` と `speculative.dspark_cold_count` です。DSparkの検証時だけプリセットの省略規則を置き換えます。この例ではルーターの順位が4位以下で、層内の使用回数が下位64件に入り、VRAMにもRAMにもない経路だけを省きます。同数ならIDの大きい方を低頻度とします。順位は1〜6、件数は1〜383です。出力が変わったりSSD読み出しが増えたりする場合があります。両方とも省略すると従来の規則を使います。

### プリセット

| 用途 | R9700 | GB10 | DSpark |
|---|---|---|---|
| 既定・長文 | [r9700.toml](configs/r9700.toml) | [gb10.toml](configs/gb10.toml) | 必須 |
| 精度比較 | [r9700-quality.toml](configs/r9700-quality.toml) | [gb10-quality.toml](configs/gb10-quality.toml) | 不要 |
| 入力処理と生成の両方で近似 | [r9700-fast.toml](configs/r9700-fast.toml) | [gb10-fast.toml](configs/gb10-fast.toml) | 必須 |

GB10の無印は4,096トークン単位の入力処理で全6経路を使い、生成と投機検証では最大5経路に絞ります。DSparkの候補は最大5件です。両機種ともQualityはexpertを省略せず、重みの量子化とQ8演算は維持します。

無印はqualityを、fastは無印を継承します。`--config auto` はビルド対象の無印を選びます。設定ファイル使用時の既定はコンテキスト262,144、最大出力16,384（コンテキスト長が上限）です。個別設定は [local.toml.example](configs/local.toml.example) を参考に作成し、`hayase --config configs/local.toml --print-config` で上書き後の値を確認できます。

GB10の無印では `--io-uring` が有効です。生成・投機検証時に不足したexpertを登録済みの固定バッファに読み込みます。入力処理時は空きバッファがあれば別枠で並列に先読みします。直接読み出し、カーネルのio_uring対応、十分なメモリロック上限が必要です。起動時に登録に失敗する環境では `--no-io-uring` を指定してください。

DeepSeek V4.1のプロンプトを公式の [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) で組み立てるには、`cuda,deepseek-recipe` または `hip,deepseek-recipe` でビルドし、`HAYASE_CHAT_BACKEND=recipe` を設定します。Jinjaファイルは不要です。バックエンド未指定時は `HAYASE_CHAT_TEMPLATE` があれば従来のJinjaを使い、なければ組み込みのRecipeを使います。Recipeでは本文中の特殊トークンと同じ文字列を通常の文字として扱うため、入力ID列が変わる場合があります。推論と出力の解析は引き続きHayaseが行います。

R9700では `hip,server` と `configs/r9700.toml` を選び、2台目のSSDを使う場合は `--expert-mirror` を追加します。待受は既定で `127.0.0.1:8091` です。`HAYASE_BIND` で変更できます。1214のモデルIDは上の例のように `HAYASE_MODEL_ID` で指定してください。外部からの接続にはTLSを終端するプロキシなどを使ってください。

切り替え前のモデルIDを1つだけチャット要求で受け付けるには `HAYASE_MODEL_ALIAS` を指定します。応答と `/v1/models` には稼働中のIDだけを表示します。

接続元を制限する場合は `HAYASE_ALLOWED_IPS` に許可するIPアドレスをカンマ区切りで指定します。制限はヘルスチェックにも適用します。未設定時はすべての接続元を受け付けます。systemdの `Type=notify` では、モデルの準備が整うまで起動完了を待ちます。ヘルスチェックは文脈長 `context` と、処理中または待機中の依頼があるかを示す `busy` を返します。

- 起動後は `GET /health` で確認できます。`GET /v1/models` と `POST /v1/chat/completions` には `Authorization: Bearer <HAYASE_API_KEYの値>` が必要です。
- 同時推論は1件で、最大2件が待機できます。待ち時間が30秒を超えるとHTTP 429を返します。`max_tokens` または `max_completion_tokens` は起動設定と文脈の残りの範囲で適用します。`stream: true` でSSEを返し、切断時に処理を中断します。
- 思考モードは既定で有効です。`reasoning_effort` を省略するか、`null` または `"auto"` を指定すると、強度はチャットテンプレートの既定値になります。直接回答を得るには `"none"` または `chat_template_kwargs.enable_thinking: false` を指定します。
- 強度は `low`、`medium`、`high`、`max`（順に50、62、75、100）または1～100の整数で指定できます。思考は `reasoning_content`、回答は `content` に返します。関数ツールは `tool_choice` の `auto` と `none` に対応します。
- 同じプロセスのテキスト依頼では、別の会話でもトークン列が一致する先頭部分を再利用します。最初のユーザー発言より前のシステム指示やツール定義は128トークン単位で1組保持します。再利用数は `usage.prompt_tokens_details.cached_tokens` で確認できます。SSEでは `stream_options.include_usage` を有効にしてください。利用者間でキャッシュを共有したくない場合や詳細計測時には `--no-reuse-prefix` を指定します。
- 画像には外部のSVE1対応エンコーダーが必要です。`HAYASE_VISION_ENCODER` に実行ファイル、`HAYASE_MMPROJ` に投影重み、`HAYASE_VISION_MODEL` に同じモデルの先頭シャードを指定します。`image_url.url` はJPEG、PNG、WebPのBase64データURLに限ります。本文は24 MiBまで、画像は1枚10 MiBまで、最大16枚です。

### 先頭のBOSトークン

```toml
[engine]
bos_policy = "model"  # model / space / omit
```

サーバーとCLIは既定でGGUFの文頭トークン（BOS）を付けます。Flash 1214の短い入力で挙動を比較する場合、`space` でBOSを独立した半角スペース1トークンに置き換え、`omit` で自動付加を省けます。効果は入力によって異なります。CLIでは `--bos-policy space` のように上書きできます。明示した入力IDは保持し、教師ベンチは常に元のID列を使います。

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

プリセットを使わない場合、CUDAの既定では6件すべてを使います。HIPのQ8キャッシュ利用時は既定で `--tail-skip-w 0.02` が有効です。このしきい値は `--tail-skip-w 0` で無効にできます。`--disk-keep 2` だけを指定すると、未キャッシュの経路は上位2件だけを保護します。入力処理、デコード、投機候補の本体検証に適用する近似で、キャッシュの状態や処理の区切りによって出力が変わります。`--max-cold-share` とは併用できません。TOMLでは `[engine]` の `disk_keep` と `disk_skip_below` を使います。`--timing` の `skipped_disk_routes` は不採用の検証位置も含む省略経路数です。

両方の設定を指定すると、単一トークンの処理と投機候補の検証では `--ssd-tail-keep` と任意の `--ssd-skip-coverage-pct` を優先します。複数トークンの入力処理には引き続き `--disk-keep` と `--disk-skip-below` を使います。

`configs/gb10-fast.toml` でDSparkを使う近似デコードを選べます。モデル、expertの配置表、ドラフト重みのパスを別途指定してください。デコードと投機検証ではキャッシュにある経路をすべて残します。各位置で6経路の重み合計のうちキャッシュが15%以上を占める場合、その位置ではSSDだけにある経路をすべて省きます。15%未満なら、検証区間のいずれかの位置で1位になったexpertも残します。共有expertは常に計算します。省略する重みが15%を超えることがあります。

GB10の入力処理時に上位2経路を保護するには `--config configs/gb10-fast.toml --disk-keep 2 --disk-skip-below 0.20` を指定します。複数トークンの入力バッチではキャッシュにある経路をすべて残します。SSD上のexpertは、いずれかの位置で上位2件に入るか、経路の重みの合計に占める割合が20%以上なら読み込みます。この近似で生成結果が変わることがあります。デコードと投機検証の経路選択は `gb10-fast.toml` と同じです。入力処理で最大4経路に絞るには `--config configs/gb10-fast.toml --prefill-experts 4` を指定します。

## expertキャッシュと実験用の推論設定

R9700の既定（`configs/r9700.toml`）では区間の境界を動かさずに `--skip-interior` を有効にします。1区間に収まる入力にはこの省略は効きません。デコードと投機検証では、利用対象のVRAM・RAM上のexpertが経路の重みの60%以上を占める位置では、SSD上だけにあるexpertをすべて省けます。60%未満では上位2位までが読み出し対象です。一括検証では複数の位置でexpertを共有する場合があります。

R9700の無印は履歴キャッシュを使います。`--no-route-history` またはTOMLの `[cache]` で `route_history = false` を指定すると0.3.1の置換方式に戻せます。以下のほかの項目は両機種の無印の `--skip-interior` を除き全プリセットで無効です。キャッシュに応じて経路を省く設定や一括検証では、キャッシュの内容や処理単位によって出力が変わることがあります。

| CLI | TOMLキー | 動作 |
| --- | --- | --- |
| `--skip-interior` | `engine.skip_interior` | `--prompt-skip` と併用します。長文の途中で条件を満たす区間を第20層のKVと索引キーの保存までで打ち切ります。システム指示は全層を保存します。編集時は次の区間で上層を再構築できる場合だけ途中の保存地点を再利用します。そこから先の入力が短いと、より前から処理し直すことがあります。キャッシュに残るexpertが変わり、近似デコードの出力が変わる場合があります。 |
| `--rebuild-upper-cache` | `engine.rebuild_upper_cache` | `--prompt-skip` が必要です。後続のテキスト区間で上層KVを作り直す際、第20層以降の入れ替え可能なexpertと経路履歴をクリアします。固定重みは残ります。`--skip-interior` の有無を比較する際は両方で有効にします。SSD読み出しが増え、近似デコードの結果が変わることがあります。既定は無効です。 |
| `--layer-lookahead` | `io.layer_lookahead` | expertプロファイルと直近の入力から必要な重みを予測し、Attention前に読み出します。GPU残差処理が必要です。HIPはio_uringとexpert先読みを有効にして入力幅2,048以上、CUDAはio_uringを無効にして並列直接読み出しと入力幅512以上を使います。予測が外れるとI/Oが増えます。 |
| `--route-history` | `cache.route_history` | 直近のルーティング重みでexpertキャッシュの置換対象を選びます。履歴はエンジン終了まで保持します。 |
| `--cost-draft` | `speculative.cost_draft` | 確定トークンあたりの実測時間でDSparkの候補数上限をリクエストごとに調整します。ドラフト重みが必要です。 |
| `--compact-q4` | `gpu.compact_q4` | CUDA専用。常駐するQ6_KのAttention投影とDSparkの候補出力層を起動時に4bitに複製し、1〜6位置の処理に使います。DSpark併用時は約2.8 GiBを追加で確保します。本体の出力層は元の重みを使います。Q8_1のAttentionが必要です。GB10の無印では有効です。 |
| `--decode-experts N` | `engine.decode_experts` | 1トークン処理と投機検証で、`--ssd-tail-keep` による選別後、位置ごとに寄与の大きい順に最大N個の経路を残します。重みは再配分しません。GB10の無印は5です。6では追加の省略はありません。6未満には `--ssd-tail-keep` が必要で、精度が下がる可能性があります。 |
| `--dspark-gumbel` | `speculative.dspark_gumbel` | DSparkを使うサーバー専用。温度1でフィルターとペナルティが無効な場合に候補と本体の乱数を共有します。R9700とGB10の無印で有効です。 |
| `--wide-iq-gate` | `gpu.wide_iq_gate` | R9700で `--wmma-experts` と併用すると、IQ2_XXSとIQ1_Sのgate/upを融合する129位置以上の処理にWMMAを使います。丸め順が変わり、生成結果が変わる場合があります。 |
| `--iq-reuse` | `gpu.iq_reuse` | HIPで少数行を処理するときに量子化重みを再利用します。 |
| `--cluster-index` | `engine.cluster_index` | HIPで24,576位置、CUDAで16,384位置を超えると上位層のAttentionの候補を2,048ブロックから1,024に絞る近似です。 |
| `--adaptive-iq-mib 512` | `cache.adaptive_iq_mib` | SSD上の一部のIQ expertについて符号・スケールと作業領域のRAM予算をMiBで指定します。expertプロファイルと匿名一時ファイル（`O_TMPFILE`）を作れる`TMPDIR`が必要です。補正データ用に予算の2倍までの空きを確保してください。寄与の低い経路では絶対値を近似します。 |

GB10の無印では、常駐expertが寄与の15%以上をカバーすればSSD読み出しを省けます。DSparkを使いながら全6経路と元のQ6_K投影を使うには、`--config configs/gb10.toml` に次の指定を追加してください。

```sh
--no-io-uring --no-dspark-gumbel --no-compact-q4 --ssd-tail-keep 0 --ssd-skip-coverage-pct 0 --decode-experts 6
```

`--dspark-gumbel` を有効にすると、候補モデルと本体は生成位置と語彙IDごとに同じ乱数から作ったノイズをスコアに加えます。各トークンの決定は本体が行います。同じシードでも生成列が変わるため、再現時は設定をそろえてください。greedy、温度1以外、フィルターやペナルティが有効な場合は従来どおりです。

`--timing`の`predicted_expert_reads`は外れも含む予測先読みの発行件数です。`prefill_expert_wait_ns`と`decode_expert_wait_ns`はHIPの先読みまたはCUDAの直接読み出しでCPUが待った時間です。IQ補正など他のI/Oは含みません。`iq_base_uses`、`iq_upgrades`、`iq_refinement_bytes`はリクエストごとの近似読み込み回数、完全読み込み回数、補正の論理バイト数、`draft_width_counts`は候補上限別のDSpark計測回数です。

## 拒否抑制を使う

[UD-IQ2_XXSの分割ファイル](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS)を6個すべて同じディレクトリに保存してください。`first_shard` にDeepSeek V4.1 Flash 1214の最初のGGUF分割ファイルを、`tokenizer_json` に公式トークナイザーのパスを設定してください。リポジトリのルートで次のコマンドを実行します。[公式トークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --uncensor assets/abl/v41-1214-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

mrfakenameが公開した `abliteration-edit.npz` をAbyssのABL1形式に変換して同梱しています。`--uncensor` を指定した実行で有効になります。[出典とチェックサム](assets/abl/README.md) · [MITライセンス（Copyright (c) 2023 DeepSeek）](assets/abl/LICENSE)

## ライセンス

Hayase本体はMITライセンスです。同梱のggmlコードブックと拒否抑制ベクトルには、それぞれの著作権表示とライセンスを添付しています。[Hayase本体](LICENSE) · [ggml](gpu/LICENSE.ggml) · [拒否抑制ベクトル](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)

[実行手順](gpu/README.md)
