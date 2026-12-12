# HayaseでDeepSeek V4.1 Flash 1017を動かす

ROCm 10.1.0の `hipcc` にパスを通す。別の場所にある場合は `HIPCC` で指定する。
既存のUnsloth版 `UD-IQ2_XXS` を使い、最初のGGUFと同じディレクトリに6分割の
ファイルをそろえる。

```sh
cargo build --locked --release --features hip --target-dir target
./target/release/hayase --inspect-gguf "$first_shard"
./target/release/hayase --ds41 "$first_shard" 4
./target/release/hayase --ds41-text "$first_shard" 5 "$tokenizer_json" \
    'The capital of France is'
```

`first_shard` には `-00001-of-00006.gguf` で終わるファイルを指定する。
`tokenizer_json` にはDeepSeek公式のトークナイザーファイルを指定する。
`--ds41` はBOSから生成し、出力をトークンIDで表示する。出力数の後ろに
入力トークンIDを並べると、BOSにそのID列を続けてから生成する。
`--ds41-text` は指定した文字列の続きを表示する。いずれも1系列で、
既定の長さはBOSを含めて128トークン。チャットテンプレートは適用しない。
`--context` で128～262,144トークンを指定できる。512を超える場合は
GPU上のFP16 KVが必要になる。KVの容量に合わせて重みのキャッシュを調整する。

## 常駐プロセスへの入力

`--ds41-batch` に `--stream-json "$tokenizer_json"` を追加すると、
標準入力から1行につき1件のJSONを読み取る。起動時に `ready` と `context` を返す。

```json
{"prompt":"The capital of France is","max_tokens":16}
```

`prompt` にはBOSを含めない。応答は1行ずつJSONで返す。最初の `prefill` は
BOSを含む入力トークン数で、生成中は `delta` に続きの文字列が入る。
最後の行に終了理由と入出力のトークン数を返す。入力が長すぎる場合は
`error` を返して次の行を待つ。

処理を途中で止めるには、依頼に整数の `request_id` を指定する。
たとえば `"request_id":42` の依頼を中止するには、同じ標準入力に
`{"cancel":42}` を1行で送る。中止すると `{"finish_reason":"cancelled"}`
が返り、途中のKVと再利用用の状態を破棄する。終了行を受け取ってから、
次の依頼を別のIDで送る。IDが一致しない中止要求は無視する。

画像を渡す場合は、信頼できるローカルのクライアントで画像を埋め込みに変換する。
`image_files` に画像ごとのSVE1ファイルのパスを出現順に並べ、
`prompt` の各画像の位置に、埋め込みの行数だけ `<｜deepseek_image｜>` を入れる。
各行には5,120個のFP32値が必要になる。外部から受け取ったパスは使用しない。

長い共通の指示を繰り返す場合は、`--context` を512より大きくし、
`--stream-json` に `--reuse-prefix` を追加する。次の入力の先頭が前回の回答を含む
処理済みのトークン列と完全に一致し、続きがあれば、追加分だけを処理する。
一致しない場合は、前回の入力末尾から128トークン以上手前に保存した位置まで
トークンIDが一致するかを調べ、一致した場合はその続きから処理する。
最初の応答の `reused` は再利用したトークン数を示す。画像を含む入力の
状態は保存しない。計測オプションとは併用できない。

## AbyssのABL1ベクトルを使う

出力トークン数の直後に `--uncensor` とDS 1017用の `ABL1` ファイルを指定する。

```sh
./target/release/hayase --ds41-text "$first_shard" 5 \
    --uncensor assets/abl/v41-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

指定した実行では、各層のAttention出力と共有expert出力にファイルの係数を適用する。
フラグを省略すると通常の生成になる。
`--gpu-residual` を使う場合は、通常のデコードと候補照合での補正をGPU上で行う。
[同梱ベクトルの出典とライセンス](../assets/abl/README.md)

RustがGGUFから必要な範囲を読み、GPUが量子化重みの復号と積和を行う。
GPUでAttentionを計算する場合、既定ではKVをFP16で保持する。
対応する射影では活性値をQ8に量子化する。圧縮KVが512行を超えると、
モデルの索引で参照する512行を選ぶ。

GB10では `--features cuda` を選べる。GB10上でCUDA版CLIのビルドとリンクを確認し、
DSの生成はR9700で確認した。比較したAbyssの参照データとは上位トークンが
一致しない位置がある。262,144トークン枠での起動とGPU上の最終位置の
読み出しは確認したが、全長を使った生成は未検証。

## GB10のAttention

CUDA版で `--prefill-chunk 64 --tensor-core-prefill` を指定すると、
入力処理でQ8_0の重みをそのまま使ってTensor Coreで計算する。
対象はAttentionの5行列がすべてQ8_0の層で、一度に処理する入力が8トークン以上のときに使う。
このオプションでGPU上の残差処理と2トークンずつのAttentionも有効になる。
KVの更新順序は保たれる。内積の加算順序が変わり、生成結果が変わる場合があるため既定では無効。

CUDA版で `--tiled-gpu-attention` を指定すると、4ヘッドが32行ずつKVを共有する。
GPUにAttentionの重みを常駐させ、FP16のKVを使う必要がある。
通常の計算と加算順序が変わるため、出力が異なる場合がある。既定では無効。

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --context 2048 --fp16-kv --tiled-gpu-attention "$tokenizer_json" \
    'The capital of France is'
```

## 重みキャッシュの容量

起動時にVRAMの空き容量を調べ、固定重みを優先して載せる。残りは層ごとに分け、使ったrouted expertの重みを保存する。容量は起動時に決まり、推論中は同じ領域を使い回す。確保に失敗したときはキャッシュを縮めて再試行する。

`--vram-cache-mib N` でキャッシュの上限をMiB単位で指定できる。出力トークン数の後ろに置く。`0` は比較用の設定で、GGUFから毎回重みを読み、expertの中間処理もCPUとGPUで分担する。

高速化した経路ではexpertの中間結果をGPUに保持する。固定の転送用RAMバッファを2つ確保できたときは、片方をGPUに転送しながらもう片方で次の重みを読み出す。確保できなければ同期転送を使う。

GB10のCUDA版でQ8活性値を使う場合、`--direct-expert-reads` を指定すると、
キャッシュにないexpertの3行列をSSDから固定RAMへ直接読み込む。
起動時に利用頻度の高いexpertを読み込むときにも同じ経路を使う。
GPUに転送するのは元の量子化ブロックだけで、読み出し位置の調整に使った余分なバイトは除く。
既定の読み出しスレッド数は3で、`--weight-read-threads` で変更できる。
このオプションには、routed expert用のキャッシュとLinuxの `O_DIRECT` に対応したファイルシステムが必要。
OSのページキャッシュに重みが収まる場合は、通常の読み出しのほうが速いことがある。

GB10で `--direct-expert-reads --weight-read-threads 12 --fuse-expert-gate-up --batch-resident-experts`
を組み合わせると、同じ層で最大4個のexpertを並行して読み込み、一括計算できる。
転送用の固定RAMを起動時に確保できなければ、同時に読み込む個数を減らす。

GB10で重みの読み出しに2スレッド以上を使うと、Engramの表からも複数の行を並行して読み込む。
こちらはOSのページキャッシュを使い、指定した行の順序を保つ。

常駐する場合は `--direct-expert-reads --expert-profile <ファイル> --warm-expert-cache`
で、入れ替え可能なキャッシュにも起動時に利用頻度の高いexpertを読み込める。
確保するキャッシュの容量と固定するexpertは変わらない。
起動時の読み出しが増える分、初回の会話中にSSDから読み込む量を減らせる。

GB10で `--warm-expert-cache` と `--dspark` を併用すると、直近の利用状況に加え、
起動時の頻度表も使って入れ替えるexpertを選ぶ。
`--reuse-prefix` で会話を続ける場合や、配置を指定した場合は従来の入れ替え方法を使う。

### SSDの読み出しを減らす近似計算

`--max-cold-share 0.08` を指定すると、各層で選んだ6個のexpertのうち、
ルーターの重みが合計の8%以下のものを、トークンごとに最大1個省く。
候補はGPUにも固定RAMにもキャッシュされておらず、同じバッチ内で一度だけ使うものに限る。
複数の候補があれば重みが最小のものを省く。共有expertと残りの重みはそのまま使う。

値は0〜0.15の範囲で指定する。既定の0では省かない。通常のQ8計算と、GPUのexpertキャッシュが必要。
指定する割合は出力誤差の上限を示すものではない。キャッシュの状態やバッチの構成によって、同じ入力でも生成結果が変わる場合がある。
`--trace` の `skipped_cold_experts` に省いた件数を記録する。

## ビルドするモデルの選択

DeepSeek V4.1 FlashはCargoの既定feature `model-deepseek41` に含まれる。モデルを明示して選ぶ場合は次のように指定する。

```sh
cargo build --locked --release --no-default-features --features hip,model-deepseek41 --target-dir target
```

モデルを含めずに共通CLIをビルドする場合は `--no-default-features` を単独で指定する。量子化演算の共通部だけをGPU向けにビルドする場合は `hip,packed-gguf` または `cuda,packed-gguf` を明示する。Stories260Kのサンプルは [独立したビルド手順](../cuda/README.md) で扱う。

[Unslothの分割GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) ·
[DeepSeekのトークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/tokenizer.json) ·
[DeepSeekの参照実装](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main/inference)
