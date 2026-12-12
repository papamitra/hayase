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

画像を渡す場合は、信頼できるローカルのクライアントで画像を埋め込みに変換する。
`image_files` に画像ごとのSVE1ファイルのパスを出現順に並べ、
`prompt` の各画像の位置に、埋め込みの行数だけ `<｜deepseek_image｜>` を入れる。
各行には5,120個のFP32値が必要になる。外部から受け取ったパスは使用しない。

長い共通の指示を繰り返す場合は、`--context` を512より大きくし、
`--stream-json` に `--reuse-prefix` を追加する。直前のテキスト入力の
末尾を少なくとも128トークン残し、処理済みの位置を1か所保存する。
その位置までトークンIDがすべて一致すると、次の入力は続きから処理する。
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

## 重みキャッシュの容量

起動時にVRAMの空き容量を調べ、固定重みを優先して載せる。残りは層ごとに分け、使ったrouted expertの重みを保存する。容量は起動時に決まり、推論中は同じ領域を使い回す。確保に失敗したときはキャッシュを縮めて再試行する。

`--vram-cache-mib N` でキャッシュの上限をMiB単位で指定できる。出力トークン数の後ろに置く。`0` は比較用の設定で、GGUFから毎回重みを読み、expertの中間処理もCPUとGPUで分担する。

高速化した経路ではexpertの中間結果をGPUに保持する。固定の転送用RAMバッファを2つ確保できたときは、片方をGPUに転送しながらもう片方で次の重みを読み出す。確保できなければ同期転送を使う。

## ビルドするモデルの選択

DeepSeek V4.1 FlashはCargoの既定feature `model-deepseek41` に含まれる。モデルを明示して選ぶ場合は次のように指定する。

```sh
cargo build --locked --release --no-default-features --features hip,model-deepseek41 --target-dir target
```

モデルを含めずに共通CLIをビルドする場合は `--no-default-features` を単独で指定する。量子化演算の共通部だけをGPU向けにビルドする場合は `hip,packed-gguf` または `cuda,packed-gguf` を明示する。Stories260Kのサンプルは [独立したビルド手順](../cuda/README.md) で扱う。

[Unslothの分割GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) ·
[DeepSeekのトークナイザー](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/tokenizer.json) ·
[DeepSeekの参照実装](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main/inference)
