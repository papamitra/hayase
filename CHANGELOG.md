# Hayaseの変更履歴

## 未リリース

- R9700で旧版の `--prefill-chunk 32` と現行版の `--prefill-chunk 128` を比較した。合成ツール定義を含む1,246トークンの入力で、最初の文字列を返すまでの時間が49.78秒から41.95秒に短縮した。末尾だけを変えた2回目は再利用できる入力が64トークン減り、6.47秒から7.86秒に延びた。どちらも生成した文字列は旧版と一致した。既定値は変更していない。

- GB10で `--warm-expert-cache` と `--dspark` を併用する場合、expertの入れ替えに起動時の頻度表と直近の利用状況を使う。合成入力12件のデコードで、SSD読み出し量は1トークンあたり153.87 MBから142.49 MBに減り、速度は9.76から9.99 tok/sに上がった。全件で生成ID列が一致した。`--reuse-prefix` を使う場合や配置を指定した場合は従来の方法を維持する。

- GB10で `--direct-expert-reads` を使うと、SSDから行列を読み終えるたびにGPUへの転送を始める。起動時には複数のexpertをまとめて読み込む。実モデルに同じ9,076個のexpertを事前に載せて合成入力12件を試したところ、起動時間は40.35秒から33.47秒に短縮し、デコード速度は9.18から9.76 tok/sに上がった。全件で生成トークンのID列が一致した。

- R9700とGB10で、複数のexpertを一括計算する場合も同じexpertを使う最大4行でIQ重みの読み出しと復号を共有する。IQ2_XXSのexpertを2つ、各3行で処理する単体試験で、gate・upの計算時間はR9700で79.39から65.50 µs、GB10で102.45から81.98 µsに短縮した。従来の2行ずつの処理とビット単位で一致した。

- DSparkの特徴を射影するとき、出力が2,048行以上のQ4_KとQ8_0の行列を2位置ずつ共有する。15,360列×5,120行のQ4_Kで6位置を処理する単体試験では、R9700で296.76から209.25 µs、GB10で1,248.13から594.52 µsに短縮した。1〜6位置の結果は両GPUで個別計算とビット単位で一致した。

- R9700でQ8の積和ループを2回ずつ展開する。IQ2_XXSの4行のgate・upを処理する単体試験では、40.66から35.19 µsに短縮した。

- `--trace` で、VRAMにも固定RAMにもないexpertの要求を、計測開始後の初回と再要求に分けて集計する。それぞれの件数と重みのバイト数を記録する。

- R9700とGB10で、単一のexpertを使う複数の行がIQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXSの重みの読み出しと復号を共有する。行数を4で割った余りが0または3のときは最大4行ずつ計算する。R9700のIQ2_XXSの4行単体試験では、gateとupの計算が46.50から40.76 µs、downが22.90から18.82 µsに短縮した。両GPUで従来の2行処理とビット単位で一致した。

- DSparkの計測で、実際に提示した候補数ごとの試行回数、採用数、候補作成時間、本体の処理時間を `summary.dspark_by_width` に記録する。詳細トレースには、同じexpertを使う行数ごとのグループ数を追加した。

- GB10向けに `--warm-expert-cache` を追加した。起動時に入れ替え可能な領域にもexpertを読み込む。合成の会話とコード補完を交互に6回行うと、起動後のSSD読み出しは54.1 GBから39.7 GBに減り、デコードは7.86から8.61 tok/sに向上した。6回とも生成テキストは一致した。

- GB10の `--direct-expert-reads` を起動時のexpert読み込みにも適用した。4,141個のexpertを事前に読み込む構成で、起動時間は60.0秒から25.7秒に短縮した。合成入力6件の生成IDはすべて一致した。

- `--reuse-prefix` で、前回の回答を含む処理済みのトークン列が次の入力の先頭と一致すれば、追加分だけを処理する。画像を含む場合や処理を中断した場合は、前回の状態を再利用しない。

- GB10で重みの読み出しに複数のスレッドを指定すると、Engramの表から24行を並行して読み込む。SSD上の異なる位置から24行を読む試験では、中央値が1スレッドで1.94〜5.48 ms、12スレッドで0.77〜0.97 msだった。

- GB10の `--tensor-core-prefill` で、Q射影の正規化とQ8量子化を入力バッチごとに1回で実行する。合成入力64トークンで、この処理にかかる時間は655.74 µsから10.32 µsに短縮した。8〜128トークンの5条件で量子化結果がビット単位で一致した。

- GB10で、SSDから直接読み込むexpertにも一括計算を使えるようにした。読み出し用のスレッド数と空きメモリに応じて、同じ層で最大6個のexpertを並行して読み込む。

- SSDからの読み出しを減らす実験用に `--max-cold-share` を追加した。キャッシュになく、同じバッチのほかのトークンも使わないexpertを、ルーターの重みの割合が指定値以下なら各層でトークンごとに最大1個省く。生成結果が変わる場合があるため、既定では省かない。

- GB10向けに `--tensor-core-prefill` を追加。入力処理でQ8_0のAttention射影を8〜128トークンずつ計算できる。実際のQ射影行列1つと合成入力32トークンの試験では、2トークンずつの計算が3.42 ms、一括計算が0.405 msだった。モデル全体の生成速度は含まない。

- GB10で `--direct-expert-reads` を指定すると、キャッシュにないexpertの3行列をSSDから並行して直接読み込める。約9.1 MBの読み出し試験では、3スレッドの通常読み出しで1.44 GB/s、直接読み出しで3.34 GB/sだった。

- GB10の長文処理で、索引の内積を4行ずつ計算するようにした。合成入力の65,536行では索引の計算時間が406.51 µsから172.42 µsに短縮した。513〜262,144行の5条件で、全スコアが変更前とビット単位で一致した。

- `--stream-json` で処理中の依頼をIDで中止できる。入力処理中と生成中のどちらでも層の切れ目で計算を止め、モデルを保持したまま次の入力を待つ。

- GB10のCUDA版で `--tiled-gpu-attention` を指定できる。4ヘッドで32行ずつKVを共有する。合成入力で局所128行と圧縮512行を使ったAttention単体の処理時間は、通常のFP16 KVで100.37 µs、指定時は40.97 µsだった。

## 0.1.0 (2026-12-12)

初回リリースまでの変更を新しい順に記載する。現在の対応範囲と実行方法は[実行手順](gpu/README.md)を参照。

- DeepSeekの `--stream-json` で `--reuse-prefix` を指定すると、直前の入力と先頭のトークン列が一致した場合に、保存した位置までのKVとDSparkの状態を再利用する。

- DeepSeekの `--ds41-batch` に `--stream-json` を追加した。1行ごとに独立した入力を処理し、生成中の文字列を順次返す。画像はSVE1形式の埋め込みを指定できる。

- DeepSeek V4.1 Flash 1017のFP16 GPU KVで `--context 262144` まで指定できる。直近128トークンはリングバッファに保持し、圧縮履歴が512行を超えると索引で参照先を選ぶ。DSparkにも同じ長さを指定できる。

- R9700でGGUFのページを固定RAMに登録し、expertの一括計算と専用転送ストリームを使う場合、キャッシュにない重みの転送用バッファを最大9枚まで確保する。転送中のバッファが空くまでの待ち時間を減らす。

- DeepSeekのGPU残差経路で、複数位置のFFN入力をまとめて準備する。BF16の残差混合用の射影と正規化は、GPUの起動をそれぞれ1回にまとめる。

- DeepSeekの `--gpu-residual-prefill` を追加する。入力処理中も残差をGPUに保持する。

- DSparkのドラフトが参照できる範囲より前の位置は、ドラフトのKVに変換しない。

- DeepSeek V4.1 Flash 1017は `--context 512` で512トークンを処理できる。局所Attentionの窓は128トークンで、DSparkも併用できる。

- DeepSeekのDSparkで、GPU残差を使う候補照合の出力射影を2位置ずつ計算する。候補は先頭から順に照合する。

- Hayase本体のライセンスをMITとし、Cargoのメタデータと日英READMEに記載する。

- DeepSeekのGPU残差経路でも `--uncensor` でABL1を使えるようにした。Attentionと共有expertの出力をGPU上で補正する。

- DeepSeek V4.1 Flash 1017用の拒否抑制ベクトルをABL1形式で同梱し、READMEに使い方を記載する。元の配布物のMITライセンスを添付する。

- DSparkの候補作成で、信頼度の計算に使うFP16行をCPUで読み出し、固定のマスク埋め込みを再利用する。

- DSparkのドラフト第1段で、同じマスク入力のクエリとKVを一度だけ射影する。キーの位置情報は各行に適用する。

- DeepSeekのDSparkドラフトで、Attentionの射影を2候補ずつ処理する。Q4_Kの重みを共有し、作業領域に収まらないときは個別に処理する。

- DeepSeekのDSparkで、候補2件の語彙への出力射影に同じ量子化重みを使い、重みの読み出しを減らす。対応する重みがVRAMにあり、Q8_1の入力と2件分の出力領域を使える場合に適用する。

- GPU残差を使う複数トークンの候補照合で、固定RAMから転送できるexpertをまとめる。既存の一括転送を使い、各出力の合算順は維持する。

- DeepSeekの `--expert-profile` に、固定RAMへ載せるexpertの優先順位を指定する `host_counts` を追加する。省略時は従来どおり `counts` を使う。

- DeepSeekでDSparkを使うとき、同じEngramの埋め込み行を射影した結果をRAMから再利用する。

- DeepSeekのgreedy生成で、先頭トークンとドラフト候補がない区間のトークンもGPU上で選び、選んだIDをCPUへ返す。

- DeepSeekの `--paired-gpu-attention` をGPU残差の候補照合でも使う。連続する2トークンでQ8_0とQ6_KのAttention射影の重みを共有し、KVはトークン順に更新する。

- DeepSeekの `--expert-profile` で、層ごとのVRAM枠と事前配置するexpertを指定できる。実際のキャッシュ容量が指定した配置に合う場合に使う。

- R9700の `--batch-resident-experts` で、固定RAMに登録したGGUFページから転送したexpertも一括計算する。転送先を選ぶ順序を保ち、専用ストリームの転送完了を一括計算ごとに一度待つ。

- DSparkで、本体が採用した位置をドラフトのKVキャッシュに最大6件ずつ反映する。3段のKV射影で量子化済みの入力を共有する。

- DSparkのドラフトで、残差混合に使うBF16射影を最大5行ずつまとめ、GPUの起動と結果の読み出しを減らす。

- DeepSeekのGPU残差経路で、出力層に渡す4本の残差をGPU上で合成する。FP32の乗算と加算を従来と同じ順に行う。

- DeepSeekの候補照合で、本体の出力スコアから最大のトークンをGPUで選び、そのIDをCPUへ返す。DSparkとn-gramの照合で使う。

- DeepSeekのDSparkで、候補スコアとMarkov補正の加算、最大値の選択をGPUで行う。選んだトークンIDをCPUに返す。同点と非有限値の扱いは従来どおり。

- DeepSeekのDSparkで、ドラフトのVRAM常駐expertの計算をまとめる作業領域を、expertキャッシュの作成後に確保する。確保量を計測に記録する。

- DSparkの本体検証でexpertの入れ替えに使う利用履歴を4区間から8区間に延ばした。メモリ枠は同じで、R9700の同一コード入力の再実行が約22.5から25.0 tok/sになった。

- DeepSeekの `--ds41-batch` を追加。同じプロセスで重みとexpertキャッシュを共有し、標準入力から受け取ったトークンIDの配列を1件ずつ処理する。入力ごとに本体とDSparkの生成状態をリセットし、時間計測に入力番号を記録する。

- DeepSeekのDSparkは、候補を採用できなかったときの再試行間隔を既定で最大4トークンにする。`--dspark-backoff 0` で間隔を置かずに試せる。
- DSparkの最初のAttentionに渡す同じマスク行は、残差混合と正規化の結果を共有する。計測ではドラフトのKV準備時間、候補なしの試行数、候補がすべて不採用だった試行数を記録する。
- DeepSeekのDSparkでは、本体のMoEでVRAMにあるexpertから処理し、入れ替え時は直近4区間で利用の少ないexpertを優先して追い出す。
- 固定RAMのexpertの3行列がGPU側でも連続する場合、1回のDMAでまとめて転送する。分割転送で完了イベントを共有する場合は、最後の転送で記録する。
- DeepSeekのDSparkで候補5行分のexpert選択を一括化し、選択に使ったGPU上の入力をexpert計算でも使う。
- DeepSeekの `--dspark-host-cache-mib` でドラフトの量子化expert重みを固定RAMに置ける。確保した容量を `--timing` に記録する。
- DeepSeekの `--dspark-backoff` で、DSparkの候補が採用されないときにドラフトを省く間隔の上限を指定できる。試行回数と省略回数を計測に追加した。
- DeepSeekの `--vram-headroom-mib` で、本体の重みをGPUに置く際に確保する空きを指定できる。省略時は従来どおり総VRAMの5%を目安にする。
- DeepSeekの `--ngram-draft` を `--dspark` や `--gpu-residual` と併用できるようにした。直近の繰り返しから候補を作れるときは先に使い、候補の出所ごとに採用数を計測できる。

- DeepSeekのGPU残差でDSpark候補を検証するとき、各層のexpert選択をまとめてGPUで実行する。候補ごとのFP32の演算順と、僅差のときにCPUで順位を判定する処理は維持する。

- R9700で固定RAMのexpertキャッシュを指定した場合は、使用可能なメモリを確認し、16 GiBの余裕を確保したうえで最大108 GiBを使う。
- `--dspark` と `--gpu-residual` を併用できるようにした。検証対象の残差をトークンごとにGPU上へ保持し、各層のMoEをまとめて実行する。`--dspark-width` で最大候補数を選び、`--timing` でプロファイラーを使わずに時間と読み出し量を計測できる。
- DeepSeekのCLIに `--dspark` を追加した。軽量ドラフトの候補を本体で一括検証し、確定した位置までをドラフトのコンテキストに反映する。信頼度の閾値は既定で0.6とし、検証に送る候補の幅を絞る。
- DeepSeek用DSparkのAttentionで、確定済みのコンテキストとドラフトの5行をまとめて参照できるようにした。KVはFP16、Attentionの射影とQ2_K・Q4_Kのexpert行列積にはQ8_1の活性値を使う。
- DeepSeek V4.1用DSparkのQ2_K/Q4_K版GGUFを読み込み、本体の3層分の特徴からドラフト3段のKV入力を射影する処理を追加した。共有GPUカーネルにFP16の読み出しとQ4_K重み／Q8_1活性の行列積を追加した。
- DeepSeekの `--gpu-residual` で、残差混合係数の正規化を16レーンに分ける。各行・列の加算順を保つ。
- DeepSeekに `--gpu-residual` を追加する。1トークン処理で残差混合とRMSNormをGPUで実行し、AttentionとMoEへ活性値を渡す。CPUとの転送量を減らす。

- DeepSeekの残差混合で、GPUが次の係数を射影する間にCPUでAttentionとFFNの入力を準備する。FP32の積和順を保ち、残差の書き戻しを減らす。
- R9700のDeepSeekに `--tiled-gpu-attention` を追加する。複数ヘッドでFP16 KVの読み出しを共有し、部分的に計算したAttentionを最後に合算する。
- DeepSeekのMoEでQ8活性を使う場合は、Abyssと同じQ8_1の丸めを既定にする。従来の丸めに戻す `--legacy-expert-q8` とトレース項目を追加する。
- DeepSeekで、常駐する残差混合のFP32重みをBF16へ変換し、出力ヘッドとEngramの対応する射影の入力をQ8_1にする。各処理にFP32へ戻すオプションを設け、適用箇所と件数をトレースに記録する。
- R9700で、整列した長いBF16行列積のループを4回分ずつ展開する。FP32の積和と集約の順序を保つ。
- DeepSeekのCLIで、Attentionの入力・出力射影のQ8_1化とGPUのKV保存時のFP16化を対応する経路の既定にする。各処理を個別にFP32へ戻せるようにし、トレースに丸めの設定と適用回数を記録する。
- DeepSeekの残差混合で、GPUが係数を射影している間にCPUで同じ入力のRMSを計算する。
- R9700で長いFP32行列積のループを4回分ずつ展開し、重みと活性値の読み出しを並行に進める。積和と集約の順序を保つ。

- DeepSeekに `--q8-attention-input` を追加。GPU Attentionの入力射影でQ8_1の活性値を使い、`q_a` と `kv` の量子化を共有する。

- DeepSeekに `--fp16-kv` を追加。GPU AttentionのローカルKVと圧縮KVをFP16で保存するオプション。

- DeepSeekに `--q8-attention-output` を追加。通常デコードとprefillで、Q8_0とQ6_KのAttention出力射影にQ8_1の活性値を使うオプション。

- DeepSeekの残差混合で連続した要素をまとめて処理し、CPUのSIMD命令を使えるようにした。各要素のFP32の加算順は維持する。

- R9700のDeepSeekに `--host-expert-file-pages` を追加した。GGUFの登録済みページからVRAMへ直接転送でき、ページを登録できない場合は従来の固定RAMへのコピーに切り替える。

- DeepSeekに `--host-expert-cache-mib N` を追加した。頻度表を使ってexpertを固定RAMに事前配置し、VRAMにない重みをそこから転送する。

- DeepSeekのGPU Attentionで、KVの正規化とキャッシュへの書き込みを1回のカーネル起動で行う。

- DeepSeekのCPUルーターで、全expertのソートを上位6件の選択と並べ替えに置き換えた。同点でも従来と同じ順序を保つ。

- R9700のQ5_Kのwave32経路で、量子化ブロックを復号する際のバイト読み出しを減らす。FP32の加算順序は維持する。

- DeepSeekでEngramの埋め込みを一括展開し、GPU上で続く射影に渡す。ゲート重みは起動時に展開してRAMに保持する。

- DeepSeekで1トークンのexpert計算にルーターのGPU入力を再利用する。複数トークンの場合は、ルーティング表の転送をQ8量子化の前に行う。

- Q8活性を使うexpert積和で、IQ2_XXS・IQ2_XS・IQ2_S・IQ3_XXSの符号を4バイトまとめて復元する。

- R9700のDeepSeekで、通常デコードのAttention射影にwave32を適用する。対象は `q_b` のQ8_0・Q6_Kと、`output_a`・`output_b` のQ6_K。

- R9700でDeepSeekのQ6_K出力ヘッドをwave32で計算する。量子化ブロックから読み出した値を再利用し、FP32の積和と集約の順序を保つ。

- DeepSeekに `--weight-read-threads N` を追加。2 MiB以上の重みを読む並列度を指定できる。従来の `--parallel-weight-reads` は3並列を使う。

- DeepSeekのQ8経路で、キャッシュミスしたexpertのgateとupも、同じ対応形式なら転送後に1回のGPUカーネルで実行する。

- DeepSeekの `--batch-resident-experts` をQ8に対応させた。複数のVRAM常駐expertのgate・up、活性の再量子化、downをそれぞれ1回のGPUカーネル起動にまとめる。

- DeepSeekで、対応するexpertの活性をQ8にして整数積和する方式を既定にした。`--expert-mode q8-skip-weakest` で各層の寄与が最小のrouted expertを1個省き、`--expert-mode fp32` で従来の計算に戻せる。

- R9700で、複数トークンを処理するDeepSeekのexpertのdown射影にもwave32を適用。2トークンで重みの復号結果を共有し、FP32の加算順を保つ。

- DeepSeekの `--resident-experts-first` をprefillと候補検証にも適用。VRAMにあるexpertを先に処理し、各トークンの出力はルーター順で足し合わせる。

- DeepSeekに `--paired-gpu-attention` を追加。prefillと候補検証で2トークン分の射影をまとめ、GPUにある量子化重みの読み込みと復号を共有する。

- DeepSeekに `--ngram-draft` を追加。生成済みのトークン列から続きの候補を探し、複数の候補をまとめてgreedyで検証する。候補が外れた位置以降のKVは参照範囲から除く。

- DeepSeekに `--prefill-chunk` を追加。同じexpertを選んだ入力トークンをまとめ、重みの転送と復号を共有する。トークンごとにルーター順で加算し、位置に応じて読めるKVとEngramの履歴を選ぶ。

- DeepSeekに `--gpu-attention` を追加。QとKVをGPUに保持し、Attentionヘッドの計算から出力射影までをGPUで実行する。全層の射影がVRAMにある場合に使用し、圧縮KVの新規行はCPU側から受け取る。

- DeepSeekの同じ量子化形式の `q_a` と `kv` がVRAMにある層で、2つの行列積を1回のGPU起動にまとめる。`--no-fused-attention-input` で個別の起動と比較できる。

- DeepSeekに `--chain-attention-input` を追加。Attentionの入力側で、`q_a` のRMSNormから `q_b` までをGPU内で実行する。

- DeepSeekのAttentionの内積を4ヘッドずつ計算し、CPUのSIMD命令を使う。各ヘッドのFP32の加算順を保つ。`--no-group-attention-heads` で従来の処理と比較できる。

- DeepSeekに `--batch-resident-experts` を追加。連続して選ばれたVRAM常駐expertのgate・upとdownをまとめて実行し、ルーター順に出力を加算する。

- DeepSeekに `--parallel-attention` を追加。参照するKVが24行以上の層で、Attentionの各ヘッドを3つのCPUワーカーに分けて計算する。各ヘッドのFP32の加算順を保つ。

- R9700の通常およびグループ化した行列積の最終段をwave32で集約する。FP32の加算順を保ち、ブロック全体の同期を減らす。

- DeepSeekに `--parallel-weight-reads` を追加。大きな重みの読み出しにCPUワーカーを3つ使う。expertの先読みを併用すると、gate・up・downを並列に読み出す。

- DeepSeekのAttentionで、`q_a` と `kv` の重みがVRAMにある層は、GPUへの入力転送を共有し、2つの結果をまとめて受け取る。

- DeepSeekのRoPEで、位置と圧縮モードが同じヘッドと層の間で回転係数を再利用する。

- DeepSeekのAttention出力射影をGPU内で続けて計算する。2つの重みがVRAMにある層では、8グループをまとめて処理し、中間結果をGPUから次の射影へ渡す。

- R9700の常駐expertで、融合済みgate・upカーネルの積和をwave32で集約する。FP32の加算順を保ち、ブロック全体の同期を減らす。

- R9700で常駐expertのgate・up行列積と活性化を1回のGPUカーネル起動にまとめる。対象は2つの行列が同じ量子化形式の場合。`--no-fuse-expert-gate-up` で従来の処理に切り替えられる。

- DeepSeekで `--resident-experts-first` を指定すると、同じ層でVRAMにあるexpertを先に計算する。部分出力を保持し、従来と同じ順で合算する。

- DeepSeekで `--expert-read-ahead` を指定すると、同じ層で選ばれた次のexpertの重みを先読みする。先読み用のバッファは起動時に確保する。

- R9700向けに、DeepSeekのexpertのdown行列をwave32で処理する経路を追加。従来のFP32加算順を保ち、`--no-wave32-matvec` で従来の処理へ切り替えられる。

- DeepSeekで `--gpu-router` を指定すると、GPUでexpertの順位を決める。スコアが近いときはCPUで選ぶ。MoEではルーターに渡したGPU上の入力を使い、再転送を省く。

- DeepSeekで `--weight-copy-stream` を指定すると、空き枠や計算済みのexpertキャッシュ枠への転送を専用のGPUストリームで実行する。

- DeepSeekのMoE層で入力を一度だけGPUへ送り、全expertの出力をGPUで順に加算する。ABL1指定時の共有expertへの補正は、従来のCPU処理を同じ順序で適用する。

- DeepSeekのrouted expertキャッシュを、gate・up・downの3行列をまとめて確保する方式に変更。明示的に渡した頻度プロファイルで層ごとの容量と起動時の配置を調整できる。

- DeepSeekの固定重みをVRAMに載せ、routed expertの重みを層別の固定容量キャッシュに保持する。小さなベクトルは起動時に復号してRAMに保持する。キャッシュの有無を切り替えて計測できる。
- DeepSeekのexpertの中間結果をGPUに保持する。転送用の固定RAMバッファを2つ用意し、GPUへの非同期転送中に次の重みを読み出す。

- DeepSeekの重み転送と計算結果に使うGPUバッファを起動時に確保する。推論中は同じ容量のバッファを使い回す。

- DeepSeek V4.1 Flashの実装を独立したモデルモジュールに移した。既存のGPUビルドで引き続き使え、`--no-default-features` で対象モデルを明示してビルドできる。

- DeepSeekのCLIに `--trace` を追加。トークンごとの処理時間、重み読み出し、GPU転送とカーネル実行をJSON Linesで出力する。LinuxではeBPFで重み読み出しの待ち時間も調べられる。
- `--trace-content` を指定した場合は、入力と生成内容もトレースに記録する。

- エンジン名をHayase、実行コマンドを `hayase` に変更。

- DS 1017でAbyssのABL1ベクトルを使えるようにした。`--uncensor` で指定すると、その実行のAttention出力と共有expert出力に適用する。

- R9700でDeepSeek V4.1 Flash 1017のテキスト生成を追加。分割GGUFから必要な重みを読み、量子化ブロックのままGPUに転送する。初版は1系列、128トークンまで。
- `--inspect-gguf` で分割GGUFのアーキテクチャとテンソル型を確認できる。

- Stories260KのCLIにプロンプト入力を追加。引数か標準入力で受け取った文字列を付属の語彙でトークン化し、GPUで続きを生成する。

- R9700でStories260Kを実行できるHIPバックエンドを追加。モデル計算とRustの生成処理はGB10版と共通。

- GB10向けにStories260KのCUDA推論を追加。Rustが重みの読み込みとgreedy生成を担当し、GPUが全層の計算とKVキャッシュの更新を行う。

- Rust CLIを追加。入力にかかわらず `Hello, world!` と仮のトークンID `[1, 2, 3]` を返す。モデル重みの読み込みと推論は行わない。
- `--tokenizer <パス>` を指定すると、ローカルの `tokenizer.json` を使って標準入力のトークンIDを表示する。
- `AGENTS.md` に設計原則、対象機種、検証方法、実機とデータの取り扱いを記載。
