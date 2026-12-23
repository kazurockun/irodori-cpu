# worker のプロトコル

`irodori-cpu worker MODEL` は、標準入力から JSON を1行に1つずつ読み、標準出力に1行に1つずつ答えます。形式は speech.cpp の `speech worker` の音声合成と同じです。動作の記録は標準エラー出力に書きます。

## 起動したとき

モデルを読み終えると、`ready` の行を1つ書きます。

```json
{"type":"ready","protocol":4,"defaults":{"steps":8},"model":{"name":"Irodori-TTS-v5-Small-MF","sample_rate":48000,"voices":["me","none"],"low_memory":false,"precision":"int8","parallel":1,"options":[{"name":"steps","type":"int","default":4,"minimum":1,"maximum":2147483647},...]}}
```

`defaults` はコマンドラインで指定したリクエストのオプション、`voices` は使える声の名前、`low_memory` は `--low-memory` を付けて起動したかどうか、`linger` は `--linger` の秒数、`idle_budget_mib` は `--idle-budget-mib` の値 (なければ0)、`precision` は `--precision` の値、`parallel` は `--parallel` の値です。`options` は、このモデルが受け付けるリクエストのオプションの名前、型(`string`、`int`、`float`、`bool`)、既定値、範囲(`minimum` か `exclusive_minimum` と `maximum`)、選択肢(`choices`)の一覧で、speech.cpp のモデル情報と同じ形です。モデルを読めなかったときやコマンドラインのオプションが受け付けられないときは、`ready` の代わりに `fatal` の行を書いて終わります。

```json
{"type":"fatal","error":{"code":"unsupported","option":"voice_caption","message":"..."}}
```

## リクエスト

```json
{"type":"synthesize","id":"1","text":"こんにちは。","voice":"me","seed":3,"instructions":"明るく元気な話し方"}
```

`id`(文字列)、`text`、`voice` が必要で、ほかの項目は [options.md](options.md) のリクエストのオプションです。リクエストは受け取った順に1つずつ処理します。合成しているあいだに届いた行は、`status`、`set_budget`、`release` も含めて、その合成が終わるまで答えません。`--parallel N` で起動すると、受け取った順に N 個まで同時に合成し、終わったものから答えます。答えは `id` で対応づけてください。

`text` は、ふつうは1回で合成します。長すぎて1回では合成できないときは、行ごとに段落として分け、さらに文に分けて、文ごとに同じ乱数の種で合成します。分けたあとの途中で失敗すると、それまでの `chunk` を送ったあとに `error` の行が届くことがあります。`error` を受け取ったら、その id の音声はすべて捨ててください。文と文のあいだには0.3秒、段落のあいだには0.7秒の無音を入れます。1文でも長すぎるときは、真ん中にいちばん近い読点で2つに分けます。読点がなければ空白で分けます。分けた音声は、間を空けずにつなぎます。`voice` が `none` だと分けた部分ごとに声が変わってしまうので、分ける必要がある文章は `invalid_argument` で断ります。`{"type":"cancel","id":"1"}` は、chunk を受け取っている途中のリクエストだけを取り消します(下の「前の音声の続きを話す」を参照)。それ以外の `cancel` は読み飛ばします。`{"type":"info","id":"2"}` には、`ready` と同じ `defaults` と `model` を入れた `end` の行で答えます。

`{"type":"warm","id":"3","codec_decoder":"w384-48k"}` は、次の `synthesize` で使う段階を、テキストが届く前に用意します。`--low-memory` では長さの予測、DiT、指定した decoder(省略するとコマンドラインの既定)を作り、`--linger` の秒数だけ持ちます(`--linger` も `--idle-budget-mib` もないと断ります。予算だけのときは、予算の範囲まで作って持ち続けます)。常駐では、まだ作っていない蒸留 decoder だけを作ります。用意できると `{"type":"end","id":"3","seconds":0.35}` で答えます。返答の文を作り始める前に送れば、最初の文から重みの並べ直しを待たずに済みます。`--parallel` が2以上のときは断ります。

`{"type":"status","id":"4"}` は、待機中のメモリー予算の状態を `end` の行で答えます。`budget_mib` は設定した予算、`base_mib` は待機時の基礎分、`cap_bytes` は持ち続ける量の上限、`retained_bytes` と項目別の `retained` は現在の会計、`rss_bytes` はプロセスの RSS、`burst` は `--linger` で段階全体を持っているかどうかです。`{"type":"set_budget","id":"5","mib":64}` は予算を変更します。下げる場合はその場で手放し (burst の最中はその終わり)、上げる場合は次の文まで何も作りません。`mib` が0だと通常の `--low-memory` に戻り、`predict` の結果も捨てます。`{"type":"release","id":"6","scope":"full"}` は、`predict` の結果も含めて持ち続けているものをすべて手放します (予算の設定は残ります)。常駐では `predict` の結果だけを捨てます。`scope` が `budget` (省略時) なら予算の範囲まで戻します。どちらも burst を終わらせます。メモリーが圧迫されたときに外のスクリプトから送る使い方を想定しています。自動で圧迫を監視することはしません。`--parallel` が2以上のときは断ります。

`{"type":"predict","id":"7","text":"...","voice":"me"}` は発話量コントロールのための長さ予測です。テキストのエンコードと Duration 予測だけを実行し、`end` の行で `tokens`、`predicted_frames` (予測の合計)、`frames` と `seconds` (長さのオプションを適用した値)、トークンごとの `token_frames` と、正規化後のテキストにおける各トークンのバイト範囲 `token_spans`、`normalized` を答えます。60秒を超える予測も断らずに返します (分割の計画に使えるように)。モデルが話せる最短(0.5秒、13フレーム)に満たない長さは、`synthesize` と同じように断ります。`original_text` は受け付けません。結果は1件だけ保持され、同じテキスト・声・キャプション・スタイル・長さのオプションの `synthesize` が続くと、エンコードと予測を再利用します (`end` の行に `prepared_hit` が付きます。音声は再利用なしと同一です)。`cache_bytes` は保持した結果の大きさです。予算に収まらないときは保持せず、`cache_bytes` は0になります。`release` の `full` と、`mib` が0の `set_budget` で保持は捨てられます。`--parallel` が2以上のときは断ります。

### 1回に作る量を抑える

長い文章を1回で合成すると、長さに応じてピークのメモリーが増えます。`synthesize` に `max_frames` か `target_peak_mib` のどちらかを付けると、文や読点で区切った区間ごとに合成し、`segment_pause_ms` の無音でつなぎます。

| 項目 | 内容 |
|---|---|
| `max_frames` | 1区間の長さの目標。単位は音声のフレームで、25フレームが1秒。モデルが話せる最短の13以上。1450を超える値は1450として扱う |
| `target_peak_mib` | 作っているあいだのピーク RSS の目標。単位は MiB で、350以上。実測(ピーク ≒ 339 MiB + 1秒あたり1.85 MiB、`--low-memory`、`--transpose-on-use`、`--parallel-pack`、`--prepack` を併用、2026年12月18日)から1区間のフレーム数に換算する |
| `segment_pause_ms` | 区間のあいだの無音。単位はミリ秒で、0から10000まで。既定は300。上の2つのどちらかと一緒に使う |

どちらも目標で、上限の保証ではありません。区間の長さは、文章全体での予測をもとに決めますが、合成するときに区間だけで予測し直すので、少し前後します。タグの途中や閉じ括弧の前では切らないので、切れる場所のない長い部分は目標を超えることがあります。`speed` や `duration_scale` を付けたときは、短すぎて話せない区間を隣とつなぐので、そこでも超えることがあります。

長い文章の初めのほうは、最初の音声を早く返すために、全体を予測する前に文字数から長さを見積もって区切ります。数字、英字、タグのある区間からは予測を使います。

`end` の行には、使った上限の `max_frames`、区間の数 `segments`、計画した長さの合計 `predicted_frames`、区間ごとの計画 `segment_frames`、実際の長さ `segment_actual_frames`(無音を除く)、計画が文字数からの見積もりかどうか `segment_estimated` が付きます。計画の値は `speed` と `duration_scale` を反映したものです。`predict` の `predicted_frames` は、反映する前の値です。

区間のあいだの無音は、次の区間の音声ができてから送ります。途中の区間で失敗すると、それまでの音声を送ったあとに `error` の行が届きます。その id の音声はすべて捨ててください。

`seconds`、前の音声の続き、2以上の `--parallel` とは一緒に使えません。声が `none` で2区間以上になる文章も断ります。`--linger` で持っている重みは、区間ごとのメモリーを抑えるために手放します。

## 前の音声の続きを話す

前の音声と、その音声で話している言葉を渡すと、同じ声と話し方で `text` を続けて話します。speech.cpp の worker と同じく、前の音声を `chunk` の行で送ってから、同じ id の `synthesize` の行に `sample_rate` と `original_text` を加えます。

```json
{"type":"chunk","id":"1","seq":0,"pcm":"..."}
{"type":"chunk","id":"1","seq":1,"pcm":"..."}
{"type":"synthesize","id":"1","text":"夕方からは晴れるそうです。","voice":"me","sample_rate":48000,"original_text":"今日は朝から雨が降っていました。"}
```

`pcm` は16ビット符号付き、リトルエンディアン、モノラルのサンプルを base64 にしたもので、`seq` は0から順に数えます。`sample_rate` は前の音声のサンプリングレートで、モデルのサンプリングレートと違っていてもかまいません。chunk の行と synthesize の行のあいだに、ほかの id のリクエストを送ってもかまいません。

前の音声は、続きと合わせて60秒に収まるように古いほうから削って使います。削った部分の言葉も `original_text` からモデルが読むので、続きを話さずに前の言葉を繰り返すことがあります。長い録音を渡すときは、続きと合わせて60秒に収まるように最後の何文かを切り出し、その部分の言葉だけを `original_text` に入れてください。続きの長さは59秒までです。

続きの長さは、speech.cpp と同じく、前の言葉と新しい言葉をつないで予測した長さから、前の言葉だけで予測した長さを引いて決めます。前の音声と続きが60秒に近いとこの差が短くなりすぎるので、新しい言葉だけで予測した長さより短くはしません。

前の音声は codec のエンコーダで読み直すので、長いほど時間がかかります。`end` の行の `stages` では、その時間が `history` に入ります。続きを話すための重みは最初の続きのときに読み込み、そのあとも持っておきます。`int8` でおよそ 200 MiB です。`--parallel` では、続きを話した合成ごとに重みを持つので、その数だけ増えます。`--low-memory` のときは、使い終わったら手放します。`text` が長すぎて分けて合成するときは、最初の部分だけが前の音声の続きになります。

`original_text` があって chunk がないとき、chunk があって `original_text` や `sample_rate` がないときは、`invalid_argument` で断ります。`seq` の順番が違う chunk や、`pcm` が base64 でない chunk も `invalid_argument` で断ります。断ったリクエストのそのあとの chunk と synthesize には答えません。`seq` が0の chunk を送ると、同じ id で新しいリクエストを始められます。chunk を受け取っている途中のリクエストは `cancel` で取り消せて、`cancelled` の行で答えます。synthesize の行が来る前に標準入力が閉じたときは、そのリクエストに `error` で答えます。

## 答え

音声は `chunk` の行で送ります。文全体のサンプリングが終わると、codec ができたところから順に、1行に1秒分(48000サンプル)まで入れて送ります。そのため、最初の音声は文全体ができる前に届きます。`pcm` は16ビット符号付き、リトルエンディアン、モノラルのサンプルを base64 にしたもので、サンプリングレートは `ready` の `sample_rate` です。

```json
{"type":"chunk","id":"1","seq":0,"pcm":"..."}
{"type":"end","id":"1","seed":3,"samples":91200,"stop":"complete","frames":48,"text_seconds":0.05,"sampling_seconds":0.31,"codec_seconds":0.62,"stages":{...}}
```

`end` は、使った乱数の種、サンプル数、各段階にかかった時間を返します。リクエストを処理できなかったときは、`chunk` と `end` の代わりに `error` の行を1つ書き、次のリクエストを待ちます。

```json
{"type":"error","id":"1","error":{"code":"invalid_argument","option":"voice","message":"no voice named you was added"}}
```

`code` は speech.cpp と同じで、`invalid_argument`(型や選択肢が違う)、`out_of_range`(範囲の外)、`unsupported`(このモデルや irodori-cpu が受け付けない)、`internal`(それ以外)のいずれかです。`option` はエラーの原因になった項目の名前です。chunk を受け取っている途中のリクエストと同じ id で `info` などほかの行を送ると、`id` のない `error` の行で断ります。
