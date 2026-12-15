# worker のプロトコル

`irodori-cpu worker MODEL` は、標準入力から JSON を1行に1つずつ読み、標準出力に1行に1つずつ答えます。形式は speech.cpp の `speech worker` の音声合成と同じです。動作の記録は標準エラー出力に書きます。

## 起動したとき

モデルを読み終えると、`ready` の行を1つ書きます。

```json
{"type":"ready","protocol":4,"memory_mode":"resident","defaults":{"steps":8},"model":{"name":"Irodori-TTS-v5-Small-MF","sample_rate":48000,"voices":["me","none"]}}
```

`memory_mode` は起動時に選んだ[メモリの使い方](options.md#メモリを節約する)で、`resident` か `low` です。標準エラー出力にも記録します。`defaults` はコマンドラインで指定したリクエストのオプション、`voices` は使える声の名前です。モデルを読めなかったときやコマンドラインのオプションが受け付けられないときは、`ready` の代わりに `fatal` の行を書いて終わります。

```json
{"type":"fatal","error":{"code":"unsupported","option":"voice_caption","message":"..."}}
```

## リクエスト

```json
{"type":"synthesize","id":"1","text":"こんにちは。","voice":"me","seed":3,"instructions":"明るく元気な話し方"}
```

`id`(文字列)、`text`、`voice` が必要で、ほかの項目は [options.md](options.md) のリクエストのオプションです。リクエストは受け取った順に1つずつ処理します。`{"type":"cancel","id":"1"}` は読み飛ばします。

既定の `resident` モードでは、続けて読み上げるときに前の文で使った作業用のメモリを再利用します。入力が2秒途切れると、音声の復元に使う作業領域を解放します。モデルの重みと登録した声はそのまま残ります。

待ち時間は起動時に `--idle-release-seconds 5` のように秒数で指定します。0にすると待機中も作業領域を残します。次の文で確保し直す手間を省けますが、その分メモリを使います。一括で復元するときも、区切って復元するときも同じ設定です。

[`low` モード](options.md#メモリを節約する)では、`--idle-release-seconds` の値にかかわらず、1文の復元が終わるとすぐに作業領域を解放します。登録した声は引き続き使えます。

## 答え

既定では、1文の音声をすべて復元してから、`chunk` の行で1秒分(48000サンプル)ずつ送ります。`pcm` は16ビット符号付き、リトルエンディアン、モノラルのサンプルを base64 にしたもので、サンプリングレートは `ready` の `sample_rate` です。

実験用の `--codec-chunk-frames 8` を付けて起動すると、1文のサンプリングが終わった後、先頭から8フレーム(320 ms)分ずつ復元してすぐに送ります。端数が出るときは最後の区間が短くなります。25フレームを超える区間も1行は最長1秒です。リクエストは同じ `synthesize` を使います。

再生側は `end` を待たずに、`seq` の順に音声をつなげます。区切りに無音を足す必要はありません。短く区切ると最初の音声が早く届く一方、境界付近の計算が増えます。再生が途切れるときは再生前に数行分をためてください。再生中も標準出力を読み続けます。この設定では `codec_seconds` に送信の待ち時間も含みます。

```json
{"type":"chunk","id":"1","seq":0,"pcm":"..."}
{"type":"end","id":"1","seed":3,"samples":91200,"stop":"complete","frames":48,"text_seconds":0.05,"sampling_seconds":0.31,"codec_seconds":0.62,"stages":{...}}
```

`end` は、使った乱数の種、サンプル数、各段階にかかった時間を返します。リクエストを処理できなかったときは、`end` の代わりに `error` の行を1つ書き、次のリクエストを待ちます。復元の途中でエラーが起きた場合は、その `id` の音声が途中で終わります。

```json
{"type":"error","id":"1","error":{"code":"invalid_argument","option":"voice","message":"no voice named you was added"}}
```

`code` は speech.cpp と同じで、`invalid_argument`(型や選択肢が違う)、`out_of_range`(範囲の外)、`unsupported`(このモデルや irodori-cpu が受け付けない)、`internal`(それ以外)のいずれかです。`option` はエラーの原因になった項目の名前です。
