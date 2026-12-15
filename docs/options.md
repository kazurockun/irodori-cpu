# オプション

## コマンドのオプション

`say` と `worker` の起動時に指定します。

| オプション | 意味 |
|---|---|
| `--threads N` | 計算に使うスレッドの数。既定は論理 CPU の数。CPU の使える量が制限されている環境では、少なくすると速くなる |
| `--precision f32\|bf16\|int8` | DiT と codec の行列の積を計算する精度。既定は `f32`(下の「精度」を参照) |
| `--add-voice NAME=FILE` | `worker` で使う声を voice file から登録する。何度でも指定できる |
| `--codec-chunk-frames N` | `worker` で、音声を復元しながら受け取る実験用の設定。正の整数で区切りの長さを決める。1フレームは40 ms。[受け取り方](worker.md#答え) |
| `--idle-release-seconds N` | 既定の `resident` モードで、`worker` が音声の復元に使う作業領域を残す秒数。0から2147483までの整数で、既定は2。0で解放を止める。[待機中のメモリ](worker.md#リクエスト) |
| `--voice FILE\|none` | `say` で使う声。`none` は声をモデルに任せる |
| `--text TEXT`、`-o OUT.wav` | `say` が読むテキストと、書き出す WAVE ファイル |

MODEL には `.gguf` のファイルのパスか、`irodori-tts-v5-mf`、`irodori-tts-v5` の名前を渡します。名前には `:q8_0`(既定)か `:f16` を付けられます。名前で渡したモデルがまだなければ、最初に取ってきます。

`voice` のオプションは次のとおりです。

| オプション | 意味 |
|---|---|
| `--lufs X` | 参照音声の音量を X LUFS にそろえる。既定はモデルの値(-16) |
| `--keep-loudness` | 音量をそろえず、録音のまま使う。ピークが1を超える場合だけ下げる |
| `--model MODEL` | codec を読むモデル。既定は `irodori-tts-v5-mf`。2つのモデルは同じ codec を使うので、どちらで作った voice file も両方で使える |

参照音声は WAVE(16、24、32ビットの整数か32ビットの浮動小数点)で、サンプリングレートとチャンネル数は問いません。1本は120秒まで、複数を渡すとつないで1つの声にし、合計も120秒までです。

## メモリを節約する

この作業版をビルドして、`say` または `worker` の起動時に環境変数 `IRODORI_MEMORY_MODE=low` を指定します。既定の `resident` モードに戻すには、この指定を外して起動し直します。互換用の `IRODORI_LOW_MEMORY=1` を設定している場合は、その指定も外してください。

```sh
IRODORI_MEMORY_MODE=low build/irodori-cpu worker irodori-tts-v5-mf \
  --threads 2 --precision int8 --codec-chunk-frames 64
```

`low` では必要な重みを順に読み込み、使い終わると解放します。待機中のメモリを節約できますが、文ごとに重みを用意する時間がかかります。長い文では音声の復元にもメモリを使います。ピークを抑えるには、上の例のように `worker` で[区切って復元](worker.md#答え)します。一括で復元するには `--codec-chunk-frames 64` を外します。

2026年12月15日に Muse の AMD EPYC 9D25 で、雪の声を使って測りました。v5-Small-MF の Q8_0、`int8`、2スレッド、4ステップ、seed 42 で、各条件の3回の中央値です。ピークは `worker` の起動からの最大 RSS、待機時は合成終了の2.5秒後の RSS です。

| 音声の長さ | 復元方法 | resident のピーク | low のピーク | resident の待機時 | low の待機時 |
|---|---|---|---|---|---|
| 2.16秒 | 一括 | 844.8 MiB | 406.3 MiB | 750.1 MiB | 30.8 MiB |
| 9.40秒 | 一括 | 1,164.0 MiB | 524.6 MiB | 751.2 MiB | 31.6 MiB |
| 25.76秒 | 一括 | 1,893.7 MiB | 1,257.3 MiB | 762.1 MiB | 34.0 MiB |
| 25.76秒 | 64フレームずつ | 未測定 | 452.8 MiB | 未測定 | 31.2 MiB |

この3文では両モードの WAV がバイト単位で一致しました。長文を64フレームずつ復元した場合も同じでした。2.16秒分の合成には、起動時間を除いて `resident` で0.96秒、`low` で1.96秒かかりました。

`low` モードのパッチ `irodori-400mb-low.patch` を共有してくださった gelmanes さんに感謝します。上流の v0.1.7 に `9394eba` を加えた版向けのパッチを YUKI-VOICE に移植しました。移植時の実測と差分は `MEASURE-2026-12-15.md` とその付録の `log/port.patch` に記録しています。

## リクエストのオプション

speech.cpp の Irodori-TTS と同じ名前、同じ範囲です。`worker` ではリクエストの JSON の項目として、`say` と `worker` のコマンドラインでは `--steps 8` のようにハイフンでつないだ名前で渡します。コマンドラインの値は、すべてのリクエストの既定値になります。各項目の意味と既定値は speech.cpp の [Irodori-TTS のページ](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models/irodori-tts.md)にあります。既定値はモデルのファイルに書かれた公式の値を使います。

両方のモデルが受け付けるもの:

| 名前 | 意味 |
|---|---|
| `voice` | `none` か、登録した声の名前 |
| `seed` | 乱数の種。指定しなければ毎回変わり、`end` の行で使った値を返す |
| `steps` | サンプリングのステップ数 |
| `speed`、`seconds`、`duration_scale` | 話す速さ、長さの指定、予測した長さの倍率 |
| `instructions` | 話し方の指示(例: 「明るく元気な話し方」) |
| `keep_tail`、`tail_window_size`、`tail_std_threshold`、`tail_mean_threshold` | 音声の末尾の無音を切る処理 |
| `language` | `auto` か `ja` |

v5-Small だけが受け付けるもの:

| 名前 | 意味 |
|---|---|
| `voice_caption` | `voice` が `none` のときに、声を言葉で指定する(例: 「落ち着いた低い声の中年男性」) |
| `cfg_scale_text`、`cfg_scale_speaker`、`cfg_scale_instructions`、`cfg_scale_voice_caption`、`cfg_scale_tag` | guidance の強さ。0にするとその条件の guidance を止める |
| `cfg_guidance_mode` | `independent` か `alternating` |
| `cfg_min_t`、`cfg_max_t`、`cfg_min_t_instructions`、`cfg_min_t_voice_caption`、`cfg_min_t_tag` | guidance をかける時刻の範囲 |
| `truncation_factor`、`rescale_k`、`rescale_sigma`、`sway_coeff` | ノイズの切り詰め、速度の補正、ステップの配置 |
| `speaker_uncond_mode`、`speaker_kv_scale`、`speaker_kv_min_t`、`speaker_kv_max_layers` | 話者の条件の扱い |

受け付けないオプションを渡すと、`unsupported` のエラーになります。型が違えば `invalid_argument`、範囲の外なら `out_of_range` です。前の音声の続きを話させる `original_text` は、irodori-cpu では受け付けません。

## 精度

`--precision` は起動時に1つ選びます。テキストと caption のエンコーダ、話者のエンコーダ、長さの予測は、精度を下げると公式との差が大きくなるので、どの精度でも `f32` で計算します。

参照音声から作った voice file を読み込むときだけ、話者のエンコーダを用意します。すべての声を読み込むと、このエンコーダを解放します。caption のエンコーダは、声や話し方を初めて言葉で指定したときに読み込みます。

| 精度 | 計算 | 必要な命令 | 向いている用途 |
|---|---|---|---|
| `f32` | ファイルの重みのまま(F16 は半精度のまま)、積を float32 で足す | AVX-512F/BW/VL | 公式の実装にいちばん近い音声がほしいとき |
| `bf16` | 重みと入力を BF16 に丸め、積を float32 で足す | AVX512_BF16 | 速さと品質の両方がほしいとき |
| `int8` | 重みは出力チャンネルごと、入力はフレームごとに1つのスケールで8ビットにし、積を整数で足す | AVX512_VNNI | いちばん速く、メモリも少なくしたいとき |

`bf16` と `int8` の音声は、`f32` と波形が一致しません。積の丸めがサンプリングの道筋を変えるので、同じ文を別のテイクで読んだような音声になります。音声認識で聞き取らせた CER は、どの精度でもほぼ同じでした([accuracy.md](accuracy.md))。

Q8_0 のファイルはどの精度でも読めます。`int8` ではその値を出力チャンネルごとのスケールで8ビットに丸め直し、`f32` では半精度に直して計算します。
