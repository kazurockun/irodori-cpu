"""The CER of a worker's speech as a recognizer hears it, as speech-bench scores its TTS runs: each of speech-bench's
Japanese sentences (prompts/speak-ja-JP.json) spoken with seeds 1 and 2 in the voice `v`, heard by speech.cpp's
qwen3-asr-1.7b, both texts folded as speech-bench's heardText() folds them (NFKC, lower case, kanji numerals in
digits, a long vowel mark as its vowel, no punctuation, symbols or spaces), and the edit distance of each, at most the
sentence's length, summed over the sentences' lengths.

    python3 bench/cer.py PROMPTS.json OUT_DIR -- COMMAND...

COMMAND starts the worker with the voice `v`. SPEECH names speech.cpp's command (`speech` on PATH unless given). The
WAVs and heard.jsonl stay in OUT_DIR; it prints one JSON line per sentence and take, then the CER.
"""
import base64
import json
import os
import re
import subprocess
import sys
import unicodedata
import wave

from host import cpu_model

prompts_path, out = sys.argv[1], sys.argv[2]
command = sys.argv[sys.argv.index("--") + 1:]
prompts = json.load(open(prompts_path, encoding="utf-8"))["prompts"]
os.makedirs(out, exist_ok=True)

worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
ready = json.loads(worker.stdout.readline())
if ready["type"] != "ready":
    sys.exit(f"the worker did not start: {ready}")
rate = ready["model"]["sample_rate"]
takes = []
for p in prompts:
    for seed in (1, 2):
        name = f"{p['id']}-s{seed}"
        worker.stdin.write(json.dumps({"type": "synthesize", "id": name, "text": p["text"], "voice": "v", "seed": seed}, ensure_ascii=False) + "\n")
        worker.stdin.flush()
        pcm = b""
        while True:
            answer = json.loads(worker.stdout.readline())
            if answer.get("id") != name:
                continue
            if answer["type"] == "chunk":
                pcm += base64.b64decode(answer["pcm"])
            elif answer["type"] == "end":
                break
            elif answer["type"] != "progress":
                sys.exit(f"{name}: {answer}")
        path = os.path.join(out, name + ".wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm)
        takes.append((p["text"], path))
worker.stdin.close()
worker.wait()

speech = os.environ.get("SPEECH", "speech")
heard = subprocess.run([speech, "asr", "qwen3-asr-1.7b", "--language", "ja", "--format", "json", *[t[1] for t in takes]],
                       check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8").stdout
with open(os.path.join(out, "heard.jsonl"), "w", encoding="utf-8") as f:
    f.write(heard)
texts = {json.loads(line)["file"]: json.loads(line)["text"] for line in heard.splitlines() if line.strip()}

DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
UNITS = {"十": 10, "百": 100, "千": 1000}


def kanji_section(run):
    if not any(c in UNITS for c in run):
        return "".join(str(DIGITS[c]) for c in run)
    total = digit = 0
    for c in run:
        if c in UNITS:
            total += (digit or 1) * UNITS[c]
            digit = 0
        else:
            digit = DIGITS.get(c, 0)
    return str(total + digit)


def numerals(text):
    return re.sub("[〇零一二三四五六七八九十百千万億兆]+",
                  lambda m: "".join(p if p in ("", "万", "億", "兆") else kanji_section(p) for p in re.split("([万億兆])", m.group(0))), text)


ROWS = ["あぁかがさざただなはばぱまやゃらわゎ", "いぃきぎしじちぢにひびぴみりゐ", "うぅくぐすずつづぬふぶぷむゆゅるゔ", "えぇけげせぜてでねへべぺめれゑ",
        "おぉこごそぞとどのほぼぽもよょろを"]


def long_vowels(text):
    read = ""
    for c in text:
        if c != "ー" or not read:
            read += c
            continue
        before = ord(read[-1])
        katakana = 0x30A1 <= before <= 0x30F6
        kana = chr(before - 0x60) if katakana else read[-1]
        row = next((i for i, r in enumerate(ROWS) if kana in r), -1)
        read += c if row < 0 else ("アイウエオ" if katakana else "あいうえお")[row]
    return read


def folded(text):
    t = long_vowels(numerals(unicodedata.normalize("NFKC", text).lower()))
    return [c for c in t if unicodedata.category(c)[0] not in "PSZ" and not c.isspace() and c not in "'’"]


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i]
        for j in range(1, len(b) + 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a[i - 1] != b[j - 1])))
        previous = current
    return previous[-1]


errors = length = 0
for text, path in takes:
    said, got = folded(text), folded(texts.get(path, ""))
    e = min(distance(said, got), len(said))
    errors += e
    length += len(said)
    print(json.dumps({"file": os.path.basename(path), "errors": e, "length": len(said), "heard": texts.get(path, "")}, ensure_ascii=False))
print(json.dumps({"cpu": cpu_model(), "takes": len(takes), "errors": errors, "length": length, "cer": round(100 * errors / length, 2)}))
