"""Compare two workers on the same lines of text, alternating processes each round.

    python3 bench/ttfa.py TEXTS MODEL.gguf REF.voice.gguf --baseline build/ttfa-base/irodori-cpu \
        --worker build/ttfa/irodori-cpu --frames 8 --rounds 3

The first line warms up each worker before timing the file. Times are in seconds from
writing a request. No audio device is needed. Standard output is JSON Lines, with
one line per worker. The pooled medians and nearest-rank p95s go to stderr.
Use --wav-dir DIR to save each measured response as DIR/ROUND-FRAMES-SEED.wav.

ttfa is receipt of the first decoded PCM. amplitude_onset is the first sample
at 1% of full scale relative to the start of the audio. audible is its playout
time relative to the request, allowing for late chunks but no device delay.
onset retains the original 10 ms RMS measurement.
"""
import argparse
import array
import base64
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep
import wave

from host import cpu_model


def cpu():
    return [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]


def onset(x, rate):
    """First 10 ms window whose RMS exceeds -45 dBFS, measured from the start of PCM."""
    step = rate // 100
    for i in range(0, len(x), step):
        frame = x[i:i + step]
        if sum(v * v for v in frame) > len(frame) * (32768 * 10 ** (-45 / 20)) ** 2:
            return i / rate
    return None


def playback(pcm, rate, arrivals):
    """Start on receipt of the first chunk. Only stalls before the threshold delay it."""
    x = array.array("h", pcm)
    if sys.byteorder != "little":
        x.byteswap()
    # -40 dBFS, or 1% of full scale. Keep the older RMS result for comparison.
    sample = next((i for i, v in enumerate(x) if abs(v) >= 328), None)
    lead = audible = None
    if sample is not None:
        lead = sample / rate
        audible = max(t + (sample - pos) / rate for t, pos in arrivals if pos <= sample)
    return dict(onset=onset(x, rate), amplitude_onset=lead, audible=audible)


def summary(rows):
    result = {}
    for key in ("ttfa", "amplitude_onset", "audible", "onset", "end"):
        values = sorted(row[key] for row in rows if row[key] is not None)
        result[key] = dict(n=len(values), median=median(values) if values else None,
                           p95=values[math.ceil(0.95 * len(values)) - 1] if values else None)
    return result


def synthesize(worker, rate, text, seed, wav_path=None):
    request = dict(type="synthesize", id=str(seed), voice="v", text=text, seed=seed)
    line = (json.dumps(request, ensure_ascii=False) + "\n").encode()
    pcm = bytearray()
    arrivals = []
    start = perf_counter()
    worker.stdin.write(line)
    worker.stdin.flush()
    while True:
        event = json.loads(worker.stdout.readline())
        if event.get("id") != request["id"]:
            raise RuntimeError(event)
        if event["type"] == "end":
            elapsed = perf_counter() - start
            break
        if event["type"] != "chunk" or event["seq"] != len(arrivals):
            raise RuntimeError(event)
        data = base64.b64decode(event["pcm"], validate=True)
        if not data or len(data) % 2:
            raise ValueError("empty or partial sample")
        arrivals.append((perf_counter() - start, len(pcm) // 2))
        pcm.extend(data)
    if len(pcm) != event["samples"] * 2 or not arrivals or event["seed"] != seed:
        raise ValueError("missing samples or unexpected seed")
    # A continuous player must receive every chunk by its first sample's playout time.
    first = arrivals[0][0]
    safe = max(t - pos / rate for t, pos in arrivals)
    margin = min((first + pos / rate - t for t, pos in arrivals[1:]), default=None)
    speech = len(pcm) / (2 * rate)
    if wav_path is not None:
        with wave.open(str(wav_path), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
    return dict(seed=seed, speech=speech, ttfa=first, extra_buffer=safe - first, min_margin=margin,
                **playback(pcm, rate, arrivals), end=elapsed, rtfx=speech / elapsed, stages=event["stages"],
                arrivals=arrivals, sha256=hashlib.sha256(pcm).hexdigest())


def measure(command, texts, idle, wav_dir, prefix):
    host_cpu = cpu_model()
    before = cpu()
    start = perf_counter()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            ready = json.loads(worker.stdout.readline())
            loaded = perf_counter() - start
            if ready["type"] != "ready":
                raise RuntimeError(ready)
            rate = ready["model"]["sample_rate"]
            warm = synthesize(worker, rate, texts[0], 0)
            rows = []
            for i, text in enumerate(texts):
                sleep(idle)
                path = wav_dir / f"{prefix}-{i}.wav" if wav_dir else None
                rows.append(synthesize(worker, rate, text, i, path))
        finally:
            worker.stdin.close()
        _, status, usage = os.wait4(worker.pid, 0)
        worker.returncode = os.waitstatus_to_exitcode(status)
        peak = usage.ru_maxrss / 1024
        if worker.returncode != 0:
            raise RuntimeError("worker failed")
    delta = [a - b for a, b in zip(cpu(), before)]
    return dict(cpu=host_cpu, rate=rate, load=loaded, warmup=warm, results=rows, summary=summary(rows),
                peak_mib=peak, steal=delta[7] / max(1, sum(delta)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", type=Path)
    parser.add_argument("model")
    parser.add_argument("voice")
    parser.add_argument("--baseline", default="build/irodori-cpu")
    parser.add_argument("--worker", default="build/irodori-cpu")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--idle", type=float, default=0)
    parser.add_argument("--wav-dir", type=Path)
    args = parser.parse_args()
    texts = [line.strip() for line in args.texts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts or args.rounds < 1 or args.frames < 1 or not math.isfinite(args.idle) or args.idle < 0:
        parser.error("give nonempty texts, positive rounds and frames, and a nonnegative idle time")
    options = ["worker", args.model, "--add-voice", "v=" + args.voice, "--precision", "int8", "--threads", "2"]
    if args.wav_dir:
        args.wav_dir.mkdir(parents=True, exist_ok=True)
    reference = None
    pooled = {0: [], args.frames: []}
    for r in range(args.rounds):
        for frames, command in [(0, [args.baseline] + options),
                                (args.frames, [args.worker] + options + ["--codec-chunk-frames", str(args.frames)])]:
            run = measure(command, texts, args.idle, args.wav_dir, f"{r + 1}-{frames}")
            print(json.dumps(dict(round=r + 1, frames=frames, **run)), flush=True)
            pooled[frames].extend(run["results"])
            hashes = [(run["rate"], row["sha256"]) for row in run["results"]]
            if reference is None:
                reference = hashes
            if hashes != reference or run["warmup"]["sha256"] != reference[0][1]:
                raise RuntimeError("PCM mismatch")
    for frames, rows in pooled.items():
        print(json.dumps(dict(frames=frames, summary=summary(rows))), file=sys.stderr)


if __name__ == "__main__":
    main()
