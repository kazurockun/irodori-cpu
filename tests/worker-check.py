"""Check startup options, worker recovery and range decoding on local v5 files.

    python3 tests/worker-check.py build/irodori-cpu MF.gguf [RF.gguf]
"""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess


def worker(model, args, requests=(), *, mode=None, legacy=None, expect=None):
    env = os.environ.copy()
    for name, value in (("IRODORI_MEMORY_MODE", mode), ("IRODORI_LOW_MEMORY", legacy)):
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    lines = []
    for i, options in enumerate(requests):
        req = dict(type="synthesize", id=str(i), text="今日はいい天気ですね。", voice="none", seed=42)
        lines.append(json.dumps({**req, **options}) + "\n")
    result = subprocess.run([cli.binary, "worker", model, "--threads", "2", "--precision", "int8", *args],
                            input="".join(lines), capture_output=True, text=True, env=env, timeout=180)
    messages = iter(map(json.loads, result.stdout.splitlines()))
    hello = next(messages)
    if expect is None:
        assert result.returncode and hello["type"] == "fatal", hello
        assert (hello["error"]["code"], hello["error"]["option"]) == ("invalid_argument", "memory_mode"), hello
        return
    assert result.returncode == 0 and hello["type"] == "ready", result.stderr
    assert hello["memory_mode"] == expect and hello["defaults"] == {}, hello
    assert f"memory_mode={expect}" in result.stderr, result.stderr
    replies = []
    for i in range(len(lines)):
        pcm = bytearray()
        sizes = []
        for msg in messages:
            assert msg["id"] == str(i)
            if msg["type"] == "error":
                assert not pcm
                replies.append((msg["error"]["code"], msg["error"]["option"]))
                break
            if msg["type"] == "end":
                assert len(pcm) == 2 * msg["samples"] > 0
                replies.append((bytes(pcm), sizes))
                break
            assert msg["type"] == "chunk" and msg["seq"] == len(sizes)
            part = base64.b64decode(msg["pcm"], validate=True)
            pcm += part
            sizes.append(len(part) // 2)
        else:
            raise AssertionError("worker ended without a response")
    assert next(messages, None) is None
    return replies


def check():
    for flag in ("--memory-mode", "--memory-mode=", "--memory-mode=other"):
        worker(cli.mf, [flag])
    worker(cli.mf, [], mode="other", legacy="1")
    worker(cli.mf, [], legacy="other")
    worker(cli.mf, [], legacy="1", expect="low")
    worker(cli.mf, ["--memory-mode=low"], mode="resident", expect="low")
    worker(cli.mf, ["--memory-mode", "resident"], mode="low", legacy="1", expect="resident")
    # 64 frames plus a partial frame. The implicit split must preserve the worker's one-second lines.
    request = dict(seconds=2.57, keep_tail=True)
    whole, = worker(cli.mf, [], [request], expect="resident")
    assert whole[1] == [48000, 48000, int(2.57 * 48000) - 96000]
    streamed, = worker(cli.mf, ["--codec-chunk-frames", "64"], [request], mode="resident", legacy="1", expect="resident")
    assert streamed[0] == whole[0] and streamed[1][-1] == int(2.57 * 48000) - 64 * 1920
    invalid, too_long, recovered = worker(cli.mf, [], [dict(speed=0), dict(duration_scale=1000), request],
                                          mode="low", legacy="0", expect="low")
    assert invalid == ("out_of_range", "speed")
    assert too_long == ("out_of_range", "duration_scale")
    assert recovered == whole
    print("startup options, MF errors, recovery and PCM across frame boundaries ok", flush=True)
    if cli.rf:
        errors = [dict(speaker_uncond_mode="noise"), dict(rescale_k=1),
                  dict(cfg_min_t=0.8, cfg_max_t=0.2), dict(steps=4, sway_coeff=100)]
        for mode in ("low", "resident"):
            replies = worker(cli.rf, ["--memory-mode", mode], errors + [dict(seconds=0.6, steps=2)], expect=mode)
            assert replies[:-1] == [("invalid_argument", "speaker_uncond_mode"), ("invalid_argument", "rescale_sigma"),
                                    ("invalid_argument", "cfg_min_t"), ("out_of_range", "sway_coeff")], replies[:-1]
            assert isinstance(replies[-1][0], bytes)
            print("RF errors and recovery ok", mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("mf", type=Path)
    parser.add_argument("rf", type=Path, nargs="?")
    cli = parser.parse_args()
    for path in (cli.mf, cli.rf):
        if path and (not path.is_file() or path.suffix != ".gguf"):
            parser.error(f"expected a local .gguf file, got {path}")
    check()
