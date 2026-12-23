"""Run with python3 tests/control-check.py build/irodori-cpu MODEL.gguf VOICE.gguf.

Checks what the worker keeps between requests and how it speaks under max_frames and target_peak_mib. A prediction is
reused by the same request alone, and gone after a full release or a budget of 0. A limited request that cannot be
planned is refused before any audio; one that ends in blanks ends whole. --linger counts from the last synthesis,
warm or chunk, whatever else is asked meanwhile. And the command lines that would not do what they say are refused.
Takes about a minute with v5-PDD-2step's Q8_0 file on Muse's VM."""

import base64
import json
import subprocess
import sys
import threading
import time

FLAGS = ["--threads", "2", "--precision", "int8"]
LONG = "むかしむかし、あるところに、おじいさんとおばあさんが住んでいました。おじいさんは山へしばかりに、おばあさんは川へせんたくに行きました。"


class Worker:
    def __init__(self, binary, model, voice, *flags):
        self.process = subprocess.Popen([binary, "worker", model, *FLAGS, "--add-voice", f"v={voice}", *flags],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.ready = json.loads(self.process.stdout.readline())
        assert self.ready["type"] == "ready", self.ready
        self.next = 0

    def send(self, *requests):
        self.process.stdin.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests))
        self.process.stdin.flush()

    def ask(self, type, **fields):
        """The answer's last line, with the PCM of its chunks as "pcm"."""
        self.next += 1
        id = str(self.next)
        self.send({"type": type, "id": id, **fields})
        return self.answer(id)

    def answer(self, id):
        pcm = b""
        while True:
            line = self.process.stdout.readline()
            assert line, "the worker ended"
            r = json.loads(line)
            assert r["id"] == id, r
            if r["type"] != "chunk":
                return {**r, "pcm": pcm}
            pcm += base64.b64decode(r["pcm"])

    def speak(self, text="はい。", **fields):
        return self.ask("synthesize", **{"text": text, "voice": "v", "seed": 1, **self.decoder(), **fields})

    def decoder(self):
        options = {o["name"]: o for o in self.ready["model"]["options"]}
        return {"codec_decoder": options["codec_decoder"]["choices"][-1]} if "codec_decoder" in options else {}

    def refused(self, option, code, **fields):
        r = self.speak(**fields)
        assert r["type"] == "error" and r["error"]["code"] == code and r["error"]["option"] == option and not r["pcm"], (fields, r)

    def close(self):
        self.process.stdin.close()
        assert self.process.wait(timeout=30) == 0


def ended(r):
    assert r["type"] == "end", {k: v for k, v in r.items() if k != "pcm"}
    return r


def predictions(binary, model, voice):
    w = Worker(binary, model, voice, "--idle-budget-mib", "128")
    # The two requests whose fields joined with a separator are the same (audit, 2026-12-23).
    a = {"text": "はい。", "voice": "none", "voice_caption": "x\x1fy", "instructions": "z"}
    b = {"text": "はい。", "voice": "none", "voice_caption": "x", "instructions": "y\x1fz"}
    alone = ended(w.speak(**b))
    assert not alone.get("prepared_hit")
    assert ended(w.ask("predict", **a))["cache_bytes"] > 0
    other = ended(w.speak(**b))
    assert not other.get("prepared_hit") and other["pcm"] == alone["pcm"], "another request's prediction was taken"
    ended(w.ask("predict", **a))
    assert ended(w.speak(**a)).get("prepared_hit"), "the same request's prediction was not taken"

    plain = {"text": "はい。", "voice": "v"}
    for forget in ({"type": "release", "scope": "full"}, {"type": "set_budget", "mib": 0}):
        ended(w.ask("predict", **plain))
        ended(w.ask(forget.pop("type"), **forget))
        assert not ended(w.speak()).get("prepared_hit"), "a prediction outlived a release"
    # A budget under the base keeps nothing, a prediction made alone included.
    ended(w.ask("set_budget", mib=26))
    assert ended(w.ask("predict", **plain))["cache_bytes"] == 0
    assert ended(w.ask("status"))["retained_bytes"] == 0
    r = w.ask("predict", text="はい。", voice="v", original_text="こんにちは。")
    assert r["type"] == "error" and r["error"]["code"] == "invalid_argument", r
    w.close()


def limited(binary, model, voice):
    w = Worker(binary, model, voice, "--low-memory")
    w.refused("max_frames", "out_of_range", max_frames=12)
    w.refused("target_peak_mib", "out_of_range", target_peak_mib=349)
    w.refused("target_peak_mib", "invalid_argument", target_peak_mib=400, max_frames=100)
    w.refused("segment_pause_ms", "out_of_range", max_frames=100, segment_pause_ms=10001)
    w.refused("segment_pause_ms", "out_of_range", max_frames=100, segment_pause_ms=2147483647)
    w.refused("segment_pause_ms", "invalid_argument", segment_pause_ms=300)
    w.refused("seconds", "invalid_argument", max_frames=100, seconds=2.0)
    for scale in (1e-30, 1e30):
        r = w.speak(LONG * 3, max_frames=125, duration_scale=scale)
        assert r["type"] == "error" and not r["pcm"], (scale, r["type"])
    whole = ended(w.speak())
    for limit in ({"target_peak_mib": 2147483647}, {"max_frames": 2147483647}):
        r = ended(w.speak(**limit))
        assert r["pcm"] == whole["pcm"] and r["max_frames"] == 1450 and r["segments"] == 1, limit

    plan = ended(w.speak(LONG, max_frames=125, segment_pause_ms=300))
    assert plan["segments"] == len(plan["segment_frames"]) == len(plan["segment_actual_frames"]) == len(plan["segment_estimated"]) > 1
    # Blanks at the end change nothing: no segment, and no pause that nothing follows.
    for blank in (" " * 40, "　" * 40):
        r = ended(w.speak(LONG + blank, max_frames=125, segment_pause_ms=300))
        assert r["pcm"] == plan["pcm"], "blanks at the end change the speech"
    # The pause between the segments is the only difference it makes.
    r = ended(w.speak(LONG, max_frames=125, segment_pause_ms=10000))
    more = (len(r["pcm"]) - len(plan["pcm"])) // 2
    assert more == (plan["segments"] - 1) * (10000 - 300) * 48, more
    r = w.speak(" " * 200, max_frames=125)
    assert r["type"] == "error" and not r["pcm"], r["type"]
    w.close()

    w = Worker(binary, model, voice, "--low-memory", "--parallel", "2")
    w.refused("max_frames", "unsupported", max_frames=125)
    w.refused("target_peak_mib", "unsupported", target_peak_mib=400)
    assert ended(w.speak())["pcm"] == whole["pcm"]
    w.close()


def linger(binary, model, voice):
    w = Worker(binary, model, voice, "--idle-budget-mib", "40", "--linger", "3")

    def burst():
        return ended(w.ask("status"))["burst"]

    ended(w.speak())
    start = time.monotonic()
    assert burst(), "nothing is held after a synthesis"
    # Asked more often than the linger, by requests that use none of the stages.
    while time.monotonic() - start < 2:
        time.sleep(0.4)
        w.ask("info")
        assert w.speak(voice="nobody")["type"] == "error"
        ended(w.ask("set_budget", mib=40))
        assert burst(), "the stages were let go early"
    while burst():
        assert time.monotonic() - start < 5, "other requests put the linger off"
        time.sleep(0.2)
    # A warm and a synthesis each count again.
    ended(w.ask("warm", **w.decoder()))
    time.sleep(1.8)
    ended(w.speak())
    time.sleep(1.8)
    assert burst(), "a synthesis did not put the linger off"
    # Past it, a line already waiting does not find the stages held.
    time.sleep(1.5)
    assert not burst()
    w.close()


def command_lines(binary, model, voice):
    def refused(*args):
        r = subprocess.run([binary, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        assert r.returncode != 0, args
        return r.stdout + r.stderr  # a worker's reason is its fatal line

    for flag in ("--release-condition-projections", "--precompute-modulations"):
        assert flag in refused("worker", model, *FLAGS, flag)
        assert flag in subprocess.run([binary, "options", model], capture_output=True, text=True).stdout
    assert "--idle-budget-mib" in refused("serve", model, model, *FLAGS, "--idle-budget-mib", "128", "--port", "0")


def main():
    failed = []

    def run(check):
        try:
            start = time.monotonic()
            check(*sys.argv[1:4])
            print(f"{check.__name__}: ok, {time.monotonic() - start:.0f} s", flush=True)
        except Exception as e:
            failed.append(check.__name__)
            print(f"{check.__name__}: {type(e).__name__} {str(e)[:600]}", flush=True)

    # The lingering waits more than it computes, so it runs beside the quick ones.
    beside = threading.Thread(target=run, args=(linger,))
    beside.start()
    run(command_lines)
    beside.join()
    run(predictions)
    run(limited)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
