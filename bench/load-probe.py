"""Where a load from disk and the first requests spend their time, on Linux.

    python3 bench/load-probe.py OUT.jsonl MODEL.gguf [--rounds N] [--resident] -- COMMAND...

COMMAND starts a worker on MODEL (for example `irodori-cpu worker MODEL.gguf --threads 2 --precision int8`). The file is
dropped from the page cache with posix_fadvise, which needs no root, and the share of it still cached is checked with
mincore. Then:

- the file is read whole with pread by 1, 4 and 16 threads, and touched a page at a time through a mapping as the
  packing reads it, each from a dropped cache;
- the worker is started from a dropped cache (cold), from a cache that 16 threads of pread filled just before
  (prefetched), and again with the file cached (warm), in turn, and each time given three requests: a sentence, another
  sentence with other characters, and the first again. For the load and each request it records the wall time, the CPU
  time, the major page faults and the bytes read from storage.

A virtual disk may also be cached by the host, so a cold run here can be faster than one on a VM just started.

--resident skips the disk tests and runs only the cold worker. After a short sentence and a longer one it measures
RSS after 2.5 seconds without input, then repeats the first sentence and checks the PCM. Use --rounds 1 in a loop
alternating two builds to compare them.
"""
import base64
import ctypes
import hashlib
import json
import mmap
import os
import statistics
import subprocess
import sys
import threading
import time

PAGE = os.sysconf("SC_PAGE_SIZE")
TICK = os.sysconf("SC_CLK_TCK")
SENTENCES = ["今日はとてもいい天気ですね。", "駅前の新しいパン屋さんは、朝七時から開いているそうです。", "今日はとてもいい天気ですね。"]
RESIDENT = ["今日はいい天気ですね。", "昼休み、図書室で外国の絵本を開いてみたら、文字は読めないのに、絵だけでなんとなく話が分かった。"]


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def cached(path):
    """The share of the file in the page cache."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        address = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if address in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap")
        pages = (size + PAGE - 1) // PAGE
        vector = (ctypes.c_ubyte * pages)()
        if libc.mincore(address, size, vector) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        libc.munmap(address, size)
    finally:
        os.close(fd)
    return round(sum(b & 1 for b in bytes(vector)) / pages, 4)


def read_all(path, threads, chunk):
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    lock = threading.Lock()
    following = [0]

    def run():
        buffer = bytearray(chunk)
        while True:
            with lock:
                offset = following[0] * chunk
                following[0] += 1
            if offset >= size:
                return
            os.preadv(fd, [buffer], offset)

    start = time.time()
    workers = [threading.Thread(target=run) for _ in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    seconds = time.time() - start
    os.close(fd)
    return seconds, size / seconds / 1e6


def touch_mapped(path):
    """A page at a time through a private mapping, on one thread, as packing faults the file in."""
    size = os.path.getsize(path)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        start = time.time()
        total = 0
        for offset in range(0, size, PAGE):
            total += m[offset]
        seconds = time.time() - start
    return seconds, size / seconds / 1e6


def process(pid):
    rest = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    io = dict(line.split(": ") for line in open(f"/proc/{pid}/io").read().splitlines())
    status = dict(line.split(":", 1) for line in open(f"/proc/{pid}/status").read().splitlines())
    return {"major_faults": int(rest[9]), "cpu": (int(rest[11]) + int(rest[12])) / TICK, "read_bytes": int(io["read_bytes"]),
            "rss_mib": int(status["VmRSS"].split()[0]) // 1024, "peak_mib": int(status["VmHWM"].split()[0]) // 1024}


def change(before, after, wall):
    return {"wall": round(wall, 3), "cpu": round(after["cpu"] - before["cpu"], 2), "major_faults": after["major_faults"] - before["major_faults"],
            "read_mb": round((after["read_bytes"] - before["read_bytes"]) / 1e6, 1)}


def worker_run(command, log, resident=False):
    start = time.monotonic()
    worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", bufsize=1)
    zero = {"major_faults": 0, "cpu": 0.0, "read_bytes": 0}
    ready = json.loads(worker.stdout.readline())
    if ready["type"] != "ready":
        sys.exit(f"the worker did not start: {ready}")
    loaded = time.monotonic() - start
    # /proc can be mounted in the parent PID namespace. This thread has just the one child.
    pid = worker.pid
    if int(os.readlink("/proc/self")) != os.getpid():
        pid, = open("/proc/thread-self/children").read().split()
    state = process(pid)
    result = {"load": change(zero, state, loaded), "ready_mib": state["rss_mib"], "load_peak_mib": state["peak_mib"], "requests": []}
    sentences = RESIDENT + RESIDENT[:1] if resident else SENTENCES
    for n, text in enumerate(sentences):
        if resident and n == 2:
            time.sleep(2.5)
            state = process(pid)
            result["idle_mib"] = state["rss_mib"]
        pcm = bytearray()
        t0 = time.monotonic()
        worker.stdin.write(json.dumps({"type": "synthesize", "id": str(n), "text": text, "voice": "none", "seed": 1}, ensure_ascii=False) + "\n")
        worker.stdin.flush()
        while True:
            answer = json.loads(worker.stdout.readline())
            if answer.get("id") != str(n) or answer["type"] == "progress":
                continue
            if answer["type"] == "chunk":
                if resident:
                    pcm.extend(base64.b64decode(answer["pcm"]))
                continue
            if answer["type"] != "end":
                sys.exit(f"request {n}: {answer}")
            break
        wall = time.monotonic() - t0
        after = process(pid)
        stages = {name: round(seconds, 3) for name, (seconds, _) in answer.get("stages", {}).items()}
        request = {**change(state, after, wall), "rss_mib": after["rss_mib"], "seconds": round(answer["samples"] / 48000, 2), "stages": stages}
        if resident:
            if not pcm or len(pcm) != answer["samples"] * 2:
                sys.exit(f"request {n}: wrong number of samples")
            request["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()
        result["requests"].append(request)
        state = after
    result["peak_mib"] = state["peak_mib"]
    worker.stdin.close()
    worker.wait()
    if resident and result["requests"][0]["pcm_sha256"] != result["requests"][-1]["pcm_sha256"]:
        sys.exit("the first sentence changed after the idle interval")
    return result


def device(path):
    info = {}
    try:
        info["mount"] = subprocess.run(["findmnt", "-T", path, "-o", "SOURCE,FSTYPE,OPTIONS", "-n"], capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    st = os.stat(path)
    block = f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    if os.path.exists(block):
        block = os.path.realpath(block)
        if os.path.exists(block + "/partition"):
            block = os.path.dirname(block)
        info["device"] = os.path.basename(block)
        for name in ("read_ahead_kb", "nr_requests", "scheduler", "rotational", "max_sectors_kb"):
            try:
                info[name] = open(f"{block}/queue/{name}").read().strip()
            except OSError:
                pass
    return info


def steal():
    fields = open("/proc/stat").readline().split()[1:]
    return int(fields[7]), sum(int(f) for f in fields)


def main():
    out_path, model = sys.argv[1], sys.argv[2]
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv[:sys.argv.index("--")] else 3
    command = sys.argv[sys.argv.index("--") + 1:]
    resident = "--resident" in sys.argv[:sys.argv.index("--")]
    out = open(out_path, "a", encoding="utf-8")

    def record(entry):
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
        out.flush()
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "")
    boot = time.time() - float(open("/proc/uptime").read().split()[0])
    s0 = steal()
    record({"kind": "host", "cpu": cpu, "booted": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(boot)), "model": model,
            "model_bytes": os.path.getsize(model), "memory_available_mib": int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) // 1024,
            "command": command, **device(model)})

    drop(model)
    record({"kind": "drop", "cached_after": cached(model)})
    reads = [] if resident else [("pread", 1, 1 << 20), ("pread", 1, 8 << 20), ("pread", 4, 1 << 20), ("pread", 16, 1 << 20), ("mapped", 1, PAGE)]
    states = ("cold",) if resident else ("cold", "prefetched", "warm")
    for r in range(2):
        for how, threads, chunk in reads:
            drop(model)
            before = cached(model)
            seconds, rate = read_all(model, threads, chunk) if how == "pread" else touch_mapped(model)
            record({"kind": "read", "round": r, "how": how, "threads": threads, "chunk_kib": chunk // 1024, "cached_before": before,
                    "seconds": round(seconds, 2), "mb_per_s": round(rate)})

    with open(out_path + ".worker.log", "a") as log:
        for r in range(rounds):
            for state in states:
                prefetch = 0.0
                if state != "warm":
                    drop(model)
                before = cached(model)
                if state == "prefetched":
                    prefetch = read_all(model, 16, 1 << 20)[0]
                result = worker_run(command, log, resident)
                record({"kind": "worker", "round": r, "state": state, "cached_before": before, "prefetch": round(prefetch, 2),
                        "ready": round(prefetch + result["load"]["wall"], 2), **result})

    s1 = steal()
    record({"kind": "steal", "share": round((s1[0] - s0[0]) / max(1, s1[1] - s0[1]), 4)})
    out.close()

    entries = [json.loads(line) for line in open(out_path, encoding="utf-8")]
    print("\nmedians")
    for how, threads, chunk in reads:
        rates = [e["mb_per_s"] for e in entries if e["kind"] == "read" and e["how"] == how and e["threads"] == threads and e["chunk_kib"] == chunk // 1024]
        print(f"  {how} {threads} thread(s) {chunk // 1024} KiB: {statistics.median(rates)} MB/s")
    for state in states:
        runs = [e for e in entries if e["kind"] == "worker" and e["state"] == state and ("idle_mib" in e) == resident]
        ready = statistics.median(e["ready"] for e in runs)
        first = statistics.median(e["requests"][0]["wall"] for e in runs)
        text = statistics.median(e["requests"][0]["stages"].get("text", 0) for e in runs)
        print(f"  {state}: ready {ready} s, first request {first} s (text {text} s), ready + first {round(ready + first, 2)} s")
        if resident:
            for key in ("load_peak_mib", "ready_mib", "peak_mib", "idle_mib"):
                print(f"  {key}: {statistics.median(e[key] for e in runs)}")


if __name__ == "__main__":
    main()
