"""Runs a command with its stdout to OUT.jsonl and its stderr to OUT.err, then prints its exit status, wall time, the
peak resident memory of its processes and the share of CPU time the hypervisor stole meanwhile.

    python3 bench/timed.py OUT -- COMMAND...
"""
import resource
import subprocess
import sys
import time

from host import cpu_model


def stat():
    # user nice system idle iowait irq softirq steal
    return [int(x) for x in open("/proc/stat").readline().split()[1:9]]


out, command = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
print(f"cpu: {cpu_model()}", flush=True)
before, start = stat(), time.time()
with open(out + ".jsonl", "w") as f, open(out + ".err", "w") as e:
    code = subprocess.run(command, stdout=f, stderr=e).returncode
delta = [a - b for a, b in zip(stat(), before)]
print(f"exit: {code}")
print(f"wall seconds: {time.time() - start:.1f}")
print(f"peak RSS MiB: {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024:.0f}")
print(f"steal percent: {100 * delta[7] / max(sum(delta), 1):.2f}")
