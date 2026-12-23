#!/usr/bin/env bash
# Times irodori-cpu's worker on Muse's VM with 1, 2 and 4 threads, and 2 once more, on the 20 sentences of
# speechcpp-baseline.sh, which must have run first in $W for its voice file ref.voice.gguf and texts.txt; irodori-cpu
# fetches the model itself. This repository's files are expected in $W/irodori-cpu. Running the script again
# continues from what is already there.
set -euo pipefail

W=${W:-/home/hatch/workspace/irodori-cpu-bench}
T=$W/irodori-cpu
R=$W/results-irodori-cpu
mkdir -p "$R"
cd "$W"

for f in ref.voice.gguf texts.txt "$T/CMakeLists.txt"; do
  [ -e "$f" ] || { echo "missing: $W/$f; run bench/speechcpp-baseline.sh first" | tee "$R/error.txt"; exit 1; }
done

{
  echo "date: $(date -Is)"
  echo "boot: $(uptime -s)"
  echo "kernel: $(uname -r)"
  echo "nproc: $(nproc)"
  echo "cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>&1)"
  lscpu
  echo "flags: $(grep -m1 '^flags' /proc/cpuinfo)"
  head -5 /proc/meminfo
  echo "gcc: $(c++ --version | head -1)"
  echo "irodori-cpu: $(cat "$T/COMMIT" 2>/dev/null || git -C "$T" rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$R/env.txt"

cmake -S "$T" -B "$T/build" -DCMAKE_BUILD_TYPE=Release > "$R/cmake.txt" 2>&1
cmake --build "$T/build" -j4 --target irodori-cpu > "$R/build.txt" 2>&1

M=$("$T/build/irodori-cpu" pull irodori-tts-v5-mf:f16)

for run in 1 2 4 2b; do
  [ -s "$R/worker-$run.jsonl" ] && continue
  python3 "$T/bench/timed.py" "$R/worker-$run" -- python3 "$T/bench/worker-bench.py" texts.txt -- \
    "$T/build/irodori-cpu" worker "$M" --add-voice v=ref.voice.gguf --threads "${run%b}" > "$R/worker-$run.txt"
done

for run in 1 2 4 2b; do
  kernels=$(grep -m1 '^kernels:' "$R/worker-$run.err" || echo "kernels: ?")
  echo "threads $run: $(tail -1 "$R/worker-$run.jsonl") | $kernels | $(grep -v '^exit' "$R/worker-$run.txt" | tr '\n' ' ')"
done | tee "$R/summary.txt"
echo done
