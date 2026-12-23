#!/usr/bin/env bash
# Times v5-Small (rectified flow, guided) on the 20 sentences and voice file of speechcpp-baseline.sh, which must have
# run first in $W: speech.cpp's worker at 40 steps on the CPU, then irodori-cpu at 40 and 16 steps with 4 threads and
# under CPUQuota=150% with 2, and v5-Small-MF at 4 steps with 4 threads again. Running it again continues.
set -euo pipefail

W=${W:-$HOME/v5bench}
T=$(cd "$(dirname "$0")/.." && pwd)
R=$W/results-small
mkdir -p "$R"
cd "$W"
V5=$("$T/build/irodori-cpu" pull irodori-tts-v5:f16)
MF=$("$T/build/irodori-cpu" pull irodori-tts-v5-mf:f16)
bench() {  # name, then the worker's command
  local name=$1; shift
  [ -s "$R/$name.jsonl" ] && return
  python3 "$T/bench/timed.py" "$R/$name" -- python3 "$T/bench/worker-bench.py" texts.txt -- "$@" > "$R/$name.txt"
}
quota() {  # name, then the worker's command, under CPUQuota=150%
  local name=$1; shift
  [ -s "$R/$name.jsonl" ] && return
  sudo systemctl reset-failed quota.scope 2>/dev/null || true
  sudo systemd-run --scope --quiet --unit=quota -p CPUQuota=150% --uid="$(id -u)" --gid="$(id -g)" env HOME="$HOME" \
    python3 "$T/bench/timed.py" "$R/$name" -- python3 "$T/bench/worker-bench.py" texts.txt -- "$@" > "$R/$name.txt"
}
bench speech-s40 speech.cpp/build/speech worker irodori-tts-v5:f16 --device cpu --add-voice v=ref.voice.gguf --steps 40
bench t4-s40 "$T/build/irodori-cpu" worker "$V5" --add-voice v=ref.voice.gguf --threads 4 --steps 40
bench t4-s16 "$T/build/irodori-cpu" worker "$V5" --add-voice v=ref.voice.gguf --threads 4 --steps 16
quota q2-s40 "$T/build/irodori-cpu" worker "$V5" --add-voice v=ref.voice.gguf --threads 2 --steps 40
quota q2-s16 "$T/build/irodori-cpu" worker "$V5" --add-voice v=ref.voice.gguf --threads 2 --steps 16
bench mf-t4-s4 "$T/build/irodori-cpu" worker "$MF" --add-voice v=ref.voice.gguf --threads 4 --steps 4
{
  echo "irodori-cpu $(git -C "$T" rev-parse --short HEAD 2>/dev/null || cat "$T/COMMIT" 2>/dev/null || echo unknown), boot $(uptime -s)"
  for n in speech-s40 t4-s40 t4-s16 q2-s40 q2-s16 mf-t4-s4; do
    echo "$n: $(tail -1 "$R/$n.jsonl") | $(grep -v '^exit' "$R/$n.txt" | tr '\n' ' ')"
  done
} | tee "$R/summary.txt"
