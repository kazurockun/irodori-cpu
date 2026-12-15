"""Identify the VM in the result of each benchmark, even when resuming a series."""
import os
from pathlib import Path
import subprocess


def cpu_model():
    try:
        info = subprocess.check_output(["lscpu"], text=True, env={**os.environ, "LC_ALL": "C"})
        for line in info.splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "Model name" and value.strip():
                return value.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return "unknown"
