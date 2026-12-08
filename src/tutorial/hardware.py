"""Local system readings for the tutorial monitor."""
import csv
import subprocess

import psutil


def gpu_readings():
    query = "name,utilization.gpu,memory.used,memory.total"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []

    def reading(value):
        try:
            return float(value)
        except ValueError:
            return None

    return [
        {"name": name.strip(), "percent": reading(load),
         "used_mib": reading(used), "total_mib": reading(total)}
        for name, load, used, total in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
    ]


def snapshot():
    memory = psutil.virtual_memory()
    return {
        "cpu": psutil.cpu_percent(interval=0.1),
        "logical_cpus": psutil.cpu_count(),
        "memory": {"percent": memory.percent, "used": memory.total - memory.available,
                   "total": memory.total},
        "gpus": gpu_readings(),
    }

