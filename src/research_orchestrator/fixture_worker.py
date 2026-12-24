"""Pinned CPU fixture executed in a separate Python process."""
import json
import os
import statistics
import sys
import time
from pathlib import Path


def atomic_json(filename, data):
    temporary = Path(f".{filename}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(data, output, sort_keys=True, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(filename)
    directory = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def main():
    kind, attempt_id = sys.argv[1:]
    if kind not in {"baseline", "candidate", "followup", "smoke"}:
        raise ValueError("unknown fixture kind")
    pid = os.getpid()
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    ticks = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    identity = {"attempt_id": attempt_id, "pid": pid, "process_start": f"{boot_id}:{ticks}"}
    atomic_json("handle.json", identity)
    begin = time.monotonic()
    x = [0, 1, 2, 3]
    targets = [0, 2, 4, 6]
    slope = 0 if kind == "baseline" else 2
    mae = statistics.mean(abs(slope * item - expected) for item, expected in zip(x, targets))
    if kind == "smoke":
        if mae != 0:
            raise RuntimeError("fixture smoke check failed")
        atomic_json("result.json", {"smoke": True})
    else:
        atomic_json("metrics.json", {"mae": mae, "origin": "cpu_fixture", "is_mock": False})
    print(f"fixture={kind} n={len(x)}", flush=True)
    atomic_json(
        "receipt.json",
        {**identity, "exit_code": 0, "ended_epoch": time.time(), "worker_seconds": time.monotonic() - begin},
    )


if __name__ == "__main__":
    main()

