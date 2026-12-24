"""Trusted process supervisor. Its metadata directory is never inside a sandbox."""
import json
import os
import resource
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path


DEFAULT_NPROC = 1024


def apply_limits(request):
    """Apply the approved Bubblewrap limits in the child before exec."""
    amount = request["memory_mb"] * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (amount, amount))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    resource.setrlimit(resource.RLIMIT_CPU, (request["cpu_seconds"], request["cpu_seconds"] + 1))
    # Linux counts threads across the real UID, not just inside this sandbox.
    nproc = request.get("nproc", DEFAULT_NPROC)
    for inherited in resource.getrlimit(resource.RLIMIT_NPROC):
        if inherited != resource.RLIM_INFINITY:
            nproc = min(nproc, inherited)
    resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))


def publish(filename, payload):
    temp = Path(filename + ".tmp")
    with temp.open("w") as output:
        json.dump(payload, output, allow_nan=False)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, filename)
    fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def identity(pid):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    ticks = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    return f"{boot}:{ticks}"


def main():
    request = json.loads(Path("launch.json").read_bytes())
    attempt = request["attempt"]
    pid = os.getpid()
    handle = {"attempt_id": attempt, "pid": pid, "process_start": identity(pid)}
    publish("handle.json", handle)
    stopping = False

    def stop(*args):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    started = time.monotonic()
    with open("stdout.log", "xb", buffering=0) as stdout, open("stderr.log", "xb", buffering=0) as stderr:
        if stopping:
            code = 125
        else:
            child = subprocess.Popen(
                request["argv"], env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"},
                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                preexec_fn=partial(apply_limits, request) if request["backend"] == "bubblewrap" else None,
            )
            try:
                publish("process.json", {"pid": child.pid, "process_start": identity(child.pid)})
            except OSError:
                pass
            while child.poll() is None and not stopping:
                time.sleep(0.04)
            if stopping and child.poll() is None:
                if request["backend"] == "docker":
                    try:
                        subprocess.run(request["cleanup"], env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
                                       stdout=stderr, stderr=stderr, timeout=2, check=False)
                    except subprocess.TimeoutExpired:
                        pass
                child.terminate()
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    child.kill()
            code = child.wait()
    publish("receipt.json", {
        **handle, "exit_code": code, "ended_epoch": time.time(), "worker_seconds": time.monotonic() - started,
        "stopped": stopping,
    })


if __name__ == "__main__":
    main()

