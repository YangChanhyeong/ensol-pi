import asyncio
import shutil
import sys
from pathlib import Path

from .store import ResearchError


DOCKER_SOCKET = "unix:///var/run/docker.sock"
ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}


def executable(name):
    path = shutil.which(name, path=ENV["PATH"])
    if path is None:
        raise ResearchError(f"isolated backend unavailable: {name}")
    return str(Path(path).resolve())


def container_name(attempt):
    return f"ro-harness-{attempt}"


def docker_prefix():
    return [executable("docker"), "--host", DOCKER_SOCKET]


def command(settings, attempt, argv, code, inputs, output, gpus):
    if settings["backend"] == "bubblewrap":
        python = Path("/usr/bin/python3").resolve()
        if not python.is_file() or argv[0] != "python3":
            raise ResearchError("isolated system Python is unavailable")
        return [
            executable("bwrap"), "--unshare-all", "--unshare-user", "--disable-userns",
            "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
            "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/tmp",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--ro-bind", str(python), "/usr/bin/python3",
            "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind", str(code), "/code", "--ro-bind", str(inputs), "/input",
            "--bind", str(output), "/output", "--chdir", "/code",
            "--", "/usr/bin/python3", *argv[1:],
        ]
    mounts = []
    for name, source in (("code", code), ("input", inputs), ("output", output)):
        if any(char in str(source) for char in (",", "\n", "\r")):
            raise ResearchError("invalid Docker mount path")
        option = f"type=bind,src={source},dst=/{name}"
        mounts.extend(["--mount", option + (",readonly" if name != "output" else "")])
    devices = ["--gpus", '"device=' + ",".join(gpus) + '"'] if settings["gpu_mode"] == "device" and gpus else []
    return [
        *docker_prefix(), "run", "--rm", "--pull", "never", "--name", container_name(attempt),
        "--network", "none", "--ipc", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--init", "--pids-limit", "128", "--user", "65534:65534",
        "--memory", f"{settings['memory_mb']}m", "--cpus", str(settings["cpus"]),
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m", "--workdir", "/code",
        "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
        *mounts, *devices, "--entrypoint", argv[0], settings["image"], *argv[1:],
    ]


async def docker_clean(attempt):
    try:
        label = container_name(attempt)
        process = await asyncio.create_subprocess_exec(
            *docker_prefix(), "ps", "--all", "--filter", "name=^/" + label + "$", "--format", "{{.Names}}",
            env=ENV, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=3)
        except TimeoutError:
            process.kill()
            await process.wait()
            return False
        return process.returncode == 0 and label not in stdout.decode().splitlines()
    except (OSError, ResearchError):
        return False

