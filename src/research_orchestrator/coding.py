"""Dataset-free local coding loop. Only selected source copies enter the sandbox."""
import argparse
import asyncio
import difflib
import os
import re
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path
from uuid import uuid4

from . import harness_sandbox, harness_workspace
from .files import atomic_write, decode, write_json
from .harness_supervisor import DEFAULT_NPROC, apply_limits
from .models import Task
from .providers import ProviderError
from .registry import fingerprint
from .store import ResearchError
from .vllm import VLLMConfig, VLLMProvider


DINOMIL = Path("/home/chanhyeong_y/IRS.RES2VAI/model/DinoMIL")
PAGE = 3200
MAX_FILES = 32


def provider_config(path):
    options = decode(path.read_bytes()) if path else {"enable_thinking": False}
    if not isinstance(options, dict) or options.pop("adapter", "vllm") != "vllm":
        raise ResearchError("vLLM 설정 JSON을 지정하세요.")
    try:
        return VLLMConfig(**options)
    except TypeError as exc:
        raise ResearchError("지원하지 않는 vLLM 설정 필드입니다.") from exc


def source_name(name):
    harness_workspace.relative(name)
    if (not name.endswith((".py", ".md")) or not re.fullmatch(r"[\w./+-]+", name)
            or "__pycache__" in Path(name).parts):
        raise ResearchError("허용 파일: 일반 .py/.md 상대 경로 (공백·숨김·링크 제외)")
    return name


def list_sources(root):
    """Local inventory only. Do not send file names to the model here."""
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in {
            "__pycache__", "node_modules", "venv", "checkpoints", "data", "datasets"
        })
        for name in sorted(names):
            rel = (Path(folder) / name).relative_to(root).as_posix()
            try:
                file = harness_workspace.regular(root, source_name(rel))
                if file.stat().st_size <= harness_workspace.MAX_SOURCE:
                    yield rel
            except (ResearchError, OSError):
                continue


def snapshot(root, names):
    if not 1 <= len(names) <= MAX_FILES:
        raise ResearchError(f"읽거나 수정할 파일을 1~{MAX_FILES}개 선택하세요.")
    result = {}
    for name in sorted(names):
        data = harness_workspace.read_source(root, source_name(name))
        if b"\x00" in data:
            raise ResearchError("바이너리 파일은 지원하지 않습니다.")
        result[name] = data.decode("utf-8")
    return result


def patch_text(before, after):
    parts = []
    for name in sorted(before):
        if before[name] == after[name]:
            continue
        for line in difflib.unified_diff(
            before[name].splitlines(keepends=True), after[name].splitlines(keepends=True),
            fromfile="a/" + name, tofile="b/" + name,
        ):
            parts.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(parts)


def check_copy(texts, test, nproc):
    # Never import a project module in the controller. All code runs with read-only
    # inputs, an isolated network and fresh temporary mounts for each invocation.
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp).resolve()
        code, inputs, output = (base / key for key in ("code", "input", "output"))
        for folder in (code, inputs, output):
            folder.mkdir()
        for name, text in texts.items():
            atomic_write(code / source_name(name), text.encode())
        syntax = (
            "from pathlib import Path\n"
            "for p in Path('/code').rglob('*.py'):\n"
            "    compile(p.read_bytes(), str(p), 'exec')\n"
        )
        if test:
            if test not in texts or not test.endswith(".py"):
                raise ResearchError("검사 스크립트는 선택된 Python 파일이어야 합니다.")
            syntax += (
                "import runpy, sys\nsys.path.insert(0, '/code')\n"
                f"runpy.run_path({('/code/' + test)!r}, run_name='__main__')\n"
            )
        argv = harness_sandbox.command(
            {"backend": "bubblewrap"}, "check", ["python3", "-I", "-S", "-B", "-c", syntax],
            code, inputs, output, (),
        )
        limits = {"memory_mb": 512, "nproc": nproc, "cpu_seconds": 12}
        with tempfile.TemporaryFile() as log:
            try:
                process = subprocess.run(
                    argv, cwd=base, env=harness_sandbox.ENV, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, timeout=15,
                    preexec_fn=partial(apply_limits, limits),
                )
            except subprocess.TimeoutExpired:
                return {"ok": False, "error": "check timeout (15s)"}
            log.seek(max(0, log.tell() - 2000))
            return {"ok": process.returncode == 0, "exit": process.returncode,
                    "log": log.read(2000).decode(errors="replace")}


def require(valid, message):
    if not valid:
        raise ValueError(message)


class Session:
    def __init__(self, original, editable, test, nproc):
        self.original = original
        self.files = original.copy()
        self.editable = set(editable)
        self.test = test
        self.nproc = nproc
        self.checked = False
        self.read_any = False
        self.seen = {}

    def act(self, data):
        action = data.get("action")
        name = data.get("path")
        if action in ("read", "replace"):
            require(isinstance(name, str) and name in self.files, "Choose an exact path from files")
            text = self.files[name]
        if action == "read":
            line = data.get("line", 1)
            lines = text.splitlines(keepends=True)
            require(type(line) is int and 1 <= line <= max(1, len(lines)), "Invalid start line")
            page = "".join(lines[line-1:])[:PAGE]
            self.read_any = True
            self.seen[name] = fingerprint(text.encode())
            return {"path": name, "line": line, "total_lines": len(lines), "text": page,
                    "sha256": self.seen[name]}
        if action == "search":
            query = data.get("query")
            require(isinstance(query, str) and 0 < len(query) <= 160, "Use a short literal query")
            matches = []
            for path, text in self.files.items():
                for number, value in enumerate(text.splitlines(), 1):
                    if query in value:
                        matches.append([path, number, value[:180]])
                        if len(matches) == 10:
                            return {"matches": matches, "limited": True}
            return {"matches": matches}
        if action == "replace":
            require(name in self.editable, "This file is read-only")
            require(self.seen.get(name) == fingerprint(text.encode()), "Read this revision first")
            old, new = data.get("old"), data.get("new")
            require(all(isinstance(t, str) and len(t) <= 12000 and "\x00" not in t for t in (old, new))
                    and old and old != new, "Use a nonempty old string and a different replacement")
            require(text.count(old) == 1, "Old text must match exactly once; read again")
            revised = text.replace(old, new, 1)
            require(len(revised.encode()) <= harness_workspace.MAX_SOURCE, "File exceeds 1 MiB")
            self.files[name] = revised
            self.checked = False
            self.seen.pop(name)
            return {"changed": name, "check_required": True}
        if action == "check":
            require(self.editable, "No execution in review mode")
            result = check_copy(self.files, self.test, self.nproc)
            self.checked = result["ok"]
            return result
        if action == "done":
            require(self.read_any, "Read relevant files before finishing")
            if self.editable:
                require(self.files != self.original, "No change yet")
                require(self.checked, "Run check successfully on the latest changes first")
            summary = data.get("summary")
            require(isinstance(summary, str) and summary.strip(), "Provide a summary")
            return {"summary": summary}
        raise ValueError("Invalid action, use the JSON schema in the system prompt")


async def drive(session, task, provider, folder, steps):
    history = []
    changes = []
    request = Task("coding", "coding", "coder")
    for step in range(1, steps + 1):
        context = {
            "contract": "coding-v1", "schema_revision": 2, "task": task,
            "files": list(session.files), "editable": sorted(session.editable),
            "check": ("syntax + " + session.test if session.test else "Python syntax only")
            if session.editable else None,
            "steps_remaining": steps - step + 1, "checked": session.checked,
            "modified": sorted(set(changes)), "recent": history[-3:],
        }
        record = {"step": step}
        try:
            response = await provider.run(request, str(step), context)
            action = response.payload
            record.update(action=action, tokens=response.token_usage)
            result = session.act(action)
        except ProviderError as exc:
            if exc.category not in ("json_parse", "schema_validation"):
                raise
            result = {"error": str(exc)}
        except ValueError as exc:
            result = {"error": str(exc)}
        record["result"] = result
        write_json(folder / f"step-{step:02d}.json", record)
        kind = record.get("action", {}).get("action")
        print(f"[{step}/{steps}] {ascii(kind)}", flush=True)
        if "summary" in result:
            return result["summary"]
        if "changed" in result:
            changes.append(result["changed"])
        history.append({"action": kind, "result": result})
    raise ResearchError(f"행동 한도 {steps}회 도달. 마지막 step 파일을 확인하세요.")


async def run(args):
    root = args.root.resolve(strict=True)
    if not root.is_dir():
        raise ResearchError("대상 경로가 디렉터리가 아닙니다.")
    if args.mode == "files":
        for name in list_sources(root):
            print(name)
        return
    editable = set(args.edit)
    if args.mode == "edit" and not editable:
        raise ResearchError("edit 모드는 --edit 상대경로가 필요합니다.")
    if args.mode == "review" and (editable or args.test):
        raise ResearchError("review 모드는 --read만 허용합니다.")
    if args.test and (args.test in editable or not args.test.endswith(".py")):
        raise ResearchError("--test는 편집하지 않는 .py 파일이어야 합니다.")
    if not args.task or not 1 <= len(args.task.strip()) <= 2000:
        raise ResearchError("--task로 작업을 1~2000자 이내로 지정하세요.")
    sources = set(args.read) | editable | ({args.test} if args.test else set())
    original = snapshot(root, sources)
    folder = args.out.resolve() / (args.mode + "-" + uuid4().hex[:12])
    if folder.is_relative_to(root):
        raise ResearchError("--out은 대상 프로젝트 밖의 디렉터리를 지정하세요.")
    provider = VLLMProvider(provider_config(args.provider_config))
    folder.mkdir(mode=0o700, parents=True)
    print("결과:", folder, flush=True)
    session = Session(original, editable, args.test, args.nproc)
    manifest = {
        "task": args.task, "mode": args.mode, "editable": sorted(editable),
        "test": args.test, "model": provider.config.model_name, "nproc": args.nproc,
        "base_sha256": {key: fingerprint(value.encode()) for key, value in original.items()},
        "state": "INCOMPLETE",
    }
    write_json(folder / "session.json", manifest)
    try:
        summary = await drive(session, args.task, provider, folder, args.steps)
        if snapshot(root, sources) != original:
            raise ResearchError("실행 중 원본이 변경됐습니다. 새 사본으로 다시 시작하세요.")
        if editable:
            atomic_write(folder / "changes.patch", patch_text(original, session.files).encode())
        atomic_write(folder / "summary.md", (summary + "\n").encode())
        manifest.update(state="COMPLETED", checked=session.checked)
        write_json(folder / "session.json", manifest)
        print("완료: summary.md" + (" · changes.patch" if editable else ""))
    except (OSError, ValueError, ResearchError, subprocess.SubprocessError) as exc:
        manifest.update(state="FAILED", error=str(exc))
        write_json(folder / "session.json", manifest)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("files", "review", "edit"))
    parser.add_argument("--root", type=Path, default=DINOMIL)
    parser.add_argument("--out", type=Path, default=Path.home() / "research-code-runs")
    parser.add_argument("--provider-config", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--read", action="append", default=[])
    parser.add_argument("--edit", action="append", default=[])
    parser.add_argument("--test", help="run this read-only Python script inside Bubblewrap")
    parser.add_argument("--steps", type=int, default=14, metavar="1..40")
    parser.add_argument("--nproc", type=int, default=DEFAULT_NPROC, metavar="32..4096")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 40 or not 32 <= args.nproc <= 4096:
        parser.error("--steps: 1..40, --nproc: 32..4096")
    try:
        asyncio.run(run(args))
        return 0
    except (OSError, ValueError, ResearchError, subprocess.SubprocessError) as exc:
        print(f"coding: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
