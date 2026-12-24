"""Run the offline bundle without installing it or importing an old site-package."""
import argparse
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Python 3.11 이상이 필요합니다.")

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))
from research_orchestrator import cli, coding
from research_orchestrator.store import ResearchError

CONFIG = BASE / "examples/vllm.json"
DEMO = BASE / "examples/code-demo"


def doctor(argv):
    parser = argparse.ArgumentParser(description="외부망·모델 호출 없이 실행 환경 점검")
    parser.add_argument("--root", type=Path, default=coding.DINOMIL)
    parser.add_argument("--nproc", type=int, default=coding.DEFAULT_NPROC)
    args = parser.parse_args(argv)
    if not 32 <= args.nproc <= 4096:
        parser.error("--nproc: 32..4096")
    print("Python:", sys.version.split()[0], "· Git:", shutil.which("git") or "없음")
    print("DinoMIL:", args.root, "확인" if args.root.is_dir() else "경로 확인 필요")
    print("/data/qwen3.8-27B:", "폴더 확인" if Path("/data/qwen3.8-27B").is_dir()
          else "폴더 없음 (기동된 vLLM 사용 시 불필요)")
    threads = 0
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            values = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
            if int(values["Uid"].split()[0]) == os.getuid():
                threads += int(values["Threads"])
        except (OSError, KeyError, ValueError):
            continue
    print("동일 UID에서 보이는 스레드:", threads, "· 설정 nproc:", args.nproc,
          "· 상속 soft/hard(-1 무제한):", resource.getrlimit(resource.RLIMIT_NPROC))
    try:
        result = coding.check_copy({"probe.py": "print('ok')\n"}, "probe.py", args.nproc)
    except (ResearchError, OSError, subprocess.SubprocessError) as exc:
        print("Bubblewrap 실패:", exc)
        return 1
    if not result["ok"] or result["log"].strip() != "ok":
        print("Bubblewrap 실패:", result)
        return 1
    print("Bubblewrap: 통과. 모델 통신은 smoke로 별도 확인하세요.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="오프라인 Qwen 코딩·연구 키트")
    parser.add_argument("mode", choices=("doctor", "smoke", "demo", "files", "review", "edit",
                                        "bench", "research"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    mode, args = opts.mode, opts.args
    if mode == "doctor":
        return doctor(args)
    if mode == "research":
        return cli.main(args)
    if mode == "bench":
        import runpy
        runner = BASE / "benchmarks/run.py"
        sys.argv = [str(runner), *args]
        sys.path.insert(0, str(runner.parent))
        runpy.run_path(str(runner), run_name="__main__")
        return 0
    if mode == "files":
        return coding.main([mode, *args])
    if not any(arg.split("=")[0] == "--provider-config" for arg in args):
        args += ["--provider-config", str(CONFIG)]
    if mode == "smoke":
        return cli.main(["llm-smoke", *args])
    if mode == "demo":
        return coding.main(["edit", "--root", str(DEMO), "--edit", "stats_demo.py",
                            "--test", "checks.py", "--task",
                            "checks.py를 읽고 평균 계산 오류를 수정해. check를 실행하고 한국어로 정리해.",
                            *args])
    return coding.main([mode, *args])


if __name__ == "__main__":
    raise SystemExit(main())
