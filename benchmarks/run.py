"""Prepare, approve, run and score the v0.3 local benchmark suite."""
import argparse
import asyncio
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if (SRC / "research_orchestrator").is_dir():
    sys.path.insert(0, str(SRC))

from research_orchestrator.files import atomic_write, canonical, decode, write_json
from research_orchestrator.harness_planning import build
from research_orchestrator.local_planning import provider_settings, router_for
from research_orchestrator.planning import approve, load_approval, plan_path, read_plan
from research_orchestrator.providers import Router
from research_orchestrator.registry import fingerprint
from research_orchestrator.report import render
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.workflow import Workflow, status

from mock_policy import BenchmarkMock
from scoring import failure_categories, score

TASKS = Path(__file__).resolve().parent / "tasks"
CASES = ("explore", "repair", "algorithm", "compare", "followup")


def read(path):
    return decode(path.read_bytes())


def relative(root, path):
    return str(path.relative_to(root))


def selected_provider(args):
    if args.mode == "mock":
        if args.provider_config:
            raise ResearchError("--provider-config is only used with --mode vllm")
        return {"adapter": "mock"}, "mock"
    if not args.provider_config:
        raise ResearchError("use --provider-config with the configuration used for llm-smoke")
    config = provider_settings(read(args.provider_config))
    if config["adapter"] != "vllm":
        raise ResearchError("vllm mode requires a vllm configuration")
    return config, "mock_http" if config["endpoint_kind"] == "test_server" else "vllm"


def override_settings(args):
    overrides = read(args.budgets) if args.budgets else {}
    if not isinstance(overrides, dict) or set(overrides) - set(CASES) or not all(
        isinstance(value, dict) for value in overrides.values()
    ):
        raise ResearchError("budget overrides must map case IDs to budget objects")
    if args.backend == "docker" and not args.docker_image or args.docker_image and args.backend != "docker":
        raise ResearchError("provide --docker-image only with --backend docker")
    timeout = (12 if args.backend == "docker" else 3) if args.command_timeout is None else args.command_timeout
    if not math.isfinite(timeout) or timeout < 0.1:
        raise ResearchError("command timeout must be a finite value of at least 0.1 seconds")
    sandbox = {"backend": args.backend, "memory_mb": 256, "cpus": 1}
    if args.nproc is not None:
        if args.backend != "bubblewrap" or not 32 <= args.nproc <= 4096:
            raise ResearchError("--nproc requires bubblewrap and an integer from 32 to 4096")
        sandbox["nproc"] = args.nproc
    if args.docker_image:
        sandbox["image"] = args.docker_image
    return overrides, sandbox, timeout


async def prepare(root, args):
    config, provider_type = selected_provider(args)
    overrides, sandbox, timeout = override_settings(args)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {"format": 1, "provider_type": provider_type,
                "model_name": config.get("model_name"), "backend": args.backend, "cases": []}
    for case_id in args.case or CASES:
        folder = root / case_id
        folder.mkdir(mode=0o700)
        fixture = TASKS / case_id
        case = read(fixture / "case.json")
        shutil.copytree(fixture / "project", folder / "source", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(fixture / "dataset.json", folder / "dataset.json")
        store = Store(folder / "state")
        project = store.create_project(case["topic"], "harness")
        registration_path = folder / "registration.json"
        write_json(registration_path, {
            "source": "source", "dataset": "dataset.json", "files": case["files"], "editable": case["editable"],
            "provider": config, "sandbox": sandbox, "experiments": case["experiments"],
            "budget": {**case["budget"], **overrides.get(case_id, {})},
            "commands": {
                name: {"kind": kind, "argv": ["python3", "-B", script], "timeout": timeout}
                for name, kind, script in (("fit", "experiment", "/code/train.py"), ("unit", "test", "/code/checks.py"))
            },
        })
        began = time.monotonic()
        row = {"id": case_id, "project_id": project.id, "rubric": case["rubric"]}
        try:
            plan = await build(store, project.id, registration_path, [])
            row.update(plan_version=plan.version, plan_digest=plan.digest,
                       plan_path=relative(root, plan_path(store, project.id, plan.version)), budget=plan.document["budget"])
        except (ResearchError, ValueError, OSError) as exc:
            row["planning_error"] = str(exc)[:400] or type(exc).__name__
        row["planning_seconds"] = time.monotonic() - began
        manifest["cases"].append(row)
        write_json(root / "suite.json", manifest)
    digest = fingerprint(canonical(manifest))
    plans = [
        {key: row[key] for key in ("id", "plan_path", "plan_digest")} for row in manifest["cases"] if "plan_digest" in row
    ]
    summary = {"suite_digest": digest, "prepared": len(manifest["cases"]), "planned": len(plans),
               "planning_errors": {row["id"]: row["planning_error"] for row in manifest["cases"]
                                   if "planning_error" in row}}
    if plans:
        write_json(root / "approval-request.json", {**summary, "plans": plans})
    return {**summary, "directory": str(root)}


def validate_suite(root, approval):
    manifest = read(root / "suite.json")
    if manifest["format"] != 1:
        raise ResearchError("unsupported benchmark manifest")
    ids = [row["id"] for row in manifest["cases"]]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(CASES):
        raise ResearchError("invalid benchmark case IDs")
    if not any(row.get("plan_digest") for row in manifest["cases"]):
        raise ResearchError("no plans to review or run; check planning errors and prepare a new suite")
    digest = fingerprint(canonical(manifest))
    if approval != digest:
        raise ResearchError(f"review the plans and give --approve {digest}")
    # Validate the entire approved batch before executing any case.
    for row in manifest["cases"]:
        if "plan_digest" in row:
            store = Store(root / row["id"] / "state")
            plan = read_plan(store, row["project_id"])
            if (plan.version, plan.digest) != (row["plan_version"], row["plan_digest"]):
                raise ResearchError(f"{row['id']} has changed since preparation")
            with store.connection() as connection:
                if connection.execute("SELECT 1 FROM attempts WHERE project_id=? LIMIT 1",
                                      (row["project_id"],)).fetchone():
                    raise ResearchError(f"{row['id']} has already been executed")
    return manifest, digest


def observed_usage(snapshot):
    calls = [row for row in snapshot["model_calls"] if row["status"] not in ("reserved", "not_started")]
    result = {"calls": len(calls), "failed_calls": sum(row["status"] == "failed" for row in calls)}
    for label in ("input_tokens", "output_tokens"):
        values = [row[label] for row in calls if row[label] is not None]
        result["reported_" + label] = sum(values) if values else None
        result[label + "_missing_calls"] = len(calls) - len(values)
    return result


def recorded_interventions(store, pid):
    with store.connection() as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM events WHERE project_id=? AND kind IN ('stop_requested','reporter_requeued')",
            (pid,),
        ).fetchone()[0]


def environment_error(store, snapshot):
    parent = store.project_path(snapshot["id"])
    patterns = ("bwrap:", "error response from daemon", "unable to start container",
                "isolated backend unavailable", "local docker is unavailable")
    for artifact in snapshot["artifacts"]:
        if artifact["name"] not in {"stderr.log", "runner.log"}:
            continue
        path = parent / artifact["path"]
        if not path.resolve().is_relative_to(parent) or not path.is_file():
            continue
        with path.open("rb") as stream:
            evidence = stream.read(1800).decode("utf-8", errors="replace").lower()
        if any(pattern in evidence for pattern in patterns):
            return True
    return False


async def run(root, approval):
    manifest, digest = validate_suite(root, approval)
    # A suite records a single explicit batch approval. A second invocation cannot replace its evidence.
    with (root / "run-started").open("x", encoding="utf-8") as marker:
        marker.write(digest + "\n")
    cases = []
    for row in manifest["cases"]:
        folder = root / row["id"]
        store = Store(folder / "state")
        pid = row["project_id"]
        began = time.monotonic()
        elapsed = None
        phase = "planning"
        approved = False
        result = {"success": False, "completed": False, "checks": {},
                  "code_modification_eligible": bool(row["rubric"].get("patch"))}
        error = row.get("planning_error")
        if "plan_digest" in row:
            try:
                phase = "approval"
                with store.connection() as db:
                    prior = load_approval(db, read_plan(store, pid, db=db))
                approve(store, pid, row["plan_version"], row["plan_digest"])
                approved = True
                phase = "execution"
                workflow = Workflow(store)
                if manifest["provider_type"] == "mock":
                    plan = read_plan(store, pid)
                    router = router_for(plan.document["resources"]["provider"])
                    workflow = Workflow(store, Router(router.roles, {"mock": BenchmarkMock(row["id"])}))
                await workflow.run(pid)
                elapsed = time.monotonic() - began
                phase = "artifact"
                plan = read_plan(store, pid)
                result.update(score(store, plan, status(store, pid), row["rubric"]))
                output = render(store, pid)
                result["research_report"] = relative(root, output)
                phase = "scoring"
            except (ResearchError, ValueError, OSError) as exc:
                error = str(exc)[:400]
                result["success"] = False
        snapshot = status(store, pid)
        cases.append({
            **result, "id": row["id"], "project_id": pid, "state": snapshot["state"], "reason": snapshot["reason"],
            "error": error, "planning_seconds": row["planning_seconds"],
            "execution_seconds": (elapsed if elapsed is not None else time.monotonic() - began)
            if phase in {"execution", "artifact", "scoring"} else None,
            "approval": ("previous" if prior else "batch") if approved else None,
            "usage": observed_usage(snapshot),
            "additional_recorded_interventions": recorded_interventions(store, pid),
            "failures": failure_categories(snapshot, result, phase,
                                           environment_hint=environment_error(store, snapshot)),
            "status_path": f"{row['id']}/status.json", "db_path": f"{row['id']}/state/storage/state.db",
        })
        write_json(folder / "status.json", snapshot)
        write_report(root, manifest, cases, digest)
    return aggregate(cases)


def rate(numerator, denominator):
    return {"passed": numerator, "total": denominator,
            "rate": numerator / denominator if denominator else None}


def aggregate(cases):
    calls = sum(row.get("tool_calls", 0) for row in cases)
    code = [row for row in cases if row["code_modification_eligible"]]
    usage = {}
    for key in ("reported_input_tokens", "reported_output_tokens"):
        values = [row["usage"][key] for row in cases if row["usage"][key] is not None]
        usage[key] = sum(values) if values else None
    approvals = Counter(row["approval"] for row in cases)
    return {
        "task_success_rate": rate(sum(row["success"] for row in cases), len(cases)),
        "tool_call_success_rate": rate(sum(row.get("successful_tools", 0) for row in cases), calls),
        "code_modification_success_rate": rate(sum(row.get("code_modification_success", False) for row in code), len(code)),
        "error_recovery_rate": rate(sum(row.get("recovered_failures", 0) for row in cases),
                                    sum(row.get("recoverable_failures", 0) for row in cases)),
        "research_completion_rate": rate(sum(row["completed"] for row in cases), len(cases)),
        **usage,
        "input_tokens_missing_calls": sum(row["usage"]["input_tokens_missing_calls"] for row in cases),
        "output_tokens_missing_calls": sum(row["usage"]["output_tokens_missing_calls"] for row in cases),
        "model_calls": sum(row["usage"]["calls"] for row in cases),
        "execution_seconds": sum(row["execution_seconds"] or 0 for row in cases),
        "planning_seconds": sum(row["planning_seconds"] for row in cases),
        "human_intervention_count": (int(bool(approvals["batch"])) + approvals["previous"]
                                     + sum(row.get("additional_recorded_interventions", 0) for row in cases)),
    }


def write_report(root, manifest, cases, digest):
    totals = aggregate(cases)
    write_json(root / "results.json", {
        "format": 1, "suite_digest": digest, "provider_type": manifest["provider_type"],
        "model_name": manifest["model_name"], "backend": manifest["backend"], "cases": cases,
        "requested_cases": len(manifest["cases"]),
        "planned_cases": sum("plan_digest" in row for row in manifest["cases"]), "metrics": totals,
    })
    lines = ["# Local LLM benchmark", "", f"Provider type — {manifest['provider_type']}",
             f"Isolation — {manifest['backend']}", f"Recorded cases — {len(cases)}/{len(manifest['cases'])}", "",
             "## Metrics", "", "| Metric | Result |", "|---|---|"]
    for name, value in totals.items():
        if isinstance(value, dict):
            ratio = f"{value['rate']:.1%}" if value["rate"] is not None else "n/a"
            rendered = f"{ratio} ({value['passed']}/{value['total']})"
        else:
            rendered = f"{value:.3f}" if type(value) is float else ("n/a" if value is None else str(value))
        lines.append(f"| {name} | {rendered} |")
    lines += ["", "## Cases", "", "| Case | Pass | Harness state | Failure categories | Evidence |",
              "|---|---|---|---|---|"]
    for row in cases:
        links = f"[status]({row['status_path']})"
        if row.get("research_report"):
            links += f" · [report]({row['research_report']})"
        lines.append(f"| {row['id']} | {'yes' if row['success'] else 'no'} | {row['state']} | "
                     f"{', '.join(row['failures']) or '—'} | {links} |")
    atomic_write(root / "results.md", ("\n".join(lines) + "\n").encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    draft = cmd.add_parser("prepare", description=(
        "Review approval-request.json before running. Planning errors return exit code 1 and count as "
        "failed cases if you approve a partial suite. A suite without plans cannot run."))
    draft.add_argument("directory", type=Path)
    draft.add_argument("--mode", choices=("mock", "vllm"), default="mock")
    draft.add_argument("--provider-config", type=Path)
    draft.add_argument("--case", choices=CASES, action="append")
    draft.add_argument("--backend", choices=("bubblewrap", "docker"), default="bubblewrap")
    draft.add_argument("--nproc", type=int, help=(
        "Bubblewrap only: sandbox.nproc limits threads across the real UID "
        "(32..4096, default 1024; stricter inherited limits still apply)"))
    draft.add_argument("--docker-image")
    draft.add_argument("--command-timeout", type=float)
    draft.add_argument("--budgets", type=Path)
    execute = cmd.add_parser("run", description="Run reviewed plans; planning failures remain in the success rate.")
    execute.add_argument("directory", type=Path)
    execute.add_argument("--approve", required=True, help="reviewed suite_digest from approval-request.json")
    args = parser.parse_args(argv)
    root = args.directory.resolve()
    prior_umask = os.umask(0o077)
    try:
        if args.command == "prepare":
            if args.case and len(set(args.case)) != len(args.case):
                raise ResearchError("select a case at most once")
            data = asyncio.run(prepare(root, args))
        else:
            data = asyncio.run(run(root, args.approve))
        print(canonical(data).decode())
        if args.command == "prepare":
            return 1 if data["planning_errors"] else 0
        return 0 if data["task_success_rate"]["rate"] == 1 else 1
    except (ResearchError, ValueError, OSError) as exc:
        print(f"benchmark: {exc}", file=sys.stderr)
        return 2
    finally:
        os.umask(prior_umask)


if __name__ == "__main__":
    raise SystemExit(main())

