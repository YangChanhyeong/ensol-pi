import argparse
import asyncio
import json
import os
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

from . import planning, report, workflow
from .files import decode
from .providers import Router
from .store import ResearchError, Store


def parser() -> argparse.ArgumentParser:
    app = argparse.ArgumentParser(prog="research", description="Offline research workflow")
    app.add_argument("--root", type=Path, default=Path(os.environ.get("RESEARCH_HOME", ".research")))
    commands = app.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="create a project")
    init.add_argument("--topic", required=True)
    init.add_argument("--mode", choices=("mock", "cpu_fixture", "local_llm", "harness"), default="mock")
    plan = commands.add_parser("plan", help="build or review an offline plan")
    plan.add_argument("project_id")
    plan.add_argument("--show", action="store_true", help="show the current plan without changes")
    plan.add_argument("--reference", type=Path, action="append", default=[])
    plan.add_argument("--reference-url", action="append", default=[])
    plan.add_argument("--require-evidence", action=argparse.BooleanOptionalAction, default=None)
    plan.add_argument("--followup", action=argparse.BooleanOptionalAction, default=None)
    plan.add_argument("--planner", choices=("mock", "mock_alt"))
    plan.add_argument("--clear-references", action="store_true")
    plan.add_argument("--regenerate", action="store_true", help="ask the local model to propose a revised design")
    plan.add_argument("--provider-config", type=Path)
    plan.add_argument("--dataset", type=Path, help="register a dataset in a local_llm project")
    plan.add_argument("--harness-config", type=Path, help="register an isolated project and its command policy")
    plan.add_argument("--max-experiments", dest="experiments", type=int)
    plan.add_argument("--max-calls", dest="calls", type=int)
    plan.add_argument("--max-input-tokens", dest="input_tokens", type=int)
    plan.add_argument("--max-output-tokens", dest="output_tokens", type=int)
    plan.add_argument("--max-seconds", dest="seconds", type=float)
    plan.add_argument("--concurrency", type=int)
    plan.add_argument("--task-timeout", type=float)
    plan.add_argument("--retry-limit", type=int)
    approval = commands.add_parser("approve", help="approve the reviewed version")
    approval.add_argument("project_id")
    approval.add_argument("--plan-version", required=True, type=int)
    approval.add_argument("--plan-hash", help="require a matching digest from plan output")
    smoke = commands.add_parser("llm-smoke", help="send one structured request to a configured local endpoint")
    smoke.add_argument("--provider-config", type=Path, required=True)
    for name in ("run", "status", "stop", "resume", "report"):
        command = commands.add_parser(name)
        command.add_argument("project_id")
        if name == "stop":
            command.add_argument("--cancel", action="store_true", help="cancel instead of pausing")
    return app


def _plan(store: Store, args):
    if args.show:
        return asdict(planning.read_plan(store, args.project_id))
    project = store.load(args.project_id)
    if project.mode == "harness":
        from .harness_planning import build
        if args.harness_config is None:
            raise ResearchError("harness planning requires --harness-config")
        return asdict(asyncio.run(build(store, args.project_id, args.harness_config, args.reference)))
    if args.harness_config:
        raise ResearchError("--harness-config requires a harness project")
    previous = None
    if project.plan_version:
        with store.connection() as db:
            row = db.execute(
                "SELECT document FROM plans WHERE project_id=? AND version=?",
                (project.id, project.plan_version),
            ).fetchone()
            previous = decode(row["document"])
    budget = {
        key: getattr(args, key) for key in planning.DEFAULT_BUDGET.keys() | planning.TOKEN_BUDGET.keys()
        if getattr(args, key, None) is not None
    }
    plan = asyncio.run(planning.build(
        store, args.project_id, Router({"planner": args.planner or "mock"}),
        sources=args.reference, urls=args.reference_url, require_evidence=args.require_evidence,
        budget=budget, followup=args.followup, clear_references=args.clear_references,
        planner_selected=args.planner is not None,
        regenerate=args.regenerate,
        local_options={
            "provider": decode(args.provider_config.read_bytes()) if args.provider_config else None,
            "dataset": args.dataset,
        },
    ))
    change = [] if previous is None else [
        key for key, value in plan.document.items() if key != "version" and previous.get(key) != value
    ]
    return {**asdict(plan), "changes": sorted(change)}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "llm-smoke":
            from .smoke import probe
            result = asyncio.run(probe(decode(args.provider_config.read_bytes())))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        store = Store(args.root)
        if args.command == "init":
            result = asdict(store.create_project(args.topic, args.mode))
        elif args.command == "plan":
            result = _plan(store, args)
        elif args.command == "approve":
            result = asdict(planning.approve(store, args.project_id, args.plan_version, args.plan_hash))
        elif args.command in {"run", "resume"}:
            result = asyncio.run(workflow.Workflow(store).run(
                args.project_id, resume=args.command == "resume"
            ))
        elif args.command == "report":
            result = {"path": str(report.render(store, args.project_id))}
        else:
            if args.command == "stop":
                workflow.stop(store, args.project_id, args.cancel)
                asyncio.run(workflow.Workflow(store).settle_stop(args.project_id))
            result = workflow.status(store, args.project_id)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ResearchError, OSError, ValueError, sqlite3.Error) as exc:
        print(f"research: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("research: interrupted; use status and resume to reconcile execution", file=sys.stderr)
        return 130

