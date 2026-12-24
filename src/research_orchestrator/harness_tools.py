import difflib
from pathlib import Path

from . import dag, harness_workspace as workspace
from .artifacts import read_file
from .files import canonical, decode
from .harness_protocol import action_args
from .memory import verified_content
from .models import Task, utc_now
from .providers import ProviderError
from .registry import fingerprint
from .store import ResearchError


SCHEMA = """
CREATE TABLE IF NOT EXISTS harness_tools (
 project_id TEXT NOT NULL REFERENCES projects(id), version INTEGER NOT NULL, step INTEGER NOT NULL,
 task_id TEXT NOT NULL, tool TEXT NOT NULL, arguments TEXT NOT NULL,
 job TEXT, observation TEXT, created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,version,step)
);
CREATE TABLE IF NOT EXISTS harness_stops (
 project_id TEXT NOT NULL REFERENCES projects(id), version INTEGER NOT NULL, task_id TEXT NOT NULL,
 PRIMARY KEY(project_id,version,task_id)
);
CREATE TABLE IF NOT EXISTS harness_freeze (
 project_id TEXT NOT NULL REFERENCES projects(id), version INTEGER NOT NULL, selected TEXT NOT NULL,
 PRIMARY KEY(project_id,version)
);
"""


def tools(store, plan):
    with store.connection() as db:
        return [
            {**dict(row), "arguments": decode(row["arguments"]),
             "observation": decode(row["observation"]) if row["observation"] else None}
            for row in db.execute(
                "SELECT * FROM harness_tools WHERE project_id=? AND version=? ORDER BY step",
                (plan.project_id, plan.version),
            )
        ]


def revision(store, plan):
    for row in reversed(tools(store, plan)):
        if row["tool"] == "apply_patch" and row["observation"] and row["observation"]["ok"]:
            return row["observation"]["result"]["revision"]
    return plan.document["harness"]["baseline_sha"]


def make_job(plan, task_id, command_id, code_sha, *, experiment=None, partition="validation",
             deps=(), round_id=1, links=()):
    cfg = plan.document["harness"]
    command = cfg["commands"][command_id]
    experiment_data = cfg["experiments"][experiment] if experiment else None
    spec = {
        "command": command_id, "code_sha": code_sha, "partition": partition,
        "experiment_id": experiment, "parameters": experiment_data["parameters"] if experiment_data else {},
        "hypothesis_ids": sorted(links),
    }
    kind = "harness_test" if command["kind"] == "test" else "harness_experiment"
    return Task(task_id, kind, "executor", tuple(deps), ("result.json",), command["timeout"],
                plan.document["budget"]["retry_limit"], command["gpus"], round_id, spec)


def result(store, plan, task_id, name="metrics.json"):
    artifact = verified_content(store, plan, task_id, name)
    return decode(artifact[3]) if artifact else None


def get_job(store, plan, job_id):
    row = next((row for row in dag.rows(store, plan) if row["id"] == job_id), None)
    if not row or dag.task_from_row(row).kind not in ("harness_test", "harness_experiment"):
        raise ResearchError("unknown process ID")
    if dag.task_from_row(row).settings["partition"] != "validation":
        raise ResearchError("final test process artifacts are outside the Coder scope")
    return row


def log_tail(store, plan, job, stream):
    project = store.project_path(plan.project_id)
    with store.connection() as db:
        row = db.execute(
            """SELECT id FROM attempts WHERE project_id=? AND version=? AND task_id=? ORDER BY rowid DESC LIMIT 1""",
            (plan.project_id, plan.version, job),
        ).fetchone()
    if row is None:
        return ""
    path = project / "experiments" / f"v{plan.version:03d}-{job}" / "attempts" / row["id"] / f"{stream}.log"
    if path.resolve() != path or not path.is_file():
        fallback = path.with_name("runner.log")
        if stream != "stderr" or fallback.resolve() != fallback or not fallback.is_file():
            return ""
        path = fallback
    with path.open("rb") as contents:
        contents.seek(max(0, path.stat().st_size - 1800))
        return contents.read(1800).decode("utf-8", errors="replace")


def observe_job(store, plan, job):
    row = get_job(store, plan, job)
    task = dag.task_from_row(row)
    info = {"id": job, "state": row["state"], "reason": row["reason"], "code_sha": task.settings["code_sha"]}
    with store.connection() as db:
        attempt = db.execute(
            """SELECT exit_code FROM attempts WHERE project_id=? AND version=? AND task_id=?
               ORDER BY rowid DESC LIMIT 1""",
            (plan.project_id, plan.version, job),
        ).fetchone()
    info["exit_code"] = attempt["exit_code"] if attempt else None
    if row["state"] == "COMPLETED":
        data = result(store, plan, job)
        if data:
            info["metrics"] = data["metrics"]
    elif row["state"] in {"FAILED", "CANCELLED"}:
        info["stderr"] = log_tail(store, plan, job, "stderr")
    return info


class ToolRegistry:
    def __init__(self, store, plan):
        self.store, self.plan = store, plan

    def dispatch(self, step, agent_task, name, args):
        try:
            action_args(name, args)
            return {"ok": True, "result": self.handle(step, agent_task, name, args)}
        except (ProviderError, ResearchError, OSError, ValueError) as exc:
            code = ("invalid_arguments" if isinstance(exc, ProviderError) else
                    "scope_or_precondition" if isinstance(exc, ResearchError) else
                    "io_error" if isinstance(exc, OSError) else "invalid_data")
            return {"ok": False, "error": {"code": code, "message": str(exc)[:250]}}

    def handle(self, step, agent_task, name, args):
        plan, store = self.plan, self.store
        cfg = plan.document["harness"]
        if name in ("get_process_status", "read_log", "read_metrics", "stop_process"):
            job = args["id"]
            row = get_job(store, plan, job)
            if name == "get_process_status":
                return observe_job(store, plan, job)
            if name == "read_log":
                return {"id": job, "stream": args["stream"], "tail": log_tail(store, plan, job, args["stream"])}
            if name == "read_metrics":
                metrics = result(store, plan, job)
                if metrics is None:
                    raise ResearchError("process has no verified metrics")
                return metrics
            if row["state"] not in {"RUNNING", "READY", "PENDING"}:
                return {"id": job, "state": row["state"], "stop_requested": False}
            with store.transaction() as db:
                db.execute(
                    "INSERT OR IGNORE INTO harness_stops VALUES(?,?,?)", (plan.project_id, plan.version, job),
                )
                if row["state"] in ("READY", "PENDING"):
                    db.execute(
                        """UPDATE tasks SET state='CANCELLED',reason='tool_stop'
                           WHERE project_id=? AND version=? AND id=? AND state IN ('READY','PENDING')""",
                        (plan.project_id, plan.version, job),
                    )
            return {"id": job, "stop_requested": True}
        current = revision(store, plan)
        source = workspace.snapshot_root(store, plan, current)
        if name == "list_files":
            return {"files": cfg["files"][:100], "revision": current}
        if name == "read_file":
            path = workspace.relative(args["path"])
            if path not in cfg["files"]:
                raise ResearchError("file is not in the registered source set")
            data = workspace.read_source(source, path)
            return {"path": path, "content": data.decode()[:6000], "sha256": fingerprint(data)}
        if name == "search_code":
            matches = []
            for path in cfg["files"]:
                text = workspace.read_source(source, path).decode(errors="replace")
                for line, row in enumerate(text.splitlines(), 1):
                    if args["query"] in row:
                        matches.append({"path": path, "line": line, "text": row[:200]})
                    if len(matches) == 15:
                        return {"matches": matches}
            return {"matches": matches}
        if name == "git_diff":
            baseline = workspace.snapshot_root(store, plan, cfg["baseline_sha"])
            excerpts = []
            for path in cfg["editable"]:
                left = workspace.read_source(baseline, path).decode()
                right = workspace.read_source(source, path).decode()
                excerpts.extend(difflib.unified_diff(left.splitlines(), right.splitlines(),
                                                     f"a/{path}", f"b/{path}", lineterm=""))
            return {"revision": current, "diff": "\n".join(excerpts)[:6000]}
        if name == "apply_patch":
            return workspace.edit(store, plan, current, args)
        if name == "run_test":
            experiment = None
            command_id = args["id"]
            if cfg["commands"].get(command_id, {}).get("kind") != "test":
                raise ResearchError("test command is not approved")
        else:
            experiment = args["id"]
            if cfg["experiments"].get(experiment, {}).get("role") not in ("candidate", "followup"):
                raise ResearchError("experiment is not approved for the Coder")
            command_id = cfg["experiments"][experiment]["command"]
        job = f"h-job-{step}"
        links = [h["id"] for h in plan.document["hypotheses"] if experiment in h["candidate_experiment_ids"]]
        if experiment and not links:
            raise ResearchError("experiment has no approved hypothesis")
        previous = [row for row in dag.rows(store, plan) if row["id"] != job and
                    dag.task_from_row(row).settings.get("command") == command_id and
                    dag.task_from_row(row).settings.get("experiment_id") == experiment and
                    dag.task_from_row(row).settings.get("code_sha") == current]
        if len(previous) > plan.document["budget"]["retry_limit"] and not any(
            row["state"] == "COMPLETED" for row in previous
        ):
            raise ResearchError("identical failing experiment or test exhausted its retry limit")
        finished = next((row for row in previous if row["state"] == "COMPLETED"), None)
        if finished:
            return {**observe_job(store, plan, finished["id"]), "reused": True}
        round_id = next(row["round_id"] for row in dag.rows(store, plan) if row["id"] == agent_task)
        dag.register(store, plan, [make_job(
            plan, job, command_id, current, experiment=experiment, deps=(agent_task,), links=links,
            round_id=round_id,
        )])
        return {"id": job, "state": "PENDING", "background": args.get("background", False)}


def journal(store, plan, step, task_id, action):
    name = action["tool"]
    args = action["arguments"]
    with store.transaction() as db:
        db.execute(
            "INSERT OR IGNORE INTO harness_tools VALUES(?,?,?,?,?,?,NULL,NULL,?)",
            (plan.project_id, plan.version, step, task_id, name, canonical(args).decode(), utc_now()),
        )
    row = next(item for item in tools(store, plan) if item["step"] == step)
    if row["observation"] is not None:
        return True
    if row["job"]:
        observed = observe_job(store, plan, row["job"])
        if observed["state"] in ("PENDING", "READY", "RUNNING", "INTERRUPTED"):
            return False
        response = {"ok": observed["state"] == "COMPLETED", "result": observed}
    else:
        response = ToolRegistry(store, plan).dispatch(step, task_id, name, args)
        info = response.get("result", {})
        if name in ("run_test", "run_experiment") and info.get("state") == "PENDING" and not info["background"]:
            with store.transaction() as db:
                db.execute(
                    "UPDATE harness_tools SET job=? WHERE project_id=? AND version=? AND step=?",
                    (info["id"], plan.project_id, plan.version, step),
                )
            return False
    with store.transaction() as db:
        db.execute(
            "UPDATE harness_tools SET observation=? WHERE project_id=? AND version=? AND step=?",
            (canonical(response).decode(), plan.project_id, plan.version, step),
        )
        store.event(db, plan.project_id, "harness_tool_observed", version=plan.version, step=step, tool=name,
                    ok=response["ok"])
    parent = workspace.root_for(store, plan) / "tools"
    from .files import write_json
    write_json(parent / f"{step:04d}.json", {"tool": name, "arguments": args, "observation": response})
    return True

