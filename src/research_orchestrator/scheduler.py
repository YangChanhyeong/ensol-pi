import time
from dataclasses import dataclass
from uuid import uuid4

from . import model_calls
from .artifacts import Artifact
from .dag import task_from_row
from .models import Task, utc_now
from .planning import load_approval, read_plan, verify_snapshots
from .policy import Plan, Request, Verdict, check
from .store import ResearchError, Store


@dataclass(frozen=True)
class Reservation:
    id: str
    task: Task
    request: Request
    gpus: tuple[str, ...] = ()


TOTAL = """SELECT COALESCE(SUM(u.experiments),0) experiments, COALESCE(SUM(u.calls),0) calls,
                  COALESCE(SUM(u.seconds),0) seconds FROM usage u
           JOIN attempts a ON a.id=u.attempt_id WHERE a.project_id=?"""


class Scheduler:
    def __init__(self, store: Store, plan: Plan, *, virtual_gpus: tuple[str, ...] = (), lease_kind="virtual_gpu"):
        self.store, self.plan = store, plan
        self.virtual_gpus = virtual_gpus
        self.lease_kind = lease_kind

    def request(self, task: Task) -> Request:
        if self.plan.document["mode"] == "harness" and task.role == "executor":
            return Request("harness_exec", task.settings["command"], task_kind=task.kind, gpu_count=task.gpu_count)
        if self.plan.document["mode"] == "harness":
            return Request("local_provider", self.plan.document["resources"]["providers"].get(task.role),
                           task_kind=task.role)
        if self.plan.document["mode"] == "local_llm":
            resources = self.plan.document["resources"]
            if task.role == "executor":
                return Request("trusted_cpu", resources["dataset"]["id"], task_kind=task.kind)
            return Request("local_provider", resources["providers"].get(task.role), task_kind=task.role)
        use_cpu = self.plan.document["mode"] == "cpu_fixture" and task.role == "executor"
        return Request("cpu_fixture", "builtin-linear-v1", task_kind=task.kind) if use_cpu else Request("mock")

    def reserve(self, task: Task) -> Reservation | Verdict:
        plan = self.plan
        budget = plan.document["budget"]
        request = self.request(task)
        verify_snapshots(self.store, plan)
        with self.store.transaction() as db:
            project = self.store.get(db, plan.project_id)
            if project.state != "RUNNING" or project.stop_request:
                return Verdict("wait", "project_stopped")
            current = read_plan(self.store, plan.project_id, db=db)
            verdict = check(request, current, load_approval(db, current))
            if verdict.action != "allow" or current.digest != plan.digest:
                return Verdict("wait", "approval_changed")
            row = db.execute(
                "SELECT * FROM tasks WHERE project_id=? AND version=? AND id=?",
                (plan.project_id, plan.version, task.id),
            ).fetchone()
            if row is None or row["state"] != "READY" or task_from_row(row) != task:
                return Verdict("wait", "task_not_ready")
            active = db.execute(
                "SELECT COUNT(*) FROM attempts WHERE project_id=? AND ended_at IS NULL",
                (plan.project_id,),
            ).fetchone()[0]
            if active >= budget["concurrency"]:
                return Verdict("wait", "concurrency_busy")
            available = []
            if task.gpu_count:
                if task.gpu_count > len(self.virtual_gpus):
                    return Verdict("deny", "gpu_not_approved")
                busy = {row[0] for row in db.execute("SELECT resource_id FROM leases")}
                available = [gpu for gpu in self.virtual_gpus if gpu not in busy][:task.gpu_count]
                if len(available) != task.gpu_count:
                    return Verdict("wait", "resource_busy")
            used = db.execute(TOTAL, (plan.project_id,)).fetchone()
            experiments = int(task.is_experiment)
            calls = int(request.kind in {"mock", "local_provider"})
            if any(
                used[key] + amount > budget[key]
                for key, amount in (("experiments", experiments), ("calls", calls), ("seconds", task.timeout))
            ):
                return Verdict("wait", "budget_exhausted")
            local = request.kind == "local_provider"
            caps = model_calls.token_limits(plan, request.resource_id) if local else (0, 0)
            if any(caps):
                charged = model_calls.token_totals(db, plan.project_id)
                if any(used_tokens + cap > budget[key] for used_tokens, cap, key in zip(
                    charged, caps, ("input_tokens", "output_tokens")
                )):
                    return Verdict("wait", "token_budget_exhausted")
            attempt = uuid4().hex
            db.execute(
                """INSERT INTO attempts(id,project_id,version,task_id,state,reserved_at)
                   VALUES(?,?,?,?,'RESERVED',?)""",
                (attempt, plan.project_id, plan.version, task.id, utc_now()),
            )
            db.execute("INSERT INTO usage VALUES(?,?,?,?,0)", (attempt, experiments, calls, task.timeout))
            if local:
                model_calls.reserve(db, attempt, plan.project_id, plan.version, "run", task.role,
                                    request.resource_id, caps, attempt)
            for gpu in available:
                db.execute("INSERT OR IGNORE INTO resources VALUES(?,?,'{}')", (gpu, self.lease_kind))
                db.execute("INSERT INTO leases VALUES(?,?)", (gpu, attempt))
            db.execute(
                "UPDATE tasks SET state='RUNNING',reason=NULL WHERE project_id=? AND version=? AND id=?",
                (plan.project_id, plan.version, task.id),
            )
            self.store.event(db, plan.project_id, "attempt_reserved", task=task.id, attempt=attempt)
        return Reservation(attempt, task, request, tuple(available))

    def start(self, work: Reservation, provider_id: str, is_mock: bool) -> None:
        with self.store.transaction() as db:
            project = self.store.get(db, self.plan.project_id)
            if project.stop_request or project.state != "RUNNING":
                raise ResearchError("project stopped before attempt started")
            changed = db.execute(
                """UPDATE attempts SET state='RUNNING',provider_id=?,is_mock=?,started_at=?,started_epoch=?
                   WHERE id=? AND state='RESERVED'""",
                (provider_id, is_mock, utc_now(), time.time(), work.id),
            ).rowcount
            if changed != 1:
                raise ResearchError("attempt already started")

    def handle(self, work: Reservation, pid: int, identity: str) -> None:
        with self.store.transaction() as db:
            db.execute(
                "UPDATE attempts SET pid=?,process_start=? WHERE id=? AND ended_at IS NULL",
                (pid, identity, work.id),
            )

    def total(self) -> dict:
        with self.store.connection() as db:
            return dict(db.execute(TOTAL, (self.plan.project_id,)).fetchone())

    def finish(
        self, work: Reservation, *, ok: bool, reason: str | None = None,
        elapsed: float | None = None, confirmed: bool = True, retry: bool = False,
        exit_code: int | None = None, artifacts: list[Artifact] | None = None,
    ) -> None:
        plan = self.plan
        with self.store.transaction() as db:
            row = db.execute("SELECT * FROM attempts WHERE id=?", (work.id,)).fetchone()
            if row is None or row["project_id"] != plan.project_id or row["version"] != plan.version:
                raise ResearchError("reservation does not belong to approved plan")
            if row["ended_at"] is not None:
                return
            if not confirmed:
                state, task_state = "INTERRUPTED", "INTERRUPTED"
                db.execute("UPDATE attempts SET state=?,reason=? WHERE id=?", (state, reason, work.id))
            else:
                model_calls.recover(db, work.id, reason)
                state = "COMPLETED" if ok else {
                    "paused": "CANCELLED", "cancelled": "CANCELLED",
                    "interrupted": "INTERRUPTED", "timeout": "FAILED",
                }.get(reason, "FAILED")
                prior = db.execute(
                    "SELECT COUNT(*) FROM attempts WHERE project_id=? AND version=? AND task_id=?",
                    (plan.project_id, plan.version, work.task.id),
                ).fetchone()[0]
                task_state = "PENDING" if retry and prior <= work.task.retry_limit else state
                if state == "INTERRUPTED" and task_state != "PENDING":
                    task_state = "FAILED"
                db.execute(
                    "UPDATE attempts SET state=?,ended_at=?,reason=?,exit_code=? WHERE id=?",
                    (state, utc_now(), reason, exit_code, work.id),
                )
                if row["started_at"] is None:
                    db.execute(
                        "UPDATE usage SET experiments=0,calls=0,seconds=0,settled=1 WHERE attempt_id=?",
                        (work.id,),
                    )
                elif elapsed is None:
                    db.execute("UPDATE usage SET settled=1 WHERE attempt_id=?", (work.id,))
                else:
                    db.execute(
                        "UPDATE usage SET seconds=?,settled=1 WHERE attempt_id=?",
                        (max(0.0, elapsed), work.id),
                    )
                db.execute("DELETE FROM leases WHERE attempt_id=?", (work.id,))
                for item in artifacts or []:
                    path = f"experiments/v{plan.version:03d}-{work.task.id}/attempts/{work.id}/{item.name}"
                    db.execute(
                        "INSERT INTO artifacts VALUES(?,?,?,?,?,?,?)",
                        (plan.project_id, work.id, item.name, path, item.sha256, item.size, item.origin),
                    )
            db.execute(
                "UPDATE tasks SET state=?,reason=? WHERE project_id=? AND version=? AND id=?",
                (task_state, reason, plan.project_id, plan.version, work.task.id),
            )
            self.store.event(db, plan.project_id, "attempt_state", task=work.task.id,
                             attempt=work.id, state=state, reason=reason)

