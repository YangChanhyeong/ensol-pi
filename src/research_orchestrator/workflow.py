import asyncio
import fcntl
import os
from contextlib import contextmanager

from . import dag, evaluation, model_calls
from .execution import Executor
from .files import decode, write_json
from .memory import lookup, remember, verified_content
from .models import Task
from .planning import load_approval, read_plan, verify_snapshots
from .policy import Plan
from .providers import Router
from .scheduler import Reservation, Scheduler
from .store import ResearchError, Store, TERMINAL


class ControllerBusy(ResearchError):
    pass


@contextmanager
def controller(store: Store):
    fd = os.open(store.root / "storage" / "controller.lock",
                 os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ControllerBusy("another controller is running in this workspace") from exc
        yield
    finally:
        os.close(fd)


def status(store: Store, project_id: str) -> dict:
    with store.connection() as db:
        project = store.get(db, project_id)
        tasks = db.execute(
            """SELECT id,version,round_id,state,reason FROM tasks WHERE project_id=?
               ORDER BY version,round_id,rowid""", (project_id,),
        )
        attempts = db.execute(
            """SELECT a.*, u.experiments, u.calls, u.seconds, u.settled FROM attempts a
               JOIN usage u ON u.attempt_id=a.id WHERE a.project_id=? ORDER BY a.rowid""", (project_id,),
        )
        artifacts = db.execute(
            """SELECT attempt_id,name,path,sha256,size,origin FROM artifacts
               WHERE project_id=? ORDER BY attempt_id,name""", (project_id,),
        )
        tokens = db.execute(
            """SELECT version,attempt_id,role,provider,tokens FROM provider_usage
               WHERE project_id=? ORDER BY id""", (project_id,),
        )
        calls, counts = model_calls.status(db, project_id)
        charged = model_calls.token_totals(db, project_id)
        row = db.execute(
            "SELECT body FROM memory WHERE project_id=? AND version=? AND id='decision'",
            (project_id, project.plan_version),
        ).fetchone()
        last = decode(row["body"]) if row else {}
        research = {key: last[key] for key in ("research_status", "research_verdict", "hypotheses", "final_test")
                    if key in last}
        if project.mode == "harness":
            research["hypotheses"] = last.get("hypotheses", [])
        tool_rows = [
            {**dict(item), "arguments": decode(item["arguments"]),
             "observation": decode(item["observation"]) if item["observation"] else None}
            for item in db.execute(
                "SELECT * FROM harness_tools WHERE project_id=? ORDER BY version,step", (project_id,)
            )
        ]
        return {**vars(project), "tasks": [dict(row) for row in tasks],
                "attempts": [dict(row) for row in attempts], "artifacts": [dict(row) for row in artifacts],
                "provider_usage": [{**dict(row), "tokens": decode(row["tokens"])} for row in tokens],
                "model_calls": calls, "model_role_usage": counts,
                "runtime_token_charge": {"input_tokens": charged[0], "output_tokens": charged[1]},
                "research": research, "harness_tools": tool_rows}


def stop(store: Store, project_id: str, cancel: bool = False):
    reason = "cancelled" if cancel else "paused"
    with store.transaction() as db:
        project = store.get(db, project_id)
        if project.state in TERMINAL:
            raise ResearchError("project already ended")
        if project.state in {"NEW", "PLANNING"} and not cancel:
            raise ResearchError("there is no execution to pause")
        if project.state == "PARTIAL" and not cancel:
            return
        if project.stop_request == "cancelled":
            return
        has_attempt = db.execute(
            "SELECT 1 FROM attempts WHERE project_id=? AND ended_at IS NULL", (project_id,)
        ).fetchone()
        if project.state in {"RUNNING", "ANALYZING"} or has_attempt:
            db.execute("UPDATE projects SET stop_request=? WHERE id=?", (reason, project_id))
            store.event(db, project_id, "stop_requested", reason=reason)
        else:
            store.move(db, project_id, "CANCELLED" if cancel else "PAUSED", reason)
            if cancel:
                _cancel_queue(db, project_id, project.plan_version)


def _cancel_queue(db, project_id, version):
    db.execute(
        """UPDATE tasks SET state='CANCELLED',reason='cancelled'
           WHERE project_id=? AND version=? AND state IN ('PENDING','READY','WAITING_APPROVAL')""",
        (project_id, version),
    )


class Workflow:
    def __init__(self, store: Store, router: Router | None = None):
        self.store, self.router = store, router

    @staticmethod
    def _task(plan: Plan, task_id: str, kind: str, role: str, deps=(), round_id=1):
        budget = plan.document["budget"]
        experiment = kind in {"baseline", "candidate", "followup"}
        return Task(
            task_id, kind, role, deps, ("metrics.json" if experiment else "result.json",),
            budget["task_timeout"], budget["retry_limit"], round_id=round_id,
        )

    def initial_tasks(self, plan: Plan) -> list[Task]:
        if plan.document["mode"] == "local_llm":
            from .dynamic_loop import initial_tasks
            return initial_tasks(plan)
        spec = self._task
        return [
            spec(plan, "baseline", "baseline", "executor"),
            spec(plan, "review", "review", "reviewer"),
            spec(plan, "smoke", "smoke", "executor", ("baseline", "review")),
            spec(plan, "candidate", "candidate", "executor", ("baseline", "review", "smoke")),
            spec(plan, "evaluate", "evaluate", "evaluator", ("candidate",)),
            spec(plan, "report_notes", "report", "reporter", ("evaluate",)),
        ]

    def followup_tasks(self, plan: Plan) -> list[Task]:
        return [
            self._task(plan, "followup", "followup", "executor", ("evaluate", "smoke", "review"), 2),
            self._task(plan, "evaluate_followup", "evaluate", "evaluator", ("followup",), 2),
        ]

    def executor(self, plan: Plan) -> Executor:
        if self.router:
            router = self.router
        elif plan.document["mode"] in {"local_llm", "harness"}:
            from .local_planning import router_for
            router = router_for(plan.document["resources"]["provider"])
        else:
            router = Router(plan.document["resources"]["providers"])
        if plan.document["mode"] == "harness":
            sandbox = plan.document["harness"]["sandbox"]
            return Executor(Scheduler(self.store, plan, virtual_gpus=tuple(sandbox["gpu_ids"]),
                                      lease_kind="harness_gpu_" + sandbox["gpu_mode"]), router)
        return Executor(Scheduler(self.store, plan), router)

    async def settle_stop(self, project_id: str) -> dict | None:
        try:
            with controller(self.store):
                project = self.store.load(project_id)
                if not project.stop_request:
                    return None
                plan = read_plan(self.store, project_id, verify_file=False)
                if not await self.executor(plan).reconcile():
                    return self.record(plan, "PAUSED", "interrupted_unconfirmed")
                return self.record(plan, "PAUSED", project.stop_request)
        except ControllerBusy:
            # The running controller sees the persisted request at its next check.
            return None

    def record(self, plan: Plan, state: str, reason: str, comparison=None, note=None) -> dict:
        judged = None
        if plan.document["mode"] == "local_llm":
            from .dynamic_loop import comparisons, outcomes
            judged = outcomes(self.store, plan)
            independent = comparisons(self.store, plan, final=True)
        elif plan.document["mode"] == "harness":
            from .harness_loop import findings
            harness_findings = findings(self.store, plan)
        with self.store.transaction() as db:
            project = self.store.get(db, plan.project_id)
            if project.stop_request and reason != "interrupted_unconfirmed":
                reason = project.stop_request
                state = "CANCELLED" if reason == "cancelled" else "PAUSED"
            data = evaluation.decision(plan, state, reason, comparison, note)
            if plan.document["mode"] == "harness":
                data["hypotheses"] = harness_findings
            if judged is not None:
                final = state in {"COMPLETED", "INCONCLUSIVE", "PARTIAL"}
                data["hypotheses"] = [item if final else {**item, "verdict": "pending"} for item in judged]
                data["research_status"] = (
                    "pending" if not final else
                    "determinate" if judged and all(item["verdict"] != "inconclusive" for item in judged)
                    else "insufficient_evidence"
                )
                data["research_verdict"] = (
                    judged[0]["verdict"] if data["research_status"] == "determinate" and len(judged) == 1 else None
                )
                data["final_test"] = independent
            if project.state == "RUNNING" and state in {"COMPLETED", "INCONCLUSIVE", "PARTIAL"}:
                self.store.move(db, plan.project_id, "ANALYZING")
            if state == "CANCELLED":
                _cancel_queue(db, plan.project_id, plan.version)
            if state == "COMPLETED" and note == "followup_budget_exhausted":
                db.execute(
                    """UPDATE tasks SET state='CANCELLED',reason='optional_budget_exhausted'
                       WHERE project_id=? AND version=? AND round_id=2 AND state IN ('PENDING','READY')""",
                    (plan.project_id, plan.version),
                )
            self.store.move(db, plan.project_id, state, reason)
            if project.stop_request and reason != "interrupted_unconfirmed":
                db.execute("UPDATE projects SET stop_request=NULL WHERE id=?", (plan.project_id,))
            remember(db, plan, "decision", "decision", data)
            for item in plan.document["references"]:
                remember(db, plan, f"reference-{item['id']}", "literature", item)
            for item in plan.document["hypotheses"]:
                verdict = next((result.get("verdict", result.get("validation_verdict"))
                                for result in (data.get("hypotheses") or [])
                                if result["id"] == item["id"]), None)
                remember(db, plan, item["id"], "hypothesis", {**item, "verdict": verdict})
            for attempt in db.execute(
                "SELECT id,task_id,reason FROM attempts WHERE project_id=? AND version=? AND reason IS NOT NULL",
                (plan.project_id, plan.version),
            ):
                remember(db, plan, attempt["id"], "failure", dict(attempt))
            self.store.event(db, plan.project_id, "decision", **data)
        directory = self.store.project_path(plan.project_id) / "decisions"
        if directory.resolve() != directory:
            raise ResearchError("decision path escapes the project")
        write_json(directory / f"v{plan.version:03d}.json", data)
        return data

    async def run(self, project_id: str, *, resume: bool = False) -> dict:
        with controller(self.store):
            project = self.store.load(project_id)
            if project.state in TERMINAL:
                for item in reversed(lookup(self.store, project_id, ("decision",))):
                    if item["version"] == project.plan_version:
                        return item["value"]
                raise ResearchError(f"project ended: {project.reason or project.state}")
            plan = read_plan(self.store, project_id, verify_file=False)
            with self.store.connection() as db:
                if not load_approval(db, plan):
                    raise ResearchError("approve the current plan before execution")
            if project.state == "AWAITING_APPROVAL":
                raise ResearchError("create and approve a new plan")
            if project.state in {"PAUSED", "PARTIAL"} and not resume:
                raise ResearchError("use research resume to continue a paused or partial project")
            executor = self.executor(plan)
            if not await executor.reconcile():
                return self.record(plan, "PAUSED", "interrupted_unconfirmed")
            project = self.store.load(project_id)
            if project.stop_request:
                return self.record(plan, "PAUSED", project.stop_request)
            try:
                read_plan(self.store, project_id)
                verify_snapshots(self.store, plan, executor.router.roles)
            except ResearchError:
                if project.state in {"APPROVED", "RUNNING", "PAUSED", "ANALYZING", "PARTIAL"}:
                    self.record(plan, "AWAITING_APPROVAL", "resource_changed")
                raise

            if plan.document["mode"] == "local_llm":
                from .dynamic_loop import has_mappings
                if not has_mappings(plan):
                    return self.record(plan, "AWAITING_APPROVAL", "hypothesis_mapping_required")
            if project.state == "PARTIAL":
                if project.reason not in {"reporter_failed", "reporter_artifact_invalid", "reporter_budget_exhausted"}:
                    raise ResearchError(f"partial execution needs review: {project.reason}")
                self.requeue_reporter(plan, "h-report" if plan.document["mode"] == "harness" else "report-notes")
            if project.state != "RUNNING":
                self.store.transition(project_id, "RUNNING")
            if plan.document["mode"] == "harness":
                from .harness_loop import HarnessLoop
                return await HarnessLoop(self, executor).drive()
            dag.register(self.store, plan, self.initial_tasks(plan))
            return await self._drive(plan, executor)

    def requeue_reporter(self, plan, reporter_id="report-notes"):
        with self.store.transaction() as db:
            row = db.execute(
                """SELECT * FROM tasks WHERE project_id=? AND version=? AND id=?""",
                (plan.project_id, plan.version, reporter_id),
            ).fetchone()
            if row is None:
                raise ResearchError("the approved plan has no reporter to resume")
            prior = db.execute(
                """SELECT COUNT(*) FROM attempts WHERE project_id=? AND version=?
                   AND task_id=? AND started_at IS NOT NULL""",
                (plan.project_id, plan.version, reporter_id),
            ).fetchone()[0]
            if prior >= 1 + dag.task_from_row(row).retry_limit:
                raise ResearchError("approved Reporter retry limit exhausted")
            db.execute(
                """UPDATE tasks SET state='PENDING',reason=NULL
                   WHERE project_id=? AND version=? AND id=?""",
                (plan.project_id, plan.version, reporter_id),
            )
            self.store.event(db, plan.project_id, "reporter_requeued", version=plan.version)

    async def _drive(self, plan: Plan, executor: Executor) -> dict:
        project_id = plan.project_id
        while True:
            project = self.store.load(project_id)
            if project.stop_request:
                return self.record(plan, "PAUSED", project.stop_request)
            reservations = []
            denials = set()
            try:
                for job in dag.ready(self.store, plan):
                    result = executor.scheduler.reserve(job)
                    if isinstance(result, Reservation):
                        reservations.append(result)
                    else:
                        denials.add(result.reason)
            except ResearchError:
                for reservation in reservations:
                    executor.scheduler.finish(reservation, ok=False, reason="resource_changed", retry=True)
                return self.record(plan, "AWAITING_APPROVAL", "resource_changed")
            if reservations:
                await asyncio.gather(*(executor.execute(work) for work in reservations))
                if any(row["state"] == "INTERRUPTED" for row in dag.rows(self.store, plan)):
                    return self.record(plan, "PAUSED", "interrupted_unconfirmed")
                continue

            self.store.transition(project_id, "ANALYZING")
            if plan.document["mode"] == "local_llm":
                from .dynamic_loop import advance
                if self.store.load(project_id).stop_request:
                    return self.record(plan, "PAUSED", "paused")
                proposal = advance(
                    self.store, plan, next((reason for reason in ("token_budget_exhausted", "budget_exhausted")
                                            if reason in denials), None),
                    executor.scheduler.total(),
                )
                if isinstance(proposal, list):
                    dag.register(self.store, plan, proposal)
                    self.store.transition(project_id, "RUNNING")
                    continue
                state, reason, note = proposal
                return self.record(plan, state, reason, note=note)
            rows = {row["id"]: row["state"] for row in dag.rows(self.store, plan)}
            comparison = evaluation.compare(self.store, plan)
            mandatory = ("baseline", "review", "smoke", "candidate", "evaluate", "report_notes")
            if any(rows.get(task_id) == "FAILED" for task_id in mandatory):
                return self.record(plan, "FAILED", "task_failed", comparison)
            if not all(rows.get(task_id) == "COMPLETED" for task_id in mandatory):
                reason = "budget_exhausted" if "budget_exhausted" in denials else "blocked"
                return self.record(plan, "INCONCLUSIVE", reason, comparison)
            if comparison is None:
                return self.record(plan, "INCONCLUSIVE", "insufficient_verified_evidence")
            proposal = verified_content(self.store, plan, "evaluate", "result.json")
            if proposal is None:
                return self.record(plan, "INCONCLUSIVE", "insufficient_verified_evidence", comparison)
            followup_requested = decode(proposal[3]).get("proposal") == "followup"
            if followup_requested and not plan.document["followup"]:
                return self.record(plan, "AWAITING_APPROVAL", "followup_outside_approval", comparison)
            if followup_requested and "followup" not in rows:
                dag.register(self.store, plan, self.followup_tasks(plan))
                self.store.transition(project_id, "RUNNING")
                continue
            note = None
            if followup_requested and rows.get("evaluate_followup") != "COMPLETED":
                note = "followup_budget_exhausted" if "budget_exhausted" in denials else "followup_failed"
            reason = "simulation_finished" if plan.document["mode"] == "mock" else "fixture_finished"
            return self.record(plan, "COMPLETED", reason, comparison, note)

