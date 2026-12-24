import re
from dataclasses import asdict
from graphlib import CycleError, TopologicalSorter

from .files import canonical, decode
from .models import Task
from .planning import load_approval
from .policy import Plan
from .providers import ROLES
from .store import ResearchError, Store


def register(store: Store, plan: Plan, tasks: list[Task]) -> None:
    with store.transaction() as db:
        project = store.get(db, plan.project_id)
        if project.plan_version != plan.version or load_approval(db, plan) is None:
            raise ResearchError("task registration requires the current approved plan")
        if project.state not in {"APPROVED", "RUNNING", "ANALYZING"}:
            raise ResearchError("cannot register tasks while the project is stopped")
        if len({task.id for task in tasks}) != len(tasks):
            raise ResearchError("duplicate task ID")
        prior = {row["id"]: task_from_row(row) for row in _rows(db, plan)}
        combined = dict(prior)
        for task in tasks:
            if (
                re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", task.id) is None
                or task.role not in ROLES or task.timeout <= 0 or task.gpu_count < 0
                or task.retry_limit < 0 or task.round_id < 1
            ):
                raise ResearchError("invalid task specification")
            if task.id in prior and task != prior[task.id]:
                raise ResearchError("task ID is already registered")
            combined[task.id] = task
        for task in tasks:
            if any(dep not in combined for dep in task.dependencies):
                raise ResearchError("missing dependency")
            if any(combined[dep].round_id > task.round_id for dep in task.dependencies):
                raise ResearchError("dependency points to a later round")
            if len(set(task.dependencies)) != len(task.dependencies):
                raise ResearchError("duplicate dependency")
        try:
            TopologicalSorter({task.id: task.dependencies for task in combined.values()}).prepare()
        except CycleError as exc:
            raise ResearchError("task dependency cycle") from exc
        new = [task for task in tasks if task.id not in prior]
        if not new:
            return
        for task in new:
            db.execute(
                "INSERT INTO tasks VALUES(?,?,?,?,?,'PENDING',NULL)",
                (plan.project_id, plan.version, task.id, task.round_id,
                 canonical(asdict(task)).decode()),
            )
        for task in new:
            db.executemany(
                "INSERT INTO dependencies VALUES(?,?,?,?)",
                [(plan.project_id, plan.version, task.id, dep) for dep in task.dependencies],
            )
        store.event(db, plan.project_id, "tasks_registered", ids=[task.id for task in new],
                    version=plan.version)


def _rows(db, plan: Plan):
    return list(db.execute(
        "SELECT * FROM tasks WHERE project_id=? AND version=? ORDER BY round_id,rowid",
        (plan.project_id, plan.version),
    ))


def rows(store: Store, plan: Plan):
    with store.connection() as db:
        return _rows(db, plan)


def task_from_row(row) -> Task:
    value = decode(row["spec"])
    value["dependencies"] = tuple(value["dependencies"])
    value["expected"] = tuple(value["expected"])
    return Task(**value)


def ready(store: Store, plan: Plan) -> list[Task]:
    with store.transaction() as db:
        items = _rows(db, plan)
        states = {row["id"]: row["state"] for row in items}
        tasks = [task_from_row(row) for row in items]
        while True:
            changes = []
            for task in tasks:
                if states[task.id] not in {"PENDING", "READY"}:
                    continue
                parents = [states[dep] for dep in task.dependencies]
                if any(status in {"FAILED", "CANCELLED"} for status in parents):
                    changes.append((task.id, "CANCELLED", "dependency_failed"))
                elif states[task.id] == "PENDING" and all(status == "COMPLETED" for status in parents):
                    changes.append((task.id, "READY", None))
            if not changes:
                break
            for task_id, state, reason in changes:
                previous = states[task_id]
                states[task_id] = state
                db.execute(
                    "UPDATE tasks SET state=?,reason=? WHERE project_id=? AND version=? AND id=?",
                    (state, reason, plan.project_id, plan.version, task_id),
                )
                store.event(db, plan.project_id, "task_state", task=task_id, version=plan.version,
                            previous=previous, state=state, reason=reason)
        return [task for task in tasks if states[task.id] == "READY"]

