import asyncio

from . import dag, harness_tools as tool
from .harness_protocol import TOOLS
from .context import sources_for
from .files import canonical, decode
from .memory import verified_content
from .models import Task
from .scheduler import Reservation
from .store import ResearchError


ENDED = {"COMPLETED", "FAILED", "CANCELLED"}


def model_task(plan, name, role, cycle, *, edges=(), settings=None):
    budget = plan.document["budget"]
    return Task(name, name, role, tuple(edges), ("result.json",), budget["task_timeout"],
                budget["retry_limit"], round_id=cycle, settings=settings or {})


def experiments(store, plan, *, partition="validation"):
    items = []
    for row in dag.rows(store, plan):
        task = dag.task_from_row(row)
        if task.kind != "harness_experiment" or task.settings["partition"] != partition:
            continue
        metric = verified_content(store, plan, task.id, "metrics.json")
        manifest = verified_content(store, plan, task.id, "manifest.json")
        if not metric or not manifest or metric[1] != manifest[1]:
            continue
        record = decode(metric[3])
        metadata = decode(manifest[3])
        if (
            metadata.get("plan_sha") != plan.digest or record.get("partition") != partition
            or metadata.get("code_sha") != task.settings["code_sha"]
            or record.get("code_sha") != task.settings["code_sha"]
        ):
            continue
        items.append({**task.settings, "task": task.id, "attempt": metric[1], "metrics": record["metrics"],
                      "device_mode": record["device_mode"]})
    return items


def evidence(store, plan, partition, revision=None):
    records = experiments(store, plan, partition=partition)
    if partition == "validation":
        revision = revision or tool.revision(store, plan)
        records = [r for r in records if r["code_sha"] == revision or r["experiment_id"] == plan.document["baseline"]]
    results = []
    for hypothesis in plan.document["hypotheses"]:
        key = hypothesis["metric"]
        base = next((r for r in records if r["experiment_id"] == hypothesis["baseline_experiment_id"]), None)
        comparisons = []
        if base:
            for candidate in records:
                if (candidate["experiment_id"] not in hypothesis["candidate_experiment_ids"]
                        or hypothesis["id"] not in candidate["hypothesis_ids"]):
                    continue
                difference = candidate["metrics"][key] - base["metrics"][key]
                improvement = difference if plan.document["evaluation"]["metrics"][key] == "higher" else -difference
                comparisons.append({
                    "baseline": base["experiment_id"], "candidate": candidate["experiment_id"], "metric": key,
                    "baseline_attempt": base["attempt"], "candidate_attempt": candidate["attempt"],
                    "improvement": improvement, "candidate_task": candidate["task"],
                })
        seen = set()
        distinct = []
        for comparison in comparisons:
            if comparison["candidate"] not in seen:
                distinct.append(comparison)
                seen.add(comparison["candidate"])
        signals = [c["improvement"] > hypothesis["minimum_improvement"] for c in distinct]
        verdict = ("supported" if signals and all(signals) else
                   "refuted" if signals and not any(signals) else "inconclusive")
        results.append({"id": hypothesis["id"], "verdict": verdict, "evidence": distinct})
    return results


def findings(store, plan):
    validation = {item["id"]: item for item in evidence(store, plan, "validation")}
    test = {item["id"]: item for item in evidence(store, plan, "test")}
    output = []
    for identifier, result in validation.items():
        final = test[identifier]["verdict"]
        value = result["verdict"]
        status = (
            "supported_on_test" if value == final == "supported"
            else "not_reproduced" if value == "supported" and final == "refuted"
            else "refuted_on_both" if value == final == "refuted"
            else "mixed" if value != "inconclusive" and final != "inconclusive" else "unverified"
        )
        output.append({"id": identifier, "validation_verdict": value, "final_test_verdict": final,
                       "generalization_status": status, "validation_evidence": result["evidence"],
                       "final_test_evidence": test[identifier]["evidence"]})
    return output


def context(store, plan, task, scheduler):
    doc, agent = plan.document, task.settings
    settings = doc["harness"]
    observations = []
    for row in tool.tools(store, plan)[-9:]:
        obs = row["observation"]
        if obs is not None:
            observations.append({"tool": row["tool"], "step": row["step"], **obs})
    current = tool.revision(store, plan)
    budget = doc["budget"]
    resource_usage = scheduler.total()
    result = {
        "contract": "harness-v1", "schema_revision": 2, "topic": doc["topic"], "question": doc["question"],
        "round": task.round_id, "hypotheses": doc["hypotheses"], "metrics": doc["evaluation"]["metrics"],
        "editable": settings["editable"], "experiments": settings["experiments"],
        "commands": {key: item["kind"] for key, item in settings["commands"].items()},
        "observations": observations, "cycle_step": agent.get("cycle_step"),
        "target": agent.get("target"),
        "available_tools": TOOLS,
        "validation": experiments(store, plan)[-12:],
        "comparisons": evidence(store, plan, "validation"),
        "sources": sources_for(store, plan.project_id, doc["references"])[:3],
        "followups_remaining": max(0, budget["followups"] - task.round_id + 1),
        "remaining": {key: max(0, budget[key] - used) for key, used in resource_usage.items()},
    }
    if task.role == "reviewer":
        registry = tool.ToolRegistry(store, plan)
        result["changes"] = registry.handle(0, task.id, "git_diff", {})
    if task.role == "reporter":
        result["final_test"] = findings(store, plan)
        result["observations"] = []
    return result


def read_map(store, plan):
    return {row["id"]: (row["state"], dag.task_from_row(row)) for row in dag.rows(store, plan)}


def registered(store, plan, tasks):
    dag.register(store, plan, tasks)
    return True


def freeze(store, plan, checked, current):
    cfg = plan.document["harness"]
    doc = plan.document
    validation = evidence(store, plan, "validation", current)
    selected = {}
    for item in validation:
        comparisons = item["evidence"]
        if not comparisons:
            return False
        row = min(comparisons, key=lambda r: (-r["improvement"], r["candidate"]))
        for identifier in (row["baseline"], row["candidate"]):
            selected.setdefault(identifier, set()).add(item["id"])
    payload = []
    for i, (identifier, links) in enumerate(sorted(selected.items()), 1):
        sha = cfg["baseline_sha"] if identifier == doc["baseline"] else current
        command = cfg["experiments"][identifier]["command"]
        task = tool.make_job(plan, f"h-final-{i}", command, sha, experiment=identifier,
                             partition="test", deps=(checked,), links=links)
        payload.append(task.settings)
    with store.transaction() as db:
        db.execute("INSERT INTO harness_freeze VALUES(?,?,?)",
                   (plan.project_id, plan.version, canonical(payload).decode()))
        store.event(db, plan.project_id, "harness_methods_frozen", version=plan.version,
                    evaluation=checked, experiments=sorted(selected))
    return True


class HarnessLoop:
    def __init__(self, engine, executor):
        self.engine, self.executor = engine, executor
        self.store, self.plan = executor.store, executor.plan
        self.scheduler = executor.scheduler

    def agent_spent(self):
        with self.store.connection() as db:
            return db.execute(
                """SELECT COALESCE(SUM(u.seconds),0) FROM usage u JOIN attempts a ON a.id=u.attempt_id
                   WHERE a.project_id=? AND a.version=? AND (a.task_id LIKE 'h-agent-%' OR a.task_id LIKE 'h-job-%')""",
                (self.plan.project_id, self.plan.version),
            ).fetchone()[0]

    def advance(self):
        store, plan = self.store, self.plan
        cfg = plan.document["harness"]
        budget = plan.document["budget"]
        rows = read_map(store, plan)
        if "h-baseline" not in rows:
            baseline = plan.document["baseline"]
            return registered(store, plan, [tool.make_job(
                plan, "h-baseline", cfg["experiments"][baseline]["command"], cfg["baseline_sha"], experiment=baseline,
            )])
        if rows["h-baseline"][0] in {"FAILED", "CANCELLED"}:
            return "FAILED", "baseline_failed"
        if rows["h-baseline"][0] != "COMPLETED":
            return False

        with store.connection() as db:
            frozen = db.execute("SELECT selected FROM harness_freeze WHERE project_id=? AND version=?",
                                (plan.project_id, plan.version)).fetchone()
        evals = sorted((task for name, (_, task) in rows.items() if name.startswith("h-eval-")),
                       key=lambda value: value.round_id)
        last_eval = evals[-1] if evals else None
        if frozen:
            choices = decode(frozen["selected"])
            final_ids = tuple(f"h-final-{i}" for i in range(1, len(choices) + 1))
            if not all(name in rows for name in final_ids):
                final = [
                    tool.make_job(plan, name, spec["command"], spec["code_sha"],
                                  experiment=spec["experiment_id"], partition="test",
                                  deps=(last_eval.id,), round_id=last_eval.round_id + 1,
                                  links=spec["hypothesis_ids"])
                    for name, spec in zip(final_ids, choices)
                ]
                return registered(store, plan, final)
            if any(rows[name][0] in {"FAILED", "CANCELLED"} for name in final_ids):
                return "PARTIAL", "final_test_failed"
            if any(rows[name][0] != "COMPLETED" for name in final_ids):
                return False
            if {item["task"] for item in experiments(store, plan, partition="test")} != set(final_ids):
                return "PARTIAL", "final_test_artifacts_invalid"
            if "h-report" not in rows:
                return registered(store, plan, [model_task(plan, "h-report", "reporter", last_eval.round_id + 1,
                                                           edges=final_ids)])
            if rows["h-report"][0] == "FAILED":
                return "PARTIAL", "reporter_failed"
            if rows["h-report"][0] != "COMPLETED":
                return False
            if not all(verified_content(store, plan, "h-report", name) for name in ("manifest.json", "result.json")):
                return "PARTIAL", "reporter_artifact_invalid"
            return "COMPLETED", "harness_evaluated"

        if not last_eval:
            first = next(
                key for key in plan.document["hypotheses"][0]["candidate_experiment_ids"]
                if cfg["experiments"][key]["role"] == "candidate"
            )
            return self.cycle(rows, 1, first, "h-baseline")
        phase = last_eval.round_id
        state = rows[last_eval.id][0]
        if state == "FAILED":
            return "PARTIAL", "evaluator_failed"
        if state != "COMPLETED":
            return False
        proposal = tool.result(store, plan, last_eval.id, "result.json")
        if not proposal:
            return "PARTIAL", "evaluator_artifact_invalid"
        action = proposal["action"]
        if action == "approval":
            return "AWAITING_APPROVAL", "evaluator_requested_approval"
        if action == "conclude":
            current = last_eval.settings["code_sha"]
            if not freeze(store, plan, last_eval.id, current):
                return "INCONCLUSIVE", "insufficient_validation"
            return True
        target = proposal["experiment"]
        proposed_links = set(proposal["hypothesis_ids"])
        expected = {h["id"] for h in plan.document["hypotheses"] if target in h["candidate_experiment_ids"]}
        if not proposed_links or not proposed_links <= expected or target not in cfg["experiments"]:
            return "AWAITING_APPROVAL", "followup_scope_changed"
        if phase > budget["followups"]:
            if not freeze(store, plan, last_eval.id, last_eval.settings["code_sha"]):
                return "INCONCLUSIVE", "insufficient_validation"
            return True
        if action == "revise":
            return self.cycle(rows, phase + 1, target, last_eval.id)
        job_id = f"h-verify-{phase}"
        if job_id not in rows:
            config = cfg["experiments"][target]
            return registered(store, plan, [tool.make_job(
                plan, job_id, config["command"], last_eval.settings["code_sha"], experiment=target,
                deps=(last_eval.id,), round_id=phase, links=proposed_links,
            )])
        if rows[job_id][0] not in ENDED:
            return False
        return registered(store, plan, [model_task(
            plan, f"h-eval-{phase+1}", "evaluator", phase + 1,
            edges=(job_id,) if rows[job_id][0] == "COMPLETED" else (last_eval.id,),
            settings=last_eval.settings,
        )])

    def cycle(self, rows, phase, target, previous):
        plan, store = self.plan, self.store
        all_steps = sorted((task for _, task in rows.values() if task.role == "coder"),
                           key=lambda value: value.settings["step"])
        steps = [task for task in all_steps if task.round_id == phase]
        edge = previous
        if steps:
            last = steps[-1]
            state = rows[last.id][0]
            if state == "FAILED":
                return "PARTIAL", "coder_failed"
            if state != "COMPLETED":
                return False
            action = tool.result(store, plan, last.id, "result.json")
            if not action:
                return "PARTIAL", "coder_artifact_invalid"
            if action["kind"] == "done":
                return self.review(rows, phase, target, last)
            if not tool.journal(store, plan, last.settings["step"], last.id, action):
                return False
            edge = last.id
        budget = plan.document["budget"]
        if len(all_steps) >= budget["steps"]:
            return "PARTIAL", "agent_step_limit"
        if self.agent_spent() + budget["task_timeout"] > budget["agent_seconds"]:
            return "PARTIAL", "agent_time_limit"
        step = len(all_steps) + 1
        return registered(store, plan, [model_task(
            plan, f"h-agent-{step}", "coder", phase, edges=(edge,),
            settings={"step": step, "cycle_step": len(steps) + 1, "target": target},
        )])

    def review(self, rows, phase, target, last):
        plan, store = self.plan, self.store
        jobs = [task for name, (state, task) in rows.items() if name.startswith("h-job-") and state not in ENDED]
        if jobs:
            return False
        current = tool.revision(store, plan)
        test = next(
            (task.id for state, task in rows.values() if task.kind == "harness_test" and state == "COMPLETED"
             and task.settings["code_sha"] == current and tool.result(store, plan, task.id, "result.json")), None,
        )
        candidate = next((item["task"] for item in experiments(store, plan)
                          if item["experiment_id"] == target and item["code_sha"] == current), None)
        if not test or not candidate:
            return "PARTIAL", "verified_test_and_candidate_required"
        review = f"h-review-{phase}"
        if review not in rows:
            return registered(store, plan, [model_task(plan, review, "reviewer", phase,
                                                       edges=(last.id, test, candidate))])
        if rows[review][0] == "FAILED":
            return "AWAITING_APPROVAL", "review_failed"
        if rows[review][0] != "COMPLETED":
            return False
        return registered(store, plan, [model_task(
            plan, f"h-eval-{phase}", "evaluator", phase, edges=(review,), settings={"code_sha": current},
        )])

    async def drive(self):
        plan, store = self.plan, self.store
        active = {}
        try:
            while True:
                for key in [name for name, future in active.items() if future.done()]:
                    active.pop(key).result()
                project = store.load(plan.project_id)
                if project.stop_request:
                    if active:
                        await asyncio.wait(active.values(), timeout=0.1, return_when=asyncio.FIRST_COMPLETED)
                        continue
                    if any(row["state"] == "INTERRUPTED" for row in dag.rows(store, plan)):
                        return self.engine.record(plan, "PAUSED", "interrupted_unconfirmed")
                    return self.engine.record(plan, "PAUSED", project.stop_request)
                if any(row["state"] == "INTERRUPTED" for row in dag.rows(store, plan)):
                    return self.engine.record(plan, "PAUSED", "interrupted_unconfirmed")
                advance = self.advance()
                if isinstance(advance, tuple):
                    if active:
                        await asyncio.wait(active.values(), timeout=0.1, return_when=asyncio.FIRST_COMPLETED)
                        continue
                    return self.engine.record(plan, *advance)
                denial = None
                for job in dag.ready(store, plan):
                    if job.id.startswith("h-job-") and self.agent_spent() + job.timeout > plan.document["budget"]["agent_seconds"]:
                        denial = "agent_time_limit"
                        continue
                    reservation = self.scheduler.reserve(job)
                    if isinstance(reservation, Reservation):
                        active[job.id] = asyncio.create_task(self.executor.execute(reservation))
                    elif reservation.reason != "concurrency_busy":
                        denial = reservation.reason
                if active:
                    await asyncio.wait(active.values(), timeout=0.1, return_when=asyncio.FIRST_COMPLETED)
                elif denial:
                    return self.engine.record(plan, "PARTIAL", denial)
                elif not advance:
                    return self.engine.record(plan, "PARTIAL", "harness_no_progress")
        except ResearchError as exc:
            return self.engine.record(plan, "PARTIAL", "harness_execution_error", note=str(exc))
        finally:
            for future in active.values():
                future.cancel()
            if active:
                await asyncio.gather(*active.values(), return_exceptions=True)

