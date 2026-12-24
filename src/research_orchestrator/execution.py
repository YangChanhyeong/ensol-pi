import asyncio
import sys
import time
from pathlib import Path

from . import model_calls
from .artifacts import ArtifactError, collect
from .dag import task_from_row
from .files import atomic_write, write_json
from .providers import ProviderError, Router
from .provider_usage import record as record_provider_usage
from .runner import LocalRunner, attempt_path, worker_active, worker_identity
from .scheduler import Reservation, Scheduler
from .store import ResearchError


class Executor:
    def __init__(self, scheduler: Scheduler, router: Router):
        self.scheduler, self.router = scheduler, router
        self.store, self.plan = scheduler.store, scheduler.plan
        self.runner = LocalRunner(self.store, self.plan, scheduler)

    def config(self, work: Reservation) -> dict:
        return {
            "project_id": self.plan.project_id, "version": self.plan.version,
            "plan_sha256": self.plan.digest, "attempt_id": work.id, "task": work.task.id,
            "kind": work.task.kind, "round": work.task.round_id,
            "evaluation": self.plan.document["evaluation"], "seed": 0,
            "resources": self.plan.document["resources"],
            "experiment": work.task.settings,
        }

    def publish(self, work: Reservation, path: Path, origin: str, elapsed: float, exit_code=None):
        config = self.config(work)
        write_json(path / "config.yaml", config)
        analysis = (
            "# 실험 기록\n\n승인된 지표와 평가 분할의 측정을 기록했다.\n"
            if work.task.is_experiment else "# 작업 기록\n\n구조화된 작업 결과를 기록했다.\n"
        )
        atomic_write(path / "analysis.md", analysis.encode())
        payload = work.task.expected + ("config.yaml", "runner.log", "analysis.md")
        raw = collect(path, payload, origin)
        worker_digest = self.plan.document["resources"].get("worker_sha256")
        write_json(path / "manifest.json", {
            **config, "origin": origin, "is_mock": origin == "mock",
            "version_control": "missing", "worker_sha256": worker_digest,
            "environment": {"python": list(sys.version_info[:3]), "platform": sys.platform},
            "usage_seconds": elapsed, "exit_code": exit_code,
            "files": {item.name: {"sha256": item.sha256, "size": item.size} for item in raw},
        })
        artifacts = collect(path, payload + ("manifest.json",), origin)
        self.scheduler.finish(work, ok=True, elapsed=elapsed, exit_code=exit_code, artifacts=artifacts)
        if work.task.is_experiment:
            # The per-attempt artifacts remain authoritative. These files are convenience copies.
            top = path.parent.parent
            for item in artifacts:
                name = item.name
                if name == "runner.log":
                    atomic_write(top / "logs" / f"{work.id}.log", (path / name).read_bytes())
                else:
                    atomic_write(top / name, (path / name).read_bytes())

    def failure(
        self, work, path, reason, *, elapsed=None, confirmed=True, retry=False, exit_code=None
    ):
        artifacts = []
        origin = work.request.kind
        if confirmed:
            for name in ("runner.log", "config.yaml", "result.json"):
                try:
                    artifacts.extend(collect(path, (name,), origin))
                except (ArtifactError, OSError):
                    continue
        self.scheduler.finish(
            work, ok=False, reason=reason, confirmed=confirmed, retry=retry,
            elapsed=elapsed, exit_code=exit_code, artifacts=artifacts,
        )

    async def execute(self, work: Reservation):
        if work.request.kind == "harness_exec":
            from .harness_runner import HarnessRunner
            return await HarnessRunner(self.scheduler).execute(work)
        path = attempt_path(self.store, self.plan, work)
        begin = time.monotonic()
        try:
            path.mkdir(parents=True, mode=0o700)
            write_json(path / "config.yaml", self.config(work))
            cpu = work.request.kind in {"cpu_fixture", "trusted_cpu"}
            provider_id = "local_cpu" if cpu else self.router.roles[work.task.role]
            is_mock = False if cpu else self.router.providers[provider_id].describe_capabilities().is_mock
            self.scheduler.start(work, provider_id, is_mock)
            if cpu:
                spawn = await self.runner.run(work)
                reason = await self.wait_for_cpu(work, path, work.task.timeout - (time.monotonic() - begin))
                elapsed = time.monotonic() - begin
                if reason is not None:
                    active = worker_active(path)
                    if not active:
                        await spawn.process.wait()
                    return self.failure(
                        work, path, "interrupted_unconfirmed" if active else reason,
                        elapsed=elapsed, confirmed=not active, retry=reason != "cancelled",
                        exit_code=spawn.process.returncode,
                    )
                code = await spawn.process.wait()
                receipt = self.runner.receipt(path, work)
                if code or receipt is None or receipt.exit_code != code:
                    return self.failure(work, path, "runner_failed", elapsed=elapsed,
                                        exit_code=code, retry=True)
                self.scheduler.handle(work, receipt.pid, receipt.process_start)
                self.publish(work, path, work.request.kind, elapsed, code)
            else:
                context = {
                    "allow_followup": work.task.round_id == 1 and self.plan.document["followup"],
                }
                if work.request.kind == "local_provider":
                    if self.plan.document["mode"] == "harness":
                        from .harness_loop import context as harness_context
                        context = harness_context(self.store, self.plan, work.task, self.scheduler)
                    else:
                        from .context import execution_context
                        context = execution_context(self.store, self.plan, work.task)
                result = await self.dispatch(work, context, begin)
                if result is None:
                    stop = self.store.load(self.plan.project_id).stop_request
                    return self.failure(work, path, stop or "paused", elapsed=time.monotonic() - begin,
                                        retry=stop != "cancelled")
                with self.store.transaction() as db:
                    model_calls.finish(db, work.id, usage=result.token_usage, seconds=time.monotonic() - begin)
                    if result.token_usage:
                        record_provider_usage(db, self.plan.project_id, self.plan.version,
                                              work.task.role, result, work.id)
                origin = "mock" if result.is_mock else "local_llm"
                atomic_write(path / "runner.log", f"provider={result.provider_id} origin={origin}\n".encode())
                if work.task.is_experiment:
                    write_json(path / "metrics.json", {**result.payload, "origin": "mock", "is_mock": True})
                else:
                    write_json(path / "result.json", result.payload)
                    if work.request.kind == "local_provider" and work.task.role == "reviewer" and not result.payload["accepted"]:
                        return self.failure(work, path, "review_rejected", elapsed=time.monotonic() - begin)
                self.publish(work, path, origin, time.monotonic() - begin)
        except TimeoutError:
            self.failure(work, path, "timeout", elapsed=time.monotonic() - begin,
                         retry=work.task.role != "reporter" or work.request.kind != "local_provider")
        except (ResearchError, OSError, ValueError) as exc:
            provider_error = isinstance(exc, ProviderError)
            retries = False
            if provider_error:
                with self.store.transaction() as db:
                    model_calls.finish(db, work.id, usage=exc.token_usage, error=exc.category,
                                       detail=str(exc), seconds=time.monotonic() - begin)
                    if exc.token_usage:
                        record_provider_usage(db, self.plan.project_id, self.plan.version,
                                              work.task.role, exc, work.id)
                    if work.request.kind == "local_provider" and exc.category in model_calls.FORMAT_ERRORS:
                        count, _ = model_calls.feedback(db, self.plan.project_id, self.plan.version, work.task.id)
                        provider = self.plan.document["resources"]["provider"]
                        retries = count <= provider.get("format_retries", 0)
                    else:
                        retries = exc.retryable and work.task.role != "reporter"
            live = worker_active(path)
            if not live and not (path / "runner.log").exists():
                atomic_write(path / "runner.log", str(exc).encode())
            reason = ("artifact_invalid" if isinstance(exc, ArtifactError)
                      else exc.category if provider_error else "attempt_failed")
            self.failure(work, path, reason if not live else "interrupted_unconfirmed",
                         elapsed=time.monotonic() - begin, confirmed=not live,
                         retry=retries)

    async def dispatch(self, work, context, begin):
        if work.request.kind != "local_provider":
            message = self.router.dispatch(work.task, work.id, context)
            return await asyncio.wait_for(message, timeout=work.task.timeout)
        deadline = begin + work.task.timeout
        if time.monotonic() >= deadline:
            raise TimeoutError()
        with self.store.transaction() as db:
            if self.store.get(db, self.plan.project_id).stop_request:
                return None
            _, feedback = model_calls.feedback(db, self.plan.project_id, self.plan.version, work.task.id)
            model_calls.start(db, work.id)
        if feedback:
            context = {**context, "format_feedback": feedback}
        request = asyncio.create_task(self.router.dispatch(work.task, work.id, context))
        try:
            while True:
                if self.store.load(self.plan.project_id).stop_request:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                done, _ = await asyncio.wait({request}, timeout=min(remaining, 0.1))
                if done:
                    return request.result()
        finally:
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)

    async def wait_for_cpu(self, work: Reservation, path: Path, remaining: float) -> str | None:
        until = time.monotonic() + max(0.0, remaining)
        saved = False
        while worker_active(path):
            identity = worker_identity(path, work)
            if identity and not saved:
                self.scheduler.handle(work, identity.pid, identity.process_start)
                saved = True
            stop = self.store.load(self.plan.project_id).stop_request
            expired = time.monotonic() >= until
            if (stop or expired) and (identity is not None or expired):
                await self.runner.cancel(path, work)
                return stop or "timeout"
            await asyncio.sleep(0.025)
        return None

    async def reconcile(self) -> bool:
        with self.store.connection() as db:
            attempts = list(db.execute(
                """SELECT a.*,t.spec FROM attempts a JOIN tasks t
                   ON a.project_id=t.project_id AND a.version=t.version AND a.task_id=t.id
                   WHERE a.project_id=? AND a.version=? AND a.ended_at IS NULL""",
                (self.plan.project_id, self.plan.version),
            ))
        unresolved = False
        for row in attempts:
            task = task_from_row(row)
            with self.store.connection() as db:
                gpus = tuple(item[0] for item in db.execute(
                    "SELECT resource_id FROM leases WHERE attempt_id=? ORDER BY resource_id", (row["id"],)
                ))
            work = Reservation(row["id"], task, self.scheduler.request(task), gpus)
            if work.request.kind == "harness_exec":
                from .harness_runner import HarnessRunner
                if not await HarnessRunner(self.scheduler).reconcile(work, row):
                    unresolved = True
                continue
            path = attempt_path(self.store, self.plan, work)
            elapsed = max(0.0, time.time() - row["started_epoch"]) if row["started_epoch"] else 0.0
            reason = None
            if worker_active(path):
                identity = worker_identity(path, work)
                # The child can hold the guard before its first durable handle write.
                ready_until = time.monotonic() + min(0.5, max(0.0, task.timeout - elapsed))
                while identity is None and worker_active(path) and time.monotonic() < ready_until:
                    await asyncio.sleep(0.025)
                    identity = worker_identity(path, work)
                if identity is None and worker_active(path):
                    self.failure(work, path, "interrupted_unconfirmed", confirmed=False)
                    unresolved = True
                    continue
                current_elapsed = max(0.0, time.time() - row["started_epoch"]) if row["started_epoch"] else elapsed
                reason = await self.wait_for_cpu(work, path, task.timeout - current_elapsed)
            if worker_active(path):
                self.failure(work, path, "interrupted_unconfirmed", confirmed=False)
                unresolved = True
                continue
            receipt = self.runner.receipt(path, work) if work.request.kind in {"cpu_fixture", "trusted_cpu"} else None
            if receipt and receipt.exit_code == 0 and not reason:
                try:
                    seconds = max(receipt.worker_seconds, receipt.ended_epoch - row["started_epoch"])
                    self.scheduler.handle(work, receipt.pid, receipt.process_start)
                    self.publish(work, path, work.request.kind, seconds, receipt.exit_code)
                    continue
                except (ResearchError, OSError, ValueError):
                    reason = "artifact_invalid"
            self.failure(work, path, reason or "interrupted", retry=reason != "cancelled")
        return not unresolved

