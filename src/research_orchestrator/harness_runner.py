import asyncio
import csv
import fcntl
import io
import math
import os
import shutil
import sys
import time

from . import harness_sandbox as sandbox, harness_workspace as workspace
from .artifacts import collect, read_file
from .files import atomic_write, decode, write_json
from .harness_config import SUPERVISOR, verify
from .local_planning import dataset_bytes
from .planning import load_approval, read_plan
from .registry import fingerprint
from .runner import attempt_path, identity_at, worker_active, worker_identity
from .store import ResearchError
from .dynamic_worker import scores


def parse_predictions(payload, descriptor):
    if descriptor["format"] == "csv":
        rows = csv.DictReader(io.StringIO(payload.decode("utf-8")))
        field = descriptor["column"]
        if not rows.fieldnames or rows.fieldnames.count(field) != 1:
            raise ResearchError("predictions CSV is missing its approved column")
        try:
            return [float(item[field]) for item in rows]
        except (TypeError, ValueError) as exc:
            raise ResearchError("predictions CSV contains a nonnumeric row") from exc
    value = decode(payload)
    if descriptor["format"] == "json_object":
        if not isinstance(value, dict) or set(value) != {"predictions"}:
            raise ResearchError("prediction JSON must contain a predictions array")
        return value["predictions"]
    return value


class HarnessRunner:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.plan, self.store = scheduler.plan, scheduler.store

    def stage(self, work, path):
        verify(self.store, self.plan)
        settings = self.plan.document["harness"]
        spec = work.task.settings
        command = settings["commands"][spec["command"]]
        planned = self.plan.document
        if (
            spec["partition"] not in {"validation", "test"} or work.task.gpu_count != command["gpus"]
            or len(work.gpus) != command["gpus"] or not set(work.gpus) <= set(settings["sandbox"]["gpu_ids"])
        ):
            raise ResearchError("partition or device lease is outside the approved execution")
        if command["kind"] == "test":
            if spec["partition"] != "validation" or spec["experiment_id"] is not None or spec["parameters"]:
                raise ResearchError("test request does not match the approved registration")
        else:
            experiment = settings["experiments"].get(spec["experiment_id"])
            if not experiment or (experiment["command"], experiment["parameters"]) != (
                spec["command"], spec["parameters"]
            ):
                raise ResearchError("experiment arguments are outside the approved registration")
            allowed = {
                h["id"] for h in planned["hypotheses"]
                if spec["experiment_id"] in [h["baseline_experiment_id"], *h["candidate_experiment_ids"]]
            }
            if not set(spec["hypothesis_ids"]) <= allowed or (
                experiment["role"] == "baseline" and spec["code_sha"] != settings["baseline_sha"]
            ):
                raise ResearchError("experiment mapping or baseline revision is outside the approval")
        source = workspace.snapshot_root(self.store, self.plan, spec["code_sha"])
        if spec["partition"] == "test":
            self.check_final(work)
        code, inputs, output = (path / key for key in ("code", "input", "output"))
        for directory in (code, inputs, output):
            directory.mkdir()
            directory.chmod(0o755)
        output.chmod(0o777)  # The mount is inside a private attempt directory.
        for name in settings["files"]:
            destination = code / name
            atomic_write(destination, workspace.read_source(source, name))
            destination.chmod(0o444)
            for parent in destination.parents:
                if parent == code:
                    break
                parent.chmod(0o755)
        doc = self.plan.document
        data = decode(dataset_bytes(self.store.project_path(self.plan.project_id), doc["resources"]["dataset"]))
        split = spec["partition"]
        for name, value in (
            ("train.json", data["train"]), ("features.json", [item["x"] for item in data[split]]),
            ("config.json", spec["parameters"]),
        ):
            write_json(inputs / name, value)
            (inputs / name).chmod(0o444)
        if settings["weights_sha"]:
            source = workspace.regular(workspace.root_for(self.store, self.plan), "weights")
            shutil.copyfile(source, inputs / "weights")
            if workspace.file_digest(inputs / "weights") != settings["weights_sha"]:
                raise ResearchError("weights changed during staging")
            (inputs / "weights").chmod(0o444)
        request = settings["sandbox"]
        args = sandbox.command(request, work.id, command["argv"], code, inputs, output, work.gpus)
        data = {"attempt": work.id, "backend": request["backend"], "argv": args,
                "memory_mb": request["memory_mb"], "cpu_seconds": max(1, math.ceil(command["timeout"])),
                "cleanup": [*sandbox.docker_prefix(), "rm", "-f", sandbox.container_name(work.id)]
                if request["backend"] == "docker" else []}
        if request["backend"] == "bubblewrap":
            # Plans predating sandbox.nproc approved the old fixed limit.
            data["nproc"] = request.get("nproc", 128)
        write_json(path / "launch.json", data)
        write_json(path / "config.yaml", {
            "plan_sha": self.plan.digest, "task": work.task.id, "attempt_id": work.id, **spec,
            "source_commit": settings["commit"], "command": command["argv"],
            "gpu_mode": request["gpu_mode"], "gpu_ids": work.gpus,
        })

    def check_final(self, work):
        with self.store.connection() as db:
            row = db.execute(
                "SELECT selected FROM harness_freeze WHERE project_id=? AND version=?",
                (self.plan.project_id, self.plan.version),
            ).fetchone()
        if row is None or work.task.settings not in decode(row["selected"]):
            raise ResearchError("final test requires a frozen approved method")

    async def start(self, work, path):
        current = read_plan(self.store, self.plan.project_id)
        with self.store.connection() as db:
            approval = load_approval(db, current)
            if not approval or current.digest != self.plan.digest or approval.digest != current.digest:
                raise ResearchError("approved harness plan changed")
        path.mkdir(parents=True, exist_ok=False)
        begin = time.monotonic()
        if current.document["harness"]["sandbox"]["backend"] == "docker" and not await sandbox.docker_clean(work.id):
            raise ResearchError("local Docker is unavailable or the attempt container already exists")
        self.stage(work, path)
        code = SUPERVISOR.read_bytes()
        if fingerprint(code) != current.document["harness"]["supervisor_sha"]:
            raise ResearchError("supervisor digest changed")
        atomic_write(path / "supervisor.py", code)
        self.scheduler.start(work, "isolated_" + current.document["harness"]["sandbox"]["backend"], False)
        guard = os.open(path / "worker.lock", os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-B", str(path / "supervisor.py"), cwd=path,
                env=sandbox.ENV, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL, start_new_session=True, pass_fds=(guard,),
            )
        finally:
            os.close(guard)
        return process, begin

    def stop_reason(self, work):
        project = self.store.load(self.plan.project_id)
        if project.stop_request:
            return project.stop_request
        with self.store.connection() as db:
            stopped = db.execute(
                "SELECT 1 FROM harness_stops WHERE project_id=? AND version=? AND task_id=?",
                (self.plan.project_id, self.plan.version, work.task.id),
            ).fetchone()
        return "tool_stop" if stopped else None

    async def wait(self, work, path, remaining):
        from .runner import LocalRunner
        stop = None
        until = time.monotonic() + max(0, remaining)
        while worker_active(path):
            identity = worker_identity(path, work)
            if identity:
                self.scheduler.handle(work, identity.pid, identity.process_start)
            stop = self.stop_reason(work) or ("timeout" if time.monotonic() >= until else None)
            if stop:
                if identity:
                    await LocalRunner.cancel(path, work)
                    break
                elif time.monotonic() >= until:
                    break
            await asyncio.sleep(0.04)
        return stop

    async def clean(self, work, path):
        if worker_active(path):
            return False
        backend = self.plan.document["harness"]["sandbox"]["backend"]
        if backend == "docker" and (path / "worker.lock").exists():
            return await sandbox.docker_clean(work.id)
        if (path / "process.json").is_file():
            obj = decode(read_file(path, "process.json"))
            if identity_at(obj["pid"]) == obj["process_start"]:
                return False
        return True

    def publish(self, work, path, receipt, elapsed):
        spec = work.task.settings
        settings = self.plan.document["harness"]
        config = settings["commands"][spec["command"]]
        result = {"exit_code": 0, "partition": spec["partition"], "code_sha": spec["code_sha"]}
        names = ["config.yaml", "receipt.json"]
        if config["kind"] == "experiment":
            descriptor = config["predictions"]
            payload = read_file(path / "output", descriptor["path"], 512 * 1024)
            values = parse_predictions(payload, descriptor)
            data = decode(dataset_bytes(self.store.project_path(self.plan.project_id),
                                        self.plan.document["resources"]["dataset"]))
            expected = [row["y"] for row in data[spec["partition"]]]
            if (
                not isinstance(values, list) or len(values) != len(expected)
                or any(type(value) not in (float, int) or not -1e9 <= value <= 1e9 for value in values)
                or data["kind"] == "classification" and any(value not in (0, 1) for value in values)
            ):
                raise ResearchError("predictions do not match the approved evaluation format")
            measured = scores(values, expected)
            result["metrics"] = {key: measured[key] for key in self.plan.document["evaluation"]["metrics"]}
            result["origin"] = "harness_measurement"
            result["test_count"] = len(expected)
            result["is_mock"] = False
            result["device_mode"] = settings["sandbox"]["gpu_mode"] if work.gpus else "cpu"
            write_json(path / "predictions.json", {"predictions": values, "source_sha256": fingerprint(payload)})
            write_json(path / "metrics.json", result)
            names += ["predictions.json", "metrics.json"]
        checkpoint = config["checkpoint"]
        if checkpoint:
            payload = read_file(path / "output", checkpoint)
            atomic_write(path / "checkpoint.bin", payload)
            names.append("checkpoint.bin")
        write_json(path / "result.json", result)
        names.append("result.json")
        outputs, sizes = [], {}
        for name in ("stdout.log", "stderr.log"):
            size = self.bound_log(path / name)
            sizes[name] = size
            if size:
                outputs.append(name)
        names += outputs
        artifacts = collect(path, tuple(names), "harness_measurement")
        write_json(path / "manifest.json", {
            "plan_sha": self.plan.digest, "code_sha": spec["code_sha"], "attempt": work.id,
            "partition": spec["partition"], "files": {item.name: item.sha256 for item in artifacts},
            "original_log_sizes": sizes,
        })
        artifacts += collect(path, ("manifest.json",), "harness_measurement")
        self.scheduler.finish(work, ok=True, elapsed=elapsed, exit_code=receipt.exit_code, artifacts=artifacts)

    def fail(self, work, path, reason, *, elapsed=None, confirmed=True, exit_code=None):
        items = []
        if confirmed:
            for name in ("stdout.log", "stderr.log"):
                self.bound_log(path / name)
            for name in ("config.yaml", "stdout.log", "stderr.log", "receipt.json", "runner.log"):
                if (path / name).is_file() and (path / name).stat().st_size > 0:
                    items.extend(collect(path, (name,), "harness_measurement"))
        self.scheduler.finish(work, ok=False, reason=reason, elapsed=elapsed, confirmed=confirmed,
                              retry=reason in {"paused", "interrupted"}, exit_code=exit_code, artifacts=items)

    @staticmethod
    def bound_log(path):
        if not path.is_file():
            return 0
        size = path.stat().st_size
        if size > 1024 * 1024:
            with path.open("rb") as stream:
                stream.seek(size - 1024 * 1024)
                tail = stream.read(1024 * 1024)
            atomic_write(path, f"[tail only; original bytes={size}]\n".encode() + tail)
        return size

    async def finalize(self, work, path, started, stop):
        from .runner import LocalRunner
        elapsed = time.monotonic() - started if started else None
        if not await self.clean(work, path):
            self.fail(work, path, "interrupted_unconfirmed", confirmed=False)
            return False
        receipt = LocalRunner.receipt(path, work)
        code = receipt.exit_code if receipt else None
        if stop or code != 0:
            self.fail(work, path, stop or ("command_failed" if receipt else "interrupted"),
                      elapsed=elapsed, exit_code=code)
            return True
        try:
            self.publish(work, path, receipt, elapsed if elapsed is not None else receipt.worker_seconds)
        except (OSError, ValueError, ResearchError) as exc:
            atomic_write(path / "runner.log", (str(exc) + "\n").encode())
            self.fail(work, path, "invalid_result", elapsed=elapsed, exit_code=code)
        return True

    async def execute(self, work):
        path = attempt_path(self.store, self.plan, work)
        try:
            process, started = await self.start(work, path)
        except (OSError, ValueError, ResearchError) as exc:
            if not path.exists():
                path.mkdir(parents=True)
            atomic_write(path / "runner.log", (str(exc) + "\n").encode())
            self.fail(work, path, self.stop_reason(work) or "launch_failed")
            return
        stop = await self.wait(work, path, work.task.timeout - (time.monotonic() - started))
        if not worker_active(path):
            await process.wait()
        await self.finalize(work, path, started, stop)

    async def reconcile(self, work, row):
        path = attempt_path(self.store, self.plan, work)
        active = worker_active(path)
        start = row["started_epoch"]
        stop = self.stop_reason(work)
        if active:
            stop = await self.wait(work, path, work.task.timeout - max(0, time.time() - start))
        return await self.finalize(work, path, None, stop)

