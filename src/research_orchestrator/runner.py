import asyncio
import fcntl
import math
import os
import signal
from dataclasses import dataclass
from pathlib import Path

from .artifacts import ArtifactError, read_file
from .files import atomic_write, decode
from .planning import load_approval, read_plan, verify_snapshots
from .policy import Plan, check
from .registry import FIXTURE, fingerprint
from .scheduler import Reservation, Scheduler
from .store import ResearchError, Store


@dataclass
class Handle:
    path: Path
    process: asyncio.subprocess.Process


@dataclass(frozen=True)
class Identity:
    pid: int
    process_start: str


@dataclass(frozen=True)
class Receipt(Identity):
    exit_code: int
    ended_epoch: float
    worker_seconds: float


def attempt_path(store: Store, plan: Plan, work: Reservation) -> Path:
    project = store.project_path(plan.project_id)
    experiment = f"v{plan.version:03d}-{work.task.id}"
    path = project / "experiments" / experiment / "attempts" / work.id
    if path.resolve() != path or not path.is_relative_to(project):
        raise ResearchError("attempt path escapes project or follows a symbolic link")
    return path


def identity_at(pid: int) -> str | None:
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if state[0] == "Z" else f"{boot_id}:{state[19]}"
    except (OSError, IndexError):
        return None


def worker_active(path: Path) -> bool:
    """The pinned child inherits a locked file description until process exit."""
    try:
        fd = os.open(path / "worker.lock", os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def worker_identity(path: Path, work: Reservation) -> Identity | None:
    try:
        data = decode(read_file(path, "handle.json", 4096))
        if (
            not isinstance(data, dict) or data.get("attempt_id") != work.id
            or type(data.get("pid")) is not int or data["pid"] <= 1
            or not isinstance(data.get("process_start"), str)
        ):
            return None
        return Identity(data["pid"], data["process_start"])
    except (ArtifactError, ValueError, OSError):
        return None


class LocalRunner:
    def __init__(self, store: Store, plan: Plan, scheduler: Scheduler):
        self.store, self.plan, self.scheduler = store, plan, scheduler

    async def run(self, work: Reservation) -> Handle:
        with self.store.connection() as db:
            current = read_plan(self.store, self.plan.project_id, db=db)
            row = db.execute(
                "SELECT state,project_id,version,task_id FROM attempts WHERE id=?", (work.id,)
            ).fetchone()
            if (
                row is None or tuple(row) != ("RUNNING", current.project_id, current.version, work.task.id)
                or work.request.kind not in {"cpu_fixture", "trusted_cpu"}
                or check(work.request, current, load_approval(db, current)).action != "allow"
                or work.request.task_kind != work.task.kind or work.gpus
            ):
                raise ResearchError("runner requires an approved CPU reservation")
        verify_snapshots(self.store, current)
        dynamic = work.request.kind == "trusted_cpu"
        if dynamic:
            from .dynamic_loop import authorize_experiment, authorize_final, measurements
            from .local_planning import PARTITIONED_WORKER, WORKER, dataset_bytes
            partitioned = current.document.get("format_version") == 2
            if work.task.kind == "research_final":
                authorize_final(self.store, current, work.task.settings)
            elif "parent" in work.task.settings:
                parent_links = next(
                    (record["hypothesis_ids"] for record in measurements(self.store, current)
                     if record["experiment"] == work.task.settings["parent"] and record["role"] == "candidate"),
                    [],
                )
                authorize_experiment(current, work.task.settings, parent_links)
            else:
                authorize_experiment(current, work.task.settings)
            script = (PARTITIONED_WORKER if partitioned else WORKER).read_bytes()
        else:
            script = FIXTURE.read_bytes()
        resources = current.document["resources"]
        if fingerprint(script) != resources["worker_sha256"]:
            raise ResearchError("CPU fixture changed before launch")
        path = attempt_path(self.store, self.plan, work)
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path / "worker.lock", os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic_write(path / "fixture_worker.py", script)
            args = [work.task.kind, work.id]
            if dynamic:
                dataset = dataset_bytes(self.store.project_path(current.project_id), resources["dataset"])
                partition = ("test" if work.task.kind == "research_final" else
                             current.document["evaluation"]["split"])
                if partitioned:
                    registered = decode(dataset)
                    selected = "validation" if partition == "validation" else "test"
                    from .files import canonical
                    dataset = canonical({"train": registered["train"], "evaluation": registered[selected]})
                atomic_write(path / "dataset.json", dataset)
                from .files import write_json
                write_json(path / "input.json", {
                    **work.task.settings, "metrics": list(current.document["evaluation"]["metrics"]),
                    "partition": partition,
                })
                args = [work.id]
            with (path / "runner.log").open("xb") as log:
                process = await asyncio.create_subprocess_exec(
                    resources["interpreter"], "-I", "-B", str(path / "fixture_worker.py"),
                    *args, cwd=path, env={"LANG": "C.UTF-8"},
                    stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True, pass_fds=(fd,),
                )
            return Handle(path, process)
        finally:
            os.close(fd)

    @staticmethod
    def poll(path: Path) -> bool:
        return worker_active(path)

    @staticmethod
    def receipt(path: Path, work: Reservation) -> Receipt | None:
        identity = worker_identity(path, work)
        if identity is None:
            return None
        try:
            data = decode(read_file(path, "receipt.json", 4096))
            if (
                not isinstance(data, dict) or data.get("attempt_id") != work.id
                or data.get("pid") != identity.pid or data.get("process_start") != identity.process_start
                or type(data.get("exit_code")) is not int
                or any(
                    type(data.get(key)) not in (float, int) or not math.isfinite(data[key]) or data[key] < 0
                    for key in ("ended_epoch", "worker_seconds")
                )
            ):
                return None
            return Receipt(identity.pid, identity.process_start, data["exit_code"],
                           data["ended_epoch"], data["worker_seconds"])
        except (ArtifactError, ValueError, OSError, OverflowError):
            return None

    @staticmethod
    async def cancel(path: Path, work: Reservation) -> bool:
        if not worker_active(path):
            return True
        identity = worker_identity(path, work)
        if identity is None:
            return False
        try:
            fd = os.pidfd_open(identity.pid)
        except (OSError, AttributeError):
            return not worker_active(path)
        try:
            if identity_at(identity.pid) != identity.process_start:
                return not worker_active(path)
            for sig, grace in ((signal.SIGTERM, 0.3), (signal.SIGKILL, 0.5)):
                try:
                    signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    pass
                for _ in range(round(grace / 0.025)):
                    if not worker_active(path):
                        return True
                    await asyncio.sleep(0.025)
            return not worker_active(path)
        finally:
            os.close(fd)

