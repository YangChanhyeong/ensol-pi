import re
import sqlite3
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

from .files import canonical, decode, write_json
from .models import Project, utc_now
from .model_calls import SCHEMA as CALL_SCHEMA
from .provider_usage import SCHEMA as USAGE_SCHEMA


class ResearchError(Exception):
    """A user-facing workflow or validation error."""


TERMINAL = {"COMPLETED", "INCONCLUSIVE", "CANCELLED", "FAILED"}
TRANSITIONS = {
    "NEW": {"PLANNING", "CANCELLED"},
    "PLANNING": {"AWAITING_APPROVAL", "INCONCLUSIVE", "CANCELLED"},
    "AWAITING_APPROVAL": {"APPROVED", "PLANNING", "INCONCLUSIVE", "PAUSED", "CANCELLED"},
    "APPROVED": {"RUNNING", "PLANNING", "AWAITING_APPROVAL", "PAUSED", "CANCELLED"},
    "RUNNING": {"ANALYZING", "AWAITING_APPROVAL", "PAUSED", "CANCELLED", "FAILED"},
    "ANALYZING": TERMINAL | {"RUNNING", "AWAITING_APPROVAL", "PAUSED", "PARTIAL"},
    "PAUSED": {"RUNNING", "PLANNING", "AWAITING_APPROVAL", "CANCELLED"},
    "PARTIAL": {"RUNNING", "PLANNING", "AWAITING_APPROVAL", "CANCELLED", "PAUSED"},
    "INCONCLUSIVE": {"PLANNING"},
    "COMPLETED": {"PLANNING"},
    "FAILED": {"PLANNING"},
    "CANCELLED": set(),
}


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.db = self.root / "storage" / "state.db"
        self.db.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.connection() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2, 3, 4):
                raise ResearchError(f"unsupported database version: {version}")
            if version == 0:
                db.executescript(files(__package__).joinpath("schema.sql").read_text())
        if version < 4:
            from .harness_tools import SCHEMA as HARNESS_SCHEMA
            with self.transaction() as db:
                db.execute(USAGE_SCHEMA)
                db.execute(CALL_SCHEMA)
                for statement in HARNESS_SCHEMA.strip().split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute("PRAGMA user_version=4")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.db, isolation_level=None, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def event(db, project_id: str, kind: str, **payload):
        db.execute(
            "INSERT INTO events(project_id,kind,payload,at) VALUES(?,?,?,?)",
            (project_id, kind, canonical(payload).decode(), utc_now()),
        )

    def project_path(self, project_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", project_id):
            raise ResearchError("invalid project ID")
        path = self.root / "projects" / project_id
        if path.resolve() != path:
            raise ResearchError("project directory escapes the workspace")
        return path

    def create_project(self, topic: str, mode: str = "mock") -> Project:
        topic = topic.strip()
        if not topic or len(topic) > 2_000:
            raise ResearchError("topic must contain 1 to 2,000 characters")
        if mode not in {"mock", "cpu_fixture", "local_llm", "harness"}:
            raise ResearchError("unsupported project mode")
        project_id = uuid4().hex
        path = self.project_path(project_id)
        for name in ("plans", "references", "hypotheses", "workspace", "worktrees",
                     "experiments", "decisions", "reports"):
            (path / name).mkdir(parents=True, mode=0o700)
        write_json(path / "project.yaml", {"id": project_id, "topic": topic, "mode": mode})
        with self.transaction() as db:
            db.execute(
                "INSERT INTO projects(id,topic,mode,state,created_at) VALUES(?,?,?,?,?)",
                (project_id, topic, mode, "NEW", utc_now()),
            )
            self.event(db, project_id, "state", previous=None, state="NEW", reason=None)
        return self.load(project_id)

    @staticmethod
    def get(db, project_id: str) -> Project:
        row = db.execute(
            "SELECT id,topic,mode,state,reason,plan_version,stop_request FROM projects WHERE id=?",
            (project_id,),
        ).fetchone()
        if row is None:
            raise ResearchError("project not found")
        return Project(*row)

    def load(self, project_id: str) -> Project:
        with self.connection() as db:
            return self.get(db, project_id)

    @classmethod
    def move(cls, db, project_id: str, state: str, reason: str | None = None) -> Project:
        actual = cls.get(db, project_id)
        if state != actual.state and state not in TRANSITIONS[actual.state]:
            raise ResearchError(f"invalid transition: {actual.state} → {state}")
        if (state, reason) != (actual.state, actual.reason):
            db.execute("UPDATE projects SET state=?,reason=? WHERE id=?", (state, reason, project_id))
            cls.event(db, project_id, "state", previous=actual.state, state=state, reason=reason)
        return cls.get(db, project_id)

    def transition(self, project_id: str, state: str, reason: str | None = None) -> Project:
        with self.transaction() as db:
            return self.move(db, project_id, state, reason)

    def replay(self, project_id: str) -> str | None:
        with self.connection() as db:
            states = db.execute(
                "SELECT payload FROM events WHERE project_id=? AND kind='state' ORDER BY id",
                (project_id,),
            )
            state = None
            for row in states:
                event = decode(row[0])
                if event["previous"] != state:
                    raise ResearchError("invalid state event chain")
                state = event["state"]
            return state

