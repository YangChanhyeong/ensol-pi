from pathlib import Path

from .artifacts import ArtifactError, read_file
from .files import canonical, decode
from .policy import Plan
from .registry import fingerprint
from .store import Store


def lookup(store: Store, project_id: str, tags: tuple[str, ...] = ()) -> list[dict]:
    with store.connection() as db:
        rows = list(db.execute(
            "SELECT version,id,tag,body FROM memory WHERE project_id=? ORDER BY version,rowid",
            (project_id,),
        ))
    return [
        {"id": row["id"], "version": row["version"], "tag": row["tag"], "value": decode(row["body"])}
        for row in rows if not tags or row["tag"] in tags or row["id"] in tags
    ]


def remember(db, plan: Plan, key: str, tag: str, value: dict) -> None:
    db.execute(
        """INSERT INTO memory VALUES(?,?,?,?,?)
           ON CONFLICT(project_id,version,id) DO UPDATE SET body=excluded.body,tag=excluded.tag""",
        (plan.project_id, plan.version, key, tag, canonical(value).decode()),
    )


def verified_content(
    store: Store, plan: Plan, task_id: str, name: str
) -> tuple[Path, str, str, bytes] | None:
    with store.connection() as db:
        rows = list(db.execute(
            """SELECT f.* FROM artifacts f JOIN attempts a ON f.attempt_id=a.id
               WHERE a.project_id=? AND a.version=? AND a.task_id=? AND a.state='COMPLETED'
                 AND f.name=? ORDER BY a.ended_at DESC""",
            (plan.project_id, plan.version, task_id, name),
        ))
    if not rows:
        return None
    row = rows[0]
    root = store.project_path(plan.project_id)
    path = root / row["path"]
    if path.name != name or not path.resolve().is_relative_to(root):
        return None
    try:
        data = read_file(path.parent, name)
    except (ArtifactError, OSError):
        return None
    if len(data) != row["size"] or fingerprint(data) != row["sha256"]:
        return None
    return path, row["attempt_id"], row["origin"], data


def verified(store: Store, plan: Plan, task_id: str, name: str) -> tuple[Path, str, str] | None:
    result = verified_content(store, plan, task_id, name)
    return result[:3] if result else None

