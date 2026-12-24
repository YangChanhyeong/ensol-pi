from .files import canonical


SCHEMA = """
CREATE TABLE IF NOT EXISTS provider_usage (
    id INTEGER PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    version INTEGER NOT NULL,
    attempt_id TEXT REFERENCES attempts(id),
    role TEXT NOT NULL,
    provider TEXT NOT NULL,
    tokens TEXT NOT NULL
)
"""


def record(db, project_id, version, role, result, attempt_id=None):
    if result.token_usage:
        db.execute(
            "INSERT INTO provider_usage(project_id,version,attempt_id,role,provider,tokens) VALUES(?,?,?,?,?,?)",
            (project_id, version, attempt_id, role, result.provider_id, canonical(result.token_usage).decode()),
        )

