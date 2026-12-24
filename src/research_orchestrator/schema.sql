CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, topic TEXT NOT NULL, mode TEXT NOT NULL,
    state TEXT NOT NULL, reason TEXT, plan_version INTEGER NOT NULL DEFAULT 0,
    stop_request TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plans (
    project_id TEXT REFERENCES projects(id), version INTEGER, digest TEXT NOT NULL,
    document TEXT NOT NULL, PRIMARY KEY(project_id, version)
);
CREATE TABLE IF NOT EXISTS approvals (
    project_id TEXT, version INTEGER, digest TEXT NOT NULL, approved_at TEXT NOT NULL,
    PRIMARY KEY(project_id, version),
    FOREIGN KEY(project_id, version) REFERENCES plans(project_id, version)
);
CREATE TABLE IF NOT EXISTS tasks (
    project_id TEXT, version INTEGER, id TEXT, round_id INTEGER NOT NULL,
    spec TEXT NOT NULL, state TEXT NOT NULL, reason TEXT,
    PRIMARY KEY(project_id, version, id),
    FOREIGN KEY(project_id, version) REFERENCES plans(project_id, version)
);
CREATE TABLE IF NOT EXISTS dependencies (
    project_id TEXT, version INTEGER, task_id TEXT, prerequisite TEXT,
    PRIMARY KEY(project_id, version, task_id, prerequisite),
    FOREIGN KEY(project_id, version, task_id) REFERENCES tasks(project_id, version, id),
    FOREIGN KEY(project_id, version, prerequisite) REFERENCES tasks(project_id, version, id)
);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, version INTEGER NOT NULL,
    task_id TEXT NOT NULL, state TEXT NOT NULL, reserved_at TEXT NOT NULL, ended_at TEXT,
    reason TEXT, provider_id TEXT, is_mock INTEGER, exit_code INTEGER,
    started_at TEXT, started_epoch REAL, pid INTEGER, process_start TEXT,
    UNIQUE(project_id, id),
    FOREIGN KEY(project_id, version, task_id) REFERENCES tasks(project_id, version, id)
);
CREATE TABLE IF NOT EXISTS usage (
    attempt_id TEXT PRIMARY KEY REFERENCES attempts(id), experiments INTEGER NOT NULL,
    calls INTEGER NOT NULL, seconds REAL NOT NULL, settled INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS resources (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS leases (
    resource_id TEXT PRIMARY KEY REFERENCES resources(id),
    attempt_id TEXT NOT NULL REFERENCES attempts(id)
);
CREATE TABLE IF NOT EXISTS planning_usage (
    project_id TEXT REFERENCES projects(id), provider_id TEXT NOT NULL,
    role TEXT NOT NULL, calls INTEGER NOT NULL, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    project_id TEXT NOT NULL, attempt_id TEXT NOT NULL, name TEXT NOT NULL,
    path TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL, origin TEXT NOT NULL,
    PRIMARY KEY(attempt_id, name),
    FOREIGN KEY(project_id, attempt_id) REFERENCES attempts(project_id, id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    kind TEXT NOT NULL, payload TEXT NOT NULL, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory (
    project_id TEXT NOT NULL REFERENCES projects(id), version INTEGER NOT NULL,
    id TEXT NOT NULL, tag TEXT NOT NULL, body TEXT NOT NULL,
    PRIMARY KEY(project_id, version, id)
);
CREATE TRIGGER IF NOT EXISTS immutable_event_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS immutable_event_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE INDEX IF NOT EXISTS attempts_by_project ON attempts(project_id, state);
CREATE INDEX IF NOT EXISTS events_by_project ON events(project_id, id);
PRAGMA user_version = 1;

