from .files import decode
from .models import utc_now


SCHEMA = """
CREATE TABLE IF NOT EXISTS model_calls (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    version INTEGER NOT NULL,
    phase TEXT NOT NULL,
    role TEXT NOT NULL,
    provider TEXT NOT NULL,
    attempt_id TEXT UNIQUE REFERENCES attempts(id),
    status TEXT NOT NULL,
    error_kind TEXT,
    error_detail TEXT,
    input_limit INTEGER NOT NULL,
    output_limit INTEGER NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    started_at TEXT,
    finished_at TEXT,
    seconds REAL
)
"""

FORMAT_ERRORS = ("json_parse", "schema_validation")


def reserve(db, call_id, project_id, version, phase, role, provider, limits, attempt_id=None):
    db.execute(
        """INSERT INTO model_calls(id,project_id,version,phase,role,provider,attempt_id,status,input_limit,output_limit)
           VALUES(?,?,?,?,?,?,?,'reserved',?,?)""",
        (call_id, project_id, version, phase, role, provider, attempt_id, *limits),
    )


def start(db, call_id):
    db.execute(
        """UPDATE model_calls SET status='running',started_at=? WHERE id=? AND status='reserved'""",
        (utc_now(), call_id),
    )


def finish(db, call_id, *, usage=None, error=None, detail=None, seconds=None):
    record = usage or {}
    db.execute(
        """UPDATE model_calls SET status=?,error_kind=?,error_detail=?,input_tokens=?,output_tokens=?,
           finished_at=?,seconds=? WHERE id=? AND status='running'""",
        ("failed" if error else "succeeded", error, detail[:300] if detail else None,
         record.get("prompt_tokens"), record.get("completion_tokens"), utc_now(), seconds, call_id),
    )


def recover(db, call_id, reason):
    db.execute(
        """UPDATE model_calls SET status=CASE status WHEN 'reserved' THEN 'not_started' ELSE 'failed' END,
           error_kind=?,finished_at=? WHERE id=? AND status IN ('reserved','running')""",
        (reason or "response_unrecorded", utc_now(), call_id),
    )


def token_limits(plan, provider):
    if provider != "vllm" or plan.document.get("format_version") != 2:
        return 0, 0
    settings = plan.document["resources"]["provider"]
    return settings["max_prompt_tokens"], settings["max_tokens"]


def token_totals(db, project_id):
    charged = db.execute(
        """SELECT COALESCE(SUM(COALESCE(input_tokens,input_limit)),0),
                  COALESCE(SUM(COALESCE(output_tokens,output_limit)),0)
           FROM model_calls WHERE project_id=? AND phase='run' AND status<>'not_started'""",
        (project_id,),
    ).fetchone()
    totals = [*charged]
    # v0.2 usage remains visible and counts towards new limits without double counting.
    historical = db.execute(
        """SELECT p.tokens FROM provider_usage p
           WHERE p.project_id=? AND p.attempt_id IS NOT NULL AND NOT EXISTS (
             SELECT 1 FROM model_calls m WHERE m.attempt_id=p.attempt_id
           )""",
        (project_id,),
    )
    for row in historical:
        token_usage = decode(row["tokens"])
        totals[0] += token_usage.get("prompt_tokens", token_usage.get("total_tokens", 0))
        totals[1] += token_usage.get("completion_tokens", token_usage.get("total_tokens", 0))
    return tuple(totals)


def feedback(db, project_id, version, task_id):
    records = list(db.execute(
        """SELECT m.error_kind,m.error_detail FROM model_calls m JOIN attempts a ON a.id=m.attempt_id
           WHERE a.project_id=? AND a.version=? AND a.task_id=? AND m.error_kind IN (?,?)
           ORDER BY a.rowid DESC""",
        (project_id, version, task_id, *FORMAT_ERRORS),
    ))
    if not records:
        return 0, None
    latest = records[0]
    return len(records), {"kind": latest["error_kind"], "detail": latest["error_detail"]}


def status(db, project_id):
    calls = [
        dict(row) for row in db.execute(
            "SELECT * FROM model_calls WHERE project_id=? ORDER BY rowid", (project_id,)
        )
    ]
    summary = {}
    for item in calls:
        if item["status"] in ("reserved", "not_started"):
            continue
        group = summary.setdefault(item["role"], {
            "calls": 0, "failures": 0, "input_tokens": 0, "output_tokens": 0,
            "missing_input_usage": 0, "missing_output_usage": 0,
            "latency_samples": 0, "latency_seconds": 0.0,
        })
        group["calls"] += 1
        group["failures"] += int(item["status"] == "failed")
        if item["seconds"] is not None:
            group["latency_samples"] += 1
            group["latency_seconds"] += item["seconds"]
        for direction in ("input", "output"):
            tokens = item[f"{direction}_tokens"]
            group[f"{direction}_tokens"] += tokens or 0
            if item["provider"] == "vllm" and tokens is None:
                group[f"missing_{direction}_usage"] += 1
    for group in summary.values():
        group["failure_rate"] = group["failures"] / group["calls"]
        group["mean_latency_seconds"] = (
            group["latency_seconds"] / group["latency_samples"] if group["latency_samples"] else None
        )
    return calls, summary

