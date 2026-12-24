from pathlib import Path

from . import model_calls
from .artifacts import read_file
from .files import decode
from .local_planning import summary
from .memory import lookup, verified_content
from .scheduler import TOTAL


def sources_for(store, project_id, sources):
    root = store.project_path(project_id) / "references"
    result = []
    for ref in sources[:12]:
        value = {key: ref[key] for key in ("id", "title", "status")}
        if ref.get("path"):
            value["excerpt"] = read_file(root, Path(ref["path"]).name, 1_048_576).decode()[:2200]
        result.append(value)
    return result


def prior_context(store, project_id, version):
    decisions = lookup(store, project_id, ("decision",))
    with store.connection() as db:
        fails = db.execute(
            """SELECT task_id,version,reason FROM attempts
               WHERE project_id=? AND reason IS NOT NULL ORDER BY rowid DESC LIMIT 10""", (project_id,),
        )
        failures = [dict(row) for row in fails]
        usage = dict(db.execute(TOTAL, (project_id,)).fetchone())
        charged = model_calls.token_totals(db, project_id)
    return {
        "failures": failures, "usage": usage,
        "token_usage": {"input_tokens": charged[0], "output_tokens": charged[1]},
        "decisions": [{"version": row["version"], "reason": row["value"]["reason"],
                       "state": row["value"]["state"], "hypotheses": row["value"].get("hypotheses", [])}
                      for row in decisions[-5:] if row["version"] <= version],
    }


def execution_context(store, plan, task):
    from . import dag
    from .dynamic_loop import comparisons, measurements
    doc = plan.document
    previous = prior_context(store, plan.project_id, plan.version)
    remaining = {key: max(0, doc["budget"][key] - value) for key, value in previous["usage"].items()}
    remaining.update({key: max(0, doc["budget"][key] - value)
                      for key, value in previous["token_usage"].items() if key in doc["budget"]})
    result = {
        "contract": "dynamic-v1", "topic": doc["topic"], "question": doc["question"], "round": task.round_id,
        "approved_plan": {key: doc[key] for key in (
            "version", "hypotheses", "experiment_matrix", "evaluation", "followup_scope",
            "required_resources", "budget",
        )},
        "sources": sources_for(store, plan.project_id, doc["references"]),
        "findings": doc["claims"][:8], "failures": previous["failures"], "decisions": previous["decisions"],
        "remaining": remaining, **summary(doc["resources"]),
        "results": measurements(store, plan)[-12:],
        "comparisons": comparisons(store, plan)[-24:],
    }
    if doc.get("format_version") == 2:
        result["schema_revision"] = 2
    if task.role == "reporter":
        result["final_test_results"] = measurements(store, plan, final=True)[-24:]
        result["final_test_comparisons"] = comparisons(store, plan, final=True)[-24:]
    if task.role in {"evaluator", "reporter", "reviewer"}:
        prior_actions = []
        for row in dag.rows(store, plan):
            if row["id"].startswith("evaluate-r") and row["round_id"] <= task.round_id:
                action = verified_content(store, plan, row["id"], "result.json")
                if action:
                    prior_actions.append({"round": row["round_id"], **decode(action[3])})
        result["prior_evaluations"] = prior_actions[-3:]
    if task.role in {"reviewer", "reporter"}:
        name = "code" if task.role == "reviewer" else task.settings.get("evaluation_id", "")
        raw = verified_content(store, plan, name, "result.json") if name else None
        if raw:
            content = decode(raw[3])
            result["role_input"] = (
                {"summary": content["summary"],
                 "files": [{"path": item["path"], "excerpt": item["content"][:1500]}
                           for item in content["files"][:4]]} if task.role == "reviewer" else content
            )
    return result

