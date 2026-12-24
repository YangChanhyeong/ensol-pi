"""Score independently verified harness outputs against frozen benchmark rubrics."""
from research_orchestrator import dag
from research_orchestrator.files import decode
from research_orchestrator.harness_loop import experiments, findings
from research_orchestrator.harness_tools import revision
from research_orchestrator.harness_workspace import snapshot_root
from research_orchestrator.memory import verified_content
from research_orchestrator.registry import fingerprint


def successful_tools(snapshot):
    states = {row["id"]: row["state"] for row in snapshot["tasks"]}
    calls = snapshot["harness_tools"]
    passed = []
    for row in calls:
        observation = row["observation"] or {}
        info = observation.get("result") or {}
        if observation.get("ok") and (not info.get("background") or states.get(info.get("id")) == "COMPLETED"):
            passed.append(row)
    return calls, passed


def content(store, plan, task):
    record = verified_content(store, plan, task, "result.json")
    return decode(record[3]) if record else None


def json_text(value):
    try:
        return decode(value) if isinstance(value, str) else None
    except ValueError:
        return None


def failure_stderr(store, plan, snapshot, attempt_id):
    item = next((row for row in snapshot["artifacts"]
                 if row["attempt_id"] == attempt_id and row["name"] == "stderr.log"), None)
    if item is None or item["size"] > 2 * 1024 * 1024:
        return ""
    root = store.project_path(plan.project_id)
    path = root / item["path"]
    if not path.resolve().is_relative_to(root) or not path.is_file():
        return ""
    data = path.read_bytes()
    return data.decode(errors="replace") if fingerprint(data) == item["sha256"] else ""


def score(store, plan, snapshot, rubric):
    verification = {}
    current = revision(store, plan)
    snapshot_root(store, plan, current)
    changed = current != plan.document["harness"]["baseline_sha"]
    tasks = [dag.task_from_row(row) for row in dag.rows(store, plan)]
    by_id = {task.id: task for task in tasks}
    verified_tests = [
        task for task in tasks if task.kind == "harness_test"
        and task.settings["code_sha"] == current and verified_content(store, plan, task.id, "manifest.json")
        and (content(store, plan, task.id) or {}).get("exit_code") == 0
    ]
    verification["test_same_revision"] = bool(verified_tests)
    calls, accepted = successful_tools(snapshot)
    verification["patch"] = not rubric.get("patch") or changed and any(
        row["tool"] == "apply_patch" and row["observation"]["result"]["revision"] == current for row in accepted
    )
    verification["unchanged"] = not rubric.get("unchanged") or not changed
    read = {row["arguments"]["path"] for row in accepted if row["tool"] == "read_file"}
    verification["explored"] = set(rubric.get("read", ())) <= read and (
        not rubric.get("search") or any(row["tool"] == "search_code" and
                                      row["observation"]["result"]["matches"] for row in accepted)
    )
    if "structure" in rubric:
        coders = [task for task in tasks if task.role == "coder"]
        last = content(store, plan, coders[-1].id) if coders else None
        verification["structure"] = json_text((last or {}).get("note")) == rubric["structure"]
    all_validation = experiments(store, plan)
    validation = [row for row in all_validation if row["code_sha"] == current or row["experiment_id"] == "baseline"]
    validation_by_id = {row["experiment_id"]: row for row in validation}
    final = experiments(store, plan, partition="test")
    final_by_id = {row["experiment_id"]: row for row in final}
    best = rubric["best"]
    verification["validation_metric"] = (
        {"baseline", best} <= validation_by_id.keys() and
        validation_by_id[best]["metrics"]["mae"] <= rubric["max_mae"] and
        validation_by_id["baseline"]["metrics"]["mae"] > validation_by_id[best]["metrics"]["mae"]
    )
    verification["final_metric"] = (
        set(final_by_id) == {"baseline", best}
        and final_by_id[best]["metrics"]["mae"] <= rubric["max_mae"]
        and final_by_id["baseline"]["metrics"]["mae"] > final_by_id[best]["metrics"]["mae"]
    )
    if "before_after" in rubric:
        verification["before_after"] = verification["validation_metric"] and any(
            row["code_sha"] != current and row["experiment_id"] == rubric["before_after"]
            and row["metrics"]["mae"] > validation_by_id[best]["metrics"]["mae"] for row in all_validation
        )
    if "ranking" in rubric:
        ranking = rubric["ranking"]
        verification["ranking"] = set(ranking) <= validation_by_id.keys() and all(
            validation_by_id[left]["metrics"]["mae"] < validation_by_id[right]["metrics"]["mae"]
            for left, right in zip(ranking, ranking[1:])
        )
    if "followup" in rubric:
        follow = rubric["followup"]
        verification["followup"] = any(row["task"].startswith("h-verify-") and
                                       row["experiment_id"] == follow for row in validation)
    if "report_fields" in rubric:
        fields = json_text((content(store, plan, "h-report") or {}).get("summary"))
        validation_winner = min(
            (row for row in validation if row["experiment_id"] != "baseline"),
            key=lambda row: (row["metrics"]["mae"], row["experiment_id"]), default=None,
        )
        verification["report_fields"] = bool(validation_winner) and fields == {
            "best_validation": validation_winner["experiment_id"],
            "final_test": best, "generalization": "supported_on_test"
        } and any(row["generalization_status"] == "supported_on_test" for row in findings(store, plan))

    attempts = snapshot["attempts"]
    attempt_order = {row["id"]: index for index, row in enumerate(attempts)}
    failures = []
    recovered = []
    for row in attempts:
        task = by_id.get(row["task_id"])
        if (task is None or task.kind != "harness_experiment" or task.settings["partition"] != "validation"
                or task.settings["experiment_id"] == "baseline" or row["reason"] not in {"command_failed", "invalid_result"}):
            continue
        failures.append(row)
        if verified_tests and any(
            item["experiment_id"] == task.settings["experiment_id"] and item["code_sha"] == current
            and item["code_sha"] != task.settings["code_sha"] and attempt_order[item["attempt"]] > attempt_order[row["id"]]
            for item in validation
        ):
            recovered.append(row)
    if "recover" in rubric:
        marker = rubric.get("failure_marker")
        verification["recovery"] = any(
            by_id[row["task_id"]].settings["experiment_id"] == rubric["recover"]
            and (not marker or marker in failure_stderr(store, plan, snapshot, row["id"])) for row in recovered
        )

    complete = snapshot["state"] == "COMPLETED" and all(
        verified_content(store, plan, "h-report", name) for name in ("result.json", "manifest.json")
    ) and bool(final)
    return {
        "success": bool(complete and all(verification.values())), "completed": bool(complete),
        "checks": verification, "code_modification_eligible": bool(rubric.get("patch")),
        "code_modification_success": bool(rubric.get("patch") and verification["patch"] and verified_tests
                                         and verification["validation_metric"] and verification.get("before_after", True)),
        "tool_calls": len(calls), "successful_tools": len(accepted),
        "recoverable_failures": len(failures), "recovered_failures": len(recovered),
        "validation": validation, "final_test": final,
    }


def failure_categories(snapshot, result, phase, *, environment_hint=False):
    if result.get("success"):
        return []
    categories = []
    reasons = {item.get("reason") or "" for item in snapshot["attempts"]}
    reasons.add(snapshot["reason"] or "")
    errors = {item.get("error_kind") or "" for item in snapshot["model_calls"]}
    checks = {name for name, passed in result.get("checks", {}).items() if not passed}
    environment = environment_hint or "connection_error" in errors or any(
        item.get("provider_id", "").startswith("isolated_") and item.get("exit_code") in (125, 126, 127)
        for item in snapshot["attempts"] if item.get("provider_id")
    )
    if environment or "launch_failed" in reasons or "interrupted_unconfirmed" in reasons or phase == "artifact":
        categories.append("harness_environment")
    if "timeout" in errors or any(
        "budget" in reason or reason.endswith("_limit") or reason == "timeout" for reason in reasons
    ):
        categories.append("budget_exceeded")
    if (phase == "planning" and not environment) or checks & {"structure", "explored"}:
        categories.append("llm_reasoning_planning")
    if (errors & {"json_parse", "schema_validation"} or
            any(not (item.get("observation") or {}).get("ok") and (item.get("observation") or {}).get("error")
                for item in snapshot["harness_tools"])):
        categories.append("tool_selection_json")
    if checks & {"patch", "unchanged", "before_after", "recovery", "test_same_revision"} or reasons & {
        "command_failed", "invalid_result", "verified_test_and_candidate_required"
    }:
        categories.append("code_modification_execution")
    if checks & {"ranking", "followup", "report_fields", "validation_metric", "final_metric"} or any(
        reason.startswith(("evaluator_", "reporter_", "followup_")) for reason in reasons
    ):
        categories.append("research_analysis")
    return categories or ["harness_environment"]

