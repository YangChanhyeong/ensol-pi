from . import dag
from .artifacts import read_metrics
from .files import decode
from .memory import verified_content
from .models import Task
from .providers import ProviderError
from .research_schema import check_experiment


def mapping(plan, hypothesis):
    if "baseline_experiment_id" in hypothesis:
        return hypothesis["baseline_experiment_id"], hypothesis["candidate_experiment_ids"]
    # An old approval only identifies a safe pair when there is no ambiguity.
    baseline, candidates = plan.document["baseline"], plan.document["candidates"]
    return (baseline, candidates) if baseline and len(candidates) == 1 else (None, [])


def has_mappings(plan):
    return all(mapping(plan, hypothesis)[0] for hypothesis in plan.document["hypotheses"])


def relation(plan, experiment_id, role):
    return [
        hypothesis["id"] for hypothesis in plan.document["hypotheses"]
        if (experiment_id == mapping(plan, hypothesis)[0] if role == "baseline"
            else experiment_id in mapping(plan, hypothesis)[1])
    ]


def task(plan, name, kind, role, *, edges=(), round_id=1, settings=None):
    limits = plan.document["budget"]
    output = "metrics.json" if kind in {"research_experiment", "research_final"} else "result.json"
    return Task(name, kind, role, tuple(edges), (output,), limits["task_timeout"],
                limits["retry_limit"], round_id=round_id, settings=settings or {})


def initial_tasks(plan):
    doc = plan.document
    tasks = [
        task(plan, "code", "draft", "coder"),
        task(plan, "review", "review", "reviewer", edges=("code",)),
    ]
    for item in doc["experiment_matrix"]:
        required = ["review"]
        if item["role"] == "candidate":
            baseline_ids = {
                baseline for h in doc["hypotheses"]
                for baseline, candidates in (mapping(plan, h),) if item["id"] in candidates
            }
            if not baseline_ids:
                baseline_ids = {doc["baseline"]}
            required.extend(f"exp-{identifier}" for identifier in sorted(baseline_ids))
        tasks.append(task(plan, f"exp-{item['id']}", "research_experiment", "executor",
                          edges=required, settings=item))
    return tasks


def authorize_experiment(plan, spec, parent_links=None):
    doc = plan.document
    dataset = doc["resources"]["dataset"]
    check_experiment(spec["strategy"], spec["features"], dataset)
    if "action" not in spec:
        if spec not in doc["experiment_matrix"]:
            raise ProviderError("experiment is outside the approved matrix")
        return
    scope = doc["followup_scope"]
    if (
        spec["action"] not in scope["actions"] or spec["strategy"] not in scope["strategies"]
        or not set(spec["features"]) <= set(scope["feature_indices"])
    ):
        raise ProviderError("experiment is outside the approved follow-up scope")
    if doc.get("format_version") == 2:
        if parent_links is None:
            parent_links = relation(plan, spec["parent"], "candidate")
        if not spec.get("hypothesis_ids") or not set(spec["hypothesis_ids"]) <= set(parent_links):
            raise ProviderError("follow-up hypothesis mapping is outside the approved scope")


def validation_partition(plan):
    return "validation" if plan.document["evaluation"]["split"] == "validation" else "legacy_train_test"


def measurements(store, plan, *, final=False):
    if plan is None or plan.document["mode"] != "local_llm":
        return []
    doc = plan.document
    dataset = doc["resources"]["dataset"]
    if not dataset:
        return []
    partition = "test" if final else validation_partition(plan)
    expected_size = dataset["validation_count" if partition == "validation" else "test_count"]
    found = []
    relation_by_id = {}
    for row in dag.rows(store, plan):
        current = dag.task_from_row(row)
        if (
            row["state"] != "COMPLETED" or current.kind not in {"research_experiment", "research_final"}
            or (current.kind == "research_final") != final
        ):
            continue
        data = verified_content(store, plan, current.id, "metrics.json")
        manifest = verified_content(store, plan, current.id, "manifest.json")
        if not data or not manifest or data[1:3] != manifest[1:3] or data[2] != "trusted_cpu":
            continue
        meta = decode(manifest[3])
        if (
            meta.get("plan_sha256") != plan.digest or meta.get("evaluation") != doc["evaluation"]
            or meta.get("experiment") != current.settings
        ):
            continue
        parsed = read_metrics(data[3], data[2])
        if (
            set(parsed["metrics"]) != set(doc["evaluation"]["metrics"])
            or parsed["test_count"] != expected_size
            or (doc.get("format_version") == 2 and parsed.get("partition") != partition)
        ):
            continue
        spec = current.settings
        if final:
            ids = spec["hypothesis_ids"]
        elif "parent" in spec:
            inherited = relation_by_id.get(spec["parent"], [])
            ids = spec.get("hypothesis_ids", inherited)
            if not ids or not set(ids) <= set(inherited):
                continue
        else:
            ids = relation(plan, spec["id"], spec["role"])
        relation_by_id[spec["id"]] = ids
        found.append({
            "task": current.id, "experiment": spec["id"], "role": spec["role"],
            "settings": {key: spec[key] for key in ("strategy", "features")},
            "parent": spec.get("parent"), "hypothesis_ids": ids, "partition": partition,
            "attempt_id": data[1], "origin": data[2], "metrics": parsed["metrics"],
        })
    return found


def comparisons(store, plan, *, final=False):
    result = []
    if plan is None or plan.document["mode"] != "local_llm":
        return result
    records = measurements(store, plan, final=final)
    for hypothesis in plan.document["hypotheses"]:
        hypothesis_id = hypothesis["id"]
        baseline_id, _ = mapping(plan, hypothesis)
        metric = hypothesis["metric"]
        base = next((item for item in records if item["experiment"] == baseline_id
                     and item["role"] == "baseline" and hypothesis_id in item["hypothesis_ids"]), None)
        if not base:
            continue
        direction = plan.document["evaluation"]["metrics"][metric]
        for candidate in records:
            if candidate["role"] != "candidate" or hypothesis_id not in candidate["hypothesis_ids"]:
                continue
            difference = candidate["metrics"][metric] - base["metrics"][metric]
            result.append({
                "hypothesis_id": hypothesis_id, "metric": metric, "baseline_experiment_id": baseline_id,
                "experiment": candidate["experiment"], "settings": candidate["settings"],
                "improvement": difference if direction == "higher" else -difference,
                "candidate": candidate["metrics"][metric], "baseline": base["metrics"][metric],
                "attempt_id": candidate["attempt_id"], "baseline_attempt_id": base["attempt_id"],
                "partition": candidate["partition"],
            })
    return result


def outcomes(store, plan):
    from .evaluation import classify
    results = comparisons(store, plan)
    output = []
    for hypothesis in plan.document["hypotheses"]:
        matches = {}
        for result in results:
            if result["hypothesis_id"] == hypothesis["id"]:
                settings = result["settings"]
                matches.setdefault((settings["strategy"], tuple(settings["features"])), result)
        hits = list(matches.values())
        threshold = hypothesis["minimum_improvement"]
        verdict = classify([item["improvement"] for item in hits],
                           minimum=hypothesis["minimum_comparisons"], threshold=threshold)
        output.append({
            "id": hypothesis["id"], "metric": hypothesis["metric"], "verdict": verdict,
            "baseline_experiment_id": mapping(plan, hypothesis)[0],
            "evidence": hits,
        })
    return output


def proposal_task(store, plan, proposed, rows, round_id, total):
    action = proposed["action"]
    if action != "review_failure":
        experiment = proposed["experiment"]
        parent = next((item for item in measurements(store, plan)
                       if item["experiment"] == experiment["parent"] and item["role"] == "candidate"), None)
        if parent is None:
            return "unverified_parent"
        links = experiment.get("hypothesis_ids", parent["hypothesis_ids"])
        if not links or not set(links) <= set(parent["hypothesis_ids"]):
            return "hypothesis_mapping_outside_approval"
    scope = plan.document["followup_scope"]
    if action not in scope["actions"] or round_id > scope["rounds"]:
        return "followup_outside_approval"
    limits = plan.document["budget"]
    if total["calls"] + 1 > limits["calls"] or total["seconds"] + limits["task_timeout"] > limits["seconds"]:
        return "budget_exhausted"
    if action == "review_failure":
        if not any(row["state"] == "FAILED" for row in rows):
            return "unverified_failure"
        if any(row["id"].startswith("review-failure-") for row in rows):
            return "repeated_followup"
        return task(plan, f"review-failure-r{round_id + 1}", "review_failure", "reviewer",
                    edges=(f"evaluate-r{round_id}",), round_id=round_id + 1)
    if total["experiments"] + 1 > limits["experiments"]:
        return "budget_exhausted"
    if validation_partition(plan) == "validation":
        valid = outcomes(store, plan)
        if valid and all(item["verdict"] != "inconclusive" for item in valid):
            final_count = len(selected_final_methods(store, plan))
            if total["experiments"] + 1 + final_count > limits["experiments"]:
                return "budget_exhausted"
    previous = parent["settings"]
    proposed_settings = {key: experiment[key] for key in ("strategy", "features")}
    if action == "validate" and previous != proposed_settings:
        return "followup_outside_approval"
    if action == "ablation" and (
        experiment["strategy"] != previous["strategy"] or not set(experiment["features"]) < set(previous["features"])
    ):
        return "followup_outside_approval"
    for row in rows:
        existing = dag.task_from_row(row)
        if not existing.is_experiment or not all(existing.settings.get(key) == value
                                                 for key, value in proposed_settings.items()):
            continue
        if action != "validate" or existing.settings.get("action") == action and existing.settings.get("parent") == experiment["parent"]:
            return "repeated_followup"
    settings = {"id": f"follow_{round_id}_{action}", "role": "candidate",
                "action": action, **experiment, "hypothesis_ids": sorted(links)}
    try:
        authorize_experiment(plan, settings, parent["hypothesis_ids"])
    except ProviderError:
        return "followup_outside_approval"
    if any(dag.task_from_row(row).settings.get("id") == settings["id"] for row in rows):
        return "repeated_followup"
    return task(plan, f"exp-r{round_id + 1}-{action}", "research_experiment", "executor",
                edges=(f"evaluate-r{round_id}", parent["task"]), round_id=round_id + 1, settings=settings)


def selected_final_methods(store, plan):
    # Select the best validation candidate per hypothesis, with a stable tie-break.
    records = {item["experiment"]: item for item in measurements(store, plan)}
    selected = {}
    for judgment in outcomes(store, plan):
        best = min(judgment["evidence"], key=lambda item: (-item["improvement"], item["experiment"]))
        for identifier in (judgment["baseline_experiment_id"], best["experiment"]):
            selected.setdefault(identifier, []).append(judgment["id"])
    return [
        {"id": identifier, "role": records[identifier]["role"], "partition": "test",
         "source_task": records[identifier]["task"], "source_attempt_id": records[identifier]["attempt_id"],
         "hypothesis_ids": sorted(ids), **records[identifier]["settings"]}
        for identifier, ids in sorted(selected.items())
    ]


def authorize_final(store, plan, spec):
    dataset = plan.document["resources"]["dataset"]
    if not dataset or "validation_count" not in dataset or not all(
        h["verdict"] in {"supported", "refuted"} for h in outcomes(store, plan)
    ):
        raise ProviderError("final test requires an independent partition and a fixed validation conclusion")
    selected = {key: value for key, value in spec.items() if key not in {"evaluation_id", "note"}}
    if selected not in selected_final_methods(store, plan):
        raise ProviderError("final method differs from the approved validation selection")


def required_failure(store, plan, rows):
    verified_tasks = {item["task"] for item in measurements(store, plan)}
    for row in rows:
        current = dag.task_from_row(row)
        if current.kind == "research_experiment" and current.round_id == 1:
            if row["id"] not in verified_tasks:
                return "required_experiment_incomplete"
        if current.id in {"code", "review"} or current.kind == "evaluate":
            if not all(verified_content(store, plan, current.id, name) for name in ("result.json", "manifest.json")):
                return "required_artifact_invalid"
    return None


def report_task(plan, round_id, evaluator_id, final_ids, state, reason, note):
    return [task(plan, "report-notes", "report", "reporter", edges=(evaluator_id, *final_ids), round_id=round_id,
                 settings={"evaluation_id": evaluator_id, "terminal_state": state, "terminal_reason": reason,
                           "note": note})]


def advance(store, plan, denial, total):
    rows = dag.rows(store, plan)
    report = next((row for row in rows if row["id"] == "report-notes"), None)
    if report is not None:
        settings = dag.task_from_row(report).settings
        if report["state"] == "FAILED":
            return "PARTIAL", "reporter_failed", report["reason"]
        if denial and report["state"] in {"PENDING", "READY"}:
            return "PARTIAL", "reporter_budget_exhausted", denial
        if not all(verified_content(store, plan, report["id"], name)
                   for name in ("result.json", "manifest.json")):
            return "PARTIAL", "reporter_artifact_invalid", None
        incomplete = required_failure(store, plan, rows)
        if incomplete:
            return "PARTIAL", incomplete, settings.get("note")
        final_ids = {row["id"] for row in rows if row["id"].startswith("final-")}
        if not final_ids <= {item["task"] for item in measurements(store, plan, final=True)}:
            return "PARTIAL", "final_evaluation_failed", None
        return settings["terminal_state"], settings["terminal_reason"], settings.get("note")

    finals = [row for row in rows if dag.task_from_row(row).kind == "research_final"]
    if finals:
        if denial:
            return "PARTIAL", "final_evaluation_budget_exhausted", denial
        if len(measurements(store, plan, final=True)) != len(finals):
            return "PARTIAL", "final_evaluation_failed", None
        first = dag.task_from_row(finals[0])
        evaluator_id = first.settings["evaluation_id"]
        return report_task(plan, first.round_id, evaluator_id, [row["id"] for row in finals],
                           "COMPLETED", "criteria_evaluated", first.settings.get("note"))
    if denial:
        return "PARTIAL", denial, None

    round_id = max(row["round_id"] for row in rows)
    evaluator_id = f"evaluate-r{round_id}"
    evaluation = next((row for row in rows if row["id"] == evaluator_id), None)
    if evaluation is None:
        review = next((row for row in rows if row["id"] == "review"), None)
        if review and review["state"] == "FAILED":
            return "AWAITING_APPROVAL", "experiment_review_failed", None
        edges = [row["id"] for row in rows if row["round_id"] == round_id and row["state"] == "COMPLETED"]
        return [task(plan, evaluator_id, "evaluate", "evaluator", edges=edges, round_id=round_id)]
    entry = verified_content(store, plan, evaluator_id, "result.json")
    if entry is None:
        return "PARTIAL", "evaluation_unavailable", evaluation["reason"]
    proposed = decode(entry[3])
    action = proposed["action"]
    if action == "approval":
        return "AWAITING_APPROVAL", "evaluator_requested_approval", proposed["rationale"]
    note = None
    if action != "conclude":
        followup = proposal_task(store, plan, proposed, rows, round_id, total)
        if isinstance(followup, Task):
            return [followup]
        if followup in {"hypothesis_mapping_outside_approval", "unverified_parent"}:
            return "AWAITING_APPROVAL", followup, proposed["rationale"]
        if followup == "followup_outside_approval":
            if round_id <= plan.document["followup_scope"]["rounds"] or not plan.document["followup_scope"]["rounds"]:
                return "AWAITING_APPROVAL", followup, proposed["rationale"]
            note = "followup_limit_reached"
        else:
            note = followup
    valid = outcomes(store, plan)
    sufficient = valid and all(item["verdict"] != "inconclusive" for item in valid)
    if sufficient and validation_partition(plan) == "validation" and not required_failure(store, plan, rows):
        specs = selected_final_methods(store, plan)
        limits = plan.document["budget"]
        if (total["experiments"] + len(specs) > limits["experiments"]
                or total["seconds"] + len(specs) * limits["task_timeout"] > limits["seconds"]):
            return "PARTIAL", "final_evaluation_budget_exhausted", None
        return [
            task(plan, f"final-{index}", "research_final", "executor",
                 edges=(evaluator_id, spec["source_task"]), round_id=round_id + 1,
                 settings={**spec, "evaluation_id": evaluator_id, "note": note})
            for index, spec in enumerate(specs, 1)
        ]
    state = "COMPLETED" if sufficient else "INCONCLUSIVE"
    reason = "criteria_evaluated" if sufficient else (
        "budget_exhausted" if note == "budget_exhausted" else "insufficient_verified_evidence"
    )
    return report_task(plan, round_id, evaluator_id, [], state, reason, note)

