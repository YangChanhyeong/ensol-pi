from .research_schema import mapping_ids, require, sequence, shape, string, token, validate_payload


TOOLS = {
    "list_files": "", "search_code": "query", "read_file": "path",
    "apply_patch": "path sha256 old new", "git_diff": "",
    "run_test": "id", "run_experiment": "id", "get_process_status": "id",
    "read_log": "id stream", "stop_process": "id", "read_metrics": "id",
}
SCHEMAS = {
    "researcher": '{"sources":[{"id":"source id","summary":"text"}],"missing":[]}',
    "planner": ('{"question":"text","hypotheses":[{"id":"h1","statement":"text","metric":"mae",'
                '"minimum_improvement":0,"baseline_experiment_id":"baseline",'
                '"candidate_experiment_ids":["candidate","ablation"]}]}'),
    "coder": ('{"kind":"tool","tool":"read_file","arguments":{"path":"train.py"},"reason":"optional short rationale"} or '
              '{"kind":"done","note":"what was tested"}'),
    "reviewer": '{"accepted":true,"notes":["text"]}',
    "evaluator": ('{"action":"verify|revise|conclude|approval","experiment":null or "registered ID",'
                  '"hypothesis_ids":[],"reason":"text"}'),
    "reporter": '{"summary":"text","limitations":["text"]}',
}


def action_args(tool, args):
    require(isinstance(tool, str) and tool in TOOLS, "unregistered tool")
    expected = set(TOOLS[tool].split())
    optional = {"background"} if tool in ("run_test", "run_experiment") else set()
    require(isinstance(args, dict) and expected <= set(args) <= expected | optional, "invalid tool arguments")
    for field, bound in (("path", 210), ("query", 120), ("id", 100), ("sha256", 64),
                         ("old", 12_000), ("new", 12_000), ("stream", 8)):
        if field in args:
            value = args[field]
            require(isinstance(value, str) and len(value) <= bound and (value or field == "new"),
                    "invalid tool text field")
    if "sha256" in args:
        require(len(args["sha256"]) == 64 and all(c in "0123456789abcdef" for c in args["sha256"]), "invalid file hash")
    if "stream" in args:
        require(args["stream"] in ("stdout", "stderr"), "unknown log stream")
    if "background" in args:
        require(type(args["background"]) is bool, "background must be boolean")


def validate(role, value, context):
    if role in ("researcher", "reviewer", "reporter"):
        validate_payload(role, value, context)
    elif role == "planner":
        shape(value, "question hypotheses")
        string(value["question"])
        sequence(value["hypotheses"], 8)
        require(bool(value["hypotheses"]), "research plan requires a hypothesis")
        matrix = context["experiments"]
        identities = set()
        for item in value["hypotheses"]:
            shape(item, "id statement metric minimum_improvement baseline_experiment_id candidate_experiment_ids")
            token(item["id"])
            require(item["id"] not in identities, "duplicate hypothesis")
            identities.add(item["id"])
            string(item["statement"])
            require(isinstance(item["metric"], str) and item["metric"] in context["metrics"], "unregistered metric")
            threshold = item["minimum_improvement"]
            require(type(threshold) in (int, float) and 0 <= threshold <= 1e9, "invalid threshold")
            baseline = item["baseline_experiment_id"]
            token(baseline)
            require(matrix.get(baseline, {}).get("role") == "baseline", "unknown baseline")
            mapping_ids(item["candidate_experiment_ids"])
            allowed = [matrix.get(name, {}).get("role") for name in item["candidate_experiment_ids"]]
            require(all(role in ("candidate", "followup") for role in allowed) and "candidate" in allowed,
                    "hypothesis requires an approved primary candidate")
    elif role == "coder":
        if value.get("kind") == "done":
            shape(value, "kind note")
            string(value["note"])
        else:
            shape(value, "kind tool arguments reason" if "reason" in value else "kind tool arguments")
            require(value["kind"] == "tool", "invalid action kind")
            action_args(value["tool"], value["arguments"])
            if "reason" in value:
                string(value["reason"], 1000)
    elif role == "evaluator":
        shape(value, "action experiment hypothesis_ids reason")
        require(value["action"] in ("verify", "revise", "conclude", "approval"), "invalid evaluation action")
        string(value["reason"])
        if value["action"] in ("verify", "revise"):
            token(value["experiment"])
            mapping_ids(value["hypothesis_ids"])
        else:
            require(value["experiment"] is None and value["hypothesis_ids"] == [], "unexpected experiment selection")


def mock(role, context):
    metrics = context.get("metrics", [])
    if role == "researcher":
        return {"sources": [{"id": item["id"], "summary": "Read the registered project notes."}
                            for item in context.get("sources", [])], "missing": []}
    if role == "planner":
        matrix = context["experiments"]
        baseline = next(key for key, value in matrix.items() if value["role"] == "baseline")
        return {"question": context["topic"], "hypotheses": [{
            "id": "h1", "statement": "The registered method improves the primary metric.",
            "metric": next(iter(metrics)), "minimum_improvement": 0,
            "baseline_experiment_id": baseline, "candidate_experiment_ids": [
                key for key, value in matrix.items() if value["role"] != "baseline"
            ],
        }]}
    if role == "reviewer":
        return {"accepted": True, "notes": ["Review the test record and the controlled evaluation split."]}
    if role == "reporter":
        return {"summary": "See the independent measurements recorded by the Controller.",
                "limitations": ["A single independent test partition."]}
    if role == "evaluator":
        matrix = context["experiments"]
        remaining = [key for key, entry in matrix.items() if entry["role"] == "followup"
                     and key not in {item["experiment_id"] for item in context.get("validation", [])}]
        if context.get("followups_remaining", 0) and remaining:
            identifier = remaining[0]
            return {"action": "verify", "experiment": identifier, "hypothesis_ids": [
                h["id"] for h in context["hypotheses"] if identifier in h["candidate_experiment_ids"]
            ], "reason": "Compare a registered variant with the measured candidate."}
        return {"action": "conclude", "experiment": None, "hypothesis_ids": [], "reason": "Record the comparisons."}
    step = context["cycle_step"]
    observations = context["observations"]
    name = next(iter(context["editable"]))
    tests = [key for key, val in context["commands"].items() if val == "test"]
    candidate = context["target"]
    def tool(kind, **arguments):
        return {"kind": "tool", "tool": kind, "arguments": arguments}
    if step == 1:
        return tool("list_files")
    if step == 2:
        return tool("search_code", query="predict")
    if step == 3:
        return tool("read_file", path=name)
    if step == 4:
        return tool("run_experiment", id=candidate)
    if step == 5:
        read = next((row["result"] for row in reversed(observations) if row["tool"] == "read_file"), {})
        action = tool("apply_patch", path=name, sha256=read.get("sha256", "0" * 64),
                      old="return broken_prediction(x)", new="return slope * x")
        action["reason"] = "The failed run called an undefined function. Use the slope fitted from the training data."
        return action
    if step == 6:
        return tool("git_diff")
    if step == 7:
        return tool("run_test", id=tests[0])
    if step == 8:
        return tool("run_experiment", id=candidate)
    return {"kind": "done", "note": "Record the test and the measured candidate."}

