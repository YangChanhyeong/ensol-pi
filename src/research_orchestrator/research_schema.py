import re

from .providers import ProviderError


METRICS = {
    "regression": {"mae": "lower", "rmse": "lower"},
    "classification": {"accuracy": "higher", "f1": "higher"},
}
STRATEGIES = {
    "regression": ("train_mean", "linear_ols"),
    "classification": ("train_majority", "nearest_centroid"),
}
ACTIONS = ("validate", "ablation", "revise", "review_failure", "conclude", "approval")
TOKEN = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")

ROLE_SCHEMAS = {
    "researcher": '{"sources":[{"id":"supplied id","summary":"text"}],"missing":["text"]}',
    "planner": (
        '{"question":"text","hypotheses":[{"id":"h1","statement":"text","metric":"mae",'
        '"minimum_improvement":0,"minimum_comparisons":1}],"dataset":"registered ID or null",'
        '"metrics":["mae"],"experiments":[{"id":"baseline","role":"baseline","strategy":"train_mean",'
        '"features":[]},{"id":"candidate","role":"candidate","strategy":"linear_ols","features":[0]}],'
        '"required_resources":{"cpu":1,"gpu":0},"missing":[]}'
    ),
    "coder": '{"summary":"text","files":[{"path":"draft.py","content":"inert draft text"}]}',
    "reviewer": '{"accepted":true,"notes":["text"]}',
    "evaluator": (
        '{"action":"validate|ablation|revise|review_failure|conclude|approval","rationale":"text",'
        '"experiment":null} (for validate/ablation/revise, experiment is '
        '{"parent":"completed candidate ID","strategy":"approved strategy","features":[0]})'
    ),
    "reporter": '{"summary":"text","limitations":["text"]}',
}
V21_ROLE_SCHEMAS = {
    **ROLE_SCHEMAS,
    "planner": ROLE_SCHEMAS["planner"].replace(
        '"minimum_comparisons":1',
        '"minimum_comparisons":1,"baseline_experiment_id":"baseline","candidate_experiment_ids":["candidate"]',
    ),
    "evaluator": ROLE_SCHEMAS["evaluator"].replace('"features":[0]}', '"features":[0],"hypothesis_ids":["h1"]}'),
}


def require(condition, message):
    if not condition:
        raise ProviderError(message)


def shape(value, keys):
    require(isinstance(value, dict) and set(value) == set(keys.split()), f"expected fields: {keys}")


def string(value, limit=2000):
    require(isinstance(value, str) and 0 < len(value.strip()) <= limit and len(value) <= limit,
            "invalid text field")


def sequence(value, limit):
    require(isinstance(value, list) and len(value) <= limit, "invalid list length")


def strings(value, limit):
    sequence(value, limit)
    for item in value:
        string(item)


def token(value):
    require(isinstance(value, str) and TOKEN.fullmatch(value), "invalid identifier")


def number(value, *, low=-1e9, high=1e9):
    require(type(value) in (int, float) and low <= value <= high, "invalid numeric field")


def check_dataset(value) -> dict:
    independent_test = isinstance(value, dict) and "validation" in value
    shape(value, "kind train validation test" if independent_test else "kind train test")
    kind = value["kind"]
    require(isinstance(kind, str) and kind in METRICS, "dataset kind must be regression or classification")
    width = None
    for partition in ("train", "validation", "test") if independent_test else ("train", "test"):
        rows = value[partition]
        sequence(rows, 6000)
        require(bool(rows), "train and evaluation splits both require rows")
        for row in rows:
            shape(row, "x y")
            sequence(row["x"], 32)
            if width is None:
                width = len(row["x"])
            require(0 < len(row["x"]) == width, "dataset features must have consistent width")
            for item in row["x"]:
                number(item, low=-1e6, high=1e6)
            if kind == "classification":
                require(type(row["y"]) is int and row["y"] in (0, 1), "classification labels must be 0 or 1")
            else:
                number(row["y"], low=-1e6, high=1e6)
    if kind == "classification":
        require({row["y"] for row in value["train"]} == {0, 1}, "training split needs both classes")
    counts = {"kind": kind, "width": width, "train_count": len(value["train"]), "test_count": len(value["test"])}
    if independent_test:
        counts["validation_count"] = len(value["validation"])
    return counts


def check_experiment(strategy, features, dataset):
    require(isinstance(strategy, str) and strategy in STRATEGIES[dataset["kind"]], "unregistered CPU strategy")
    sequence(features, dataset["width"])
    require(all(type(v) is int and 0 <= v < dataset["width"] for v in features), "invalid feature indices")
    require(len(set(features)) == len(features) and features == sorted(features), "feature indices must be unique and sorted")
    if strategy in {"train_mean", "train_majority"}:
        require(not features, "constant baseline takes no features")
    elif strategy == "linear_ols":
        require(len(features) == 1, "linear_ols requires exactly one feature")
    else:
        require(bool(features), "nearest_centroid needs at least one feature")


def validate_payload(role: str, value: dict, context: dict):
    if role == "planner":
        validate_plan(value, context)
    elif role == "researcher":
        shape(value, "sources missing")
        sequence(value["sources"], 20)
        allowed = {item["id"] for item in context.get("sources", [])}
        for item in value["sources"]:
            shape(item, "id summary")
            require(isinstance(item["id"], str) and item["id"] in allowed, "unattributed source")
            string(item["summary"])
        strings(value["missing"], 15)
    elif role == "coder":
        shape(value, "summary files")
        string(value["summary"])
        sequence(value["files"], 6)
        for item in value["files"]:
            shape(item, "path content")
            require(isinstance(item["path"], str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,50}\.(py|txt|md)", item["path"])),
                    "draft must use a plain filename")
            string(item["content"], 12000)
        require(len({item["path"] for item in value["files"]}) == len(value["files"]), "duplicate draft filename")
    elif role == "reviewer":
        shape(value, "accepted notes")
        require(type(value["accepted"]) is bool, "review decision must be boolean")
        strings(value["notes"], 20)
    elif role == "evaluator":
        shape(value, "action rationale experiment")
        require(value["action"] in ACTIONS, "unrecognized follow-up action")
        string(value["rationale"])
        experiment = value["experiment"]
        if value["action"] in {"validate", "ablation", "revise"}:
            new = context.get("schema_revision") == 2
            shape(experiment, "parent strategy features hypothesis_ids" if new else "parent strategy features")
            token(experiment["parent"])
            string(experiment["strategy"], 64)
            sequence(experiment["features"], 32)
            require(all(type(index) is int for index in experiment["features"]), "feature indices must be integers")
            if new:
                mapping_ids(experiment["hypothesis_ids"])
        else:
            require(experiment is None, "action must not include an experiment")
    elif role == "reporter":
        shape(value, "summary limitations")
        string(value["summary"], 4000)
        strings(value["limitations"], 20)
    else:
        raise ProviderError("unsupported dynamic provider role")


def validate_plan(value, context):
    shape(value, "question hypotheses dataset metrics experiments required_resources missing")
    string(value["question"])
    strings(value["missing"], 15)
    shape(value["required_resources"], "cpu gpu")
    for name in ("cpu", "gpu"):
        require(type(value["required_resources"][name]) is int and 0 <= value["required_resources"][name] <= 64,
                "invalid required resources")
    dataset = context.get("dataset")
    if value["dataset"] is not None:
        require(dataset and value["dataset"] == dataset["id"], "unknown dataset ID")
    sequence(value["metrics"], 4)
    available = METRICS[dataset["kind"]] if dataset else {}
    require(all(isinstance(item, str) and item in available for item in value["metrics"]),
            "unregistered evaluation metric")
    require(len(set(value["metrics"])) == len(value["metrics"]), "duplicate metric")
    sequence(value["hypotheses"], 10)
    ids = set()
    new = context.get("schema_revision") == 2
    for item in value["hypotheses"]:
        fields = "id statement metric minimum_improvement minimum_comparisons"
        shape(item, fields + " baseline_experiment_id candidate_experiment_ids" if new else fields)
        token(item["id"])
        require(item["id"] not in ids, "duplicate hypothesis")
        ids.add(item["id"])
        string(item["statement"])
        require(item["metric"] in value["metrics"], "hypothesis references an undeclared metric")
        number(item["minimum_improvement"], low=0)
        require(type(item["minimum_comparisons"]) is int and 1 <= item["minimum_comparisons"] <= 16,
                "invalid comparison count")
    sequence(value["experiments"], 12)
    ids = set()
    for item in value["experiments"]:
        shape(item, "id role strategy features")
        token(item["id"])
        require(item["id"] not in ids and item["role"] in ("baseline", "candidate"),
                "duplicate experiment or invalid role")
        ids.add(item["id"])
        require(dataset is not None, "experiment requires a registered dataset")
        check_experiment(item["strategy"], item["features"], dataset)
    if new:
        validate_mappings(value["hypotheses"], value["experiments"])
    else:
        require(sum(item["role"] == "baseline" for item in value["experiments"]) <= 1, "multiple baselines")


def mapping_ids(values):
    sequence(values, 12)
    require(bool(values), "experiment mapping cannot be empty")
    for item in values:
        token(item)
    require(len(set(values)) == len(values), "duplicate experiment mapping")


def validate_mappings(hypotheses, experiments):
    roles = {item["id"]: item["role"] for item in experiments}
    for item in hypotheses:
        baseline = item["baseline_experiment_id"]
        token(baseline)
        require(roles.get(baseline) == "baseline", "unknown baseline experiment ID")
        candidates = item["candidate_experiment_ids"]
        mapping_ids(candidates)
        require(all(roles.get(identifier) == "candidate" for identifier in candidates),
                "unknown candidate experiment ID")


def mock_payload(role, context):
    new = context.get("schema_revision") == 2
    if role == "researcher":
        return {"sources": [{"id": item["id"], "summary": "Provided excerpt is available for review."}
                            for item in context.get("sources", []) if item.get("excerpt")],
                "missing": []}
    if role == "planner":
        data = context.get("dataset")
        metric = next(iter(METRICS[data["kind"]])) if data else None
        methods = STRATEGIES[data["kind"]] if data else ()
        question = f"Does the trusted candidate improve the primary metric for {context['topic']}?"
        return {
            "question": question, "dataset": data["id"] if data else None,
            "metrics": [metric] if metric else [],
            "hypotheses": [{"id": "h1", "statement": question, "metric": metric,
                            "minimum_improvement": 0, "minimum_comparisons": 1,
                            **({"baseline_experiment_id": "baseline", "candidate_experiment_ids": ["candidate"]}
                               if new else {})}] if metric else [],
            "experiments": [
                {"id": "baseline", "role": "baseline", "strategy": methods[0], "features": []},
                {"id": "candidate", "role": "candidate", "strategy": methods[1],
                 "features": [0] if data["kind"] == "regression" else list(range(data["width"]))},
            ] if data else [],
            "required_resources": {"cpu": 1, "gpu": 0}, "missing": [],
        }
    if role == "coder":
        return {"summary": "Use the registered strategy and frozen split.", "files": []}
    if role == "reviewer":
        return {"accepted": True, "notes": ["Review the fixed holdout and configured feature subset."]}
    if role == "evaluator":
        if context.get("round", 1) == 1:
            measurements = context.get("comparisons", [])
            if not measurements:
                action, experiment = "review_failure", None
            else:
                top = measurements[0]
                parent = top["experiment"]
                settings = top["settings"]
                if top["improvement"] > 0:
                    action, experiment = "validate", {"parent": parent, **settings}
                    if new:
                        experiment["hypothesis_ids"] = [top["hypothesis_id"]]
                else:
                    action, experiment = "approval", None
            return {"action": action, "experiment": experiment, "rationale": "Review the observed improvement."}
        return {"action": "conclude", "rationale": "The approved comparisons are recorded.", "experiment": None}
    return {"summary": "The report uses the verified experiment artifacts.", "limitations": ["Single holdout split."]}

