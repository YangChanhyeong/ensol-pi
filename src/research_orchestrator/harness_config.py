import re
from pathlib import Path

from . import harness_workspace as workspace
from .files import canonical, decode
from .harness_supervisor import DEFAULT_NPROC
from .local_planning import dataset_bytes, dataset_from_path, provider_settings, router_for
from .registry import fingerprint
from .store import ResearchError


SAFE_ID = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")
SUPERVISOR = Path(__file__).with_name("harness_supervisor.py")


def fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) <= set(required) | set(optional):
        raise ResearchError("invalid registration fields: " + ", ".join(required))


def limit(value, low, high, *, integer=True):
    if type(value) not in ((int,) if integer else (int, float)) or not low <= value <= high:
        raise ResearchError(f"registered value must be in [{low}, {high}]")
    return value


def names(value, *, pattern=SAFE_ID, count=48):
    if (not isinstance(value, list) or len(value) > count or
            any(not isinstance(item, str) or not pattern.fullmatch(item) for item in value)):
        raise ResearchError("invalid registered IDs")
    if len(set(value)) != len(value):
        raise ResearchError("duplicate registered ID")
    return value


def clean_path_items(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 256:
        raise ResearchError("register 1 to 256 source paths")
    for item in items:
        workspace.relative(item)
    if len(set(items)) != len(items):
        raise ResearchError("duplicate registered source path")
    return sorted(items)


def validate(config):
    fields(config, ("source", "dataset", "files", "editable", "provider", "sandbox",
                    "commands", "experiments", "budget"), ("weights",))
    for key in ("source", "dataset", "weights"):
        if key in config and (not isinstance(config[key], str) or not config[key]):
            raise ResearchError(f"{key} requires a local path")
    files = clean_path_items(config["files"])
    editable = clean_path_items(config["editable"])
    if not set(editable) <= set(files):
        raise ResearchError("editable files must be registered source paths")
    s = config["sandbox"]
    fields(s, ("backend",), ("image", "memory_mb", "cpus", "gpu_ids", "gpu_mode", "nproc"))
    backend = s["backend"]
    if backend not in ("bubblewrap", "docker"):
        raise ResearchError("an isolated bubblewrap or docker backend is required")
    gpu_mode = s.get("gpu_mode", "none")
    gpu_ids = names(s.get("gpu_ids", []), pattern=re.compile(r"[0-9]{1,3}"), count=8)
    if (gpu_mode not in ("none", "mock", "device") or bool(gpu_ids) != (gpu_mode != "none")
            or gpu_mode == "device" and backend != "docker"):
        raise ResearchError("GPU device mode requires registered Docker device IDs")
    sandbox = {"backend": backend, "gpu_ids": gpu_ids, "gpu_mode": gpu_mode,
               "memory_mb": limit(s.get("memory_mb", 256), 64, 65_536),
               "cpus": limit(s.get("cpus", 1), 0.1, 32, integer=False)}
    if backend == "docker":
        if "nproc" in s:
            raise ResearchError("sandbox.nproc is only supported with bubblewrap")
        image = s.get("image")
        if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise ResearchError("Docker requires a preloaded exact image ID")
        sandbox["image"] = image
    else:
        if "image" in s:
            raise ResearchError("only Docker accepts an image ID")
        sandbox["nproc"] = limit(s.get("nproc", DEFAULT_NPROC), 32, 4096)
    commands = config["commands"]
    if not isinstance(commands, dict) or not commands or len(commands) > 32:
        raise ResearchError("register test and experiment commands")
    names(list(commands), count=32)
    prepared = {}
    for key, cmd in commands.items():
        fields(cmd, ("kind", "argv", "timeout"), ("gpus", "checkpoint", "predictions"))
        argv = cmd["argv"]
        if (not isinstance(argv, list) or not 1 <= len(argv) <= 32
                or any(not isinstance(item, str) or not item or len(item) > 512
                       or any(ord(ch) < 32 for ch in item) for item in argv)
                or backend == "bubblewrap" and argv[0] != "python3"
                or Path(argv[0]).name in {"sh", "bash", "zsh", "dash", "env"}):
            raise ResearchError("command requires a registered argument array")
        if cmd["kind"] not in ("test", "experiment"):
            raise ResearchError("unregistered command kind")
        checkpoint = cmd.get("checkpoint")
        if checkpoint:
            if "/" in workspace.relative(checkpoint):
                raise ResearchError("checkpoint must be a file in the output root")
        gpus = limit(cmd.get("gpus", 0), 0, len(gpu_ids))
        predictions = cmd.get("predictions", {"path": "predictions.json", "format": "json_object"})
        fields(predictions, ("path", "format"), ("column",))
        if "/" in workspace.relative(predictions["path"]) or predictions["format"] not in (
            "json_object", "json_array", "csv"
        ):
            raise ResearchError("unsupported prediction output descriptor")
        if predictions["format"] == "csv":
            if not isinstance(predictions.get("column"), str) or not SAFE_ID.fullmatch(predictions["column"]):
                raise ResearchError("CSV predictions need an approved column name")
        elif "column" in predictions:
            raise ResearchError("only CSV predictions accept a column name")
        prepared[key] = {**cmd, "timeout": limit(cmd["timeout"], 0.1, 86_400, integer=False),
                         "gpus": gpus, "checkpoint": checkpoint, "predictions": predictions}
    matrix = config["experiments"]
    if not isinstance(matrix, dict) or not 2 <= len(matrix) <= 24:
        raise ResearchError("register baseline and candidate experiments")
    names(list(matrix))
    for experiment in matrix.values():
        fields(experiment, ("role", "command", "parameters"))
        cmd = prepared.get(experiment["command"])
        if experiment["role"] not in ("baseline", "candidate", "followup") or not cmd or cmd["kind"] != "experiment":
            raise ResearchError("experiment is not bound to an approved experiment command")
        params = experiment["parameters"]
        if not isinstance(params, dict) or len(params) > 24 or len(canonical(params)) > 4096:
            raise ResearchError("experiment configuration must be a small JSON object")
    if sum(v["role"] == "baseline" for v in matrix.values()) != 1:
        raise ResearchError("register exactly one baseline")
    if not any(v["role"] == "candidate" for v in matrix.values()) or not any(x["kind"] == "test" for x in commands.values()):
        raise ResearchError("register a candidate experiment and a test")
    raw_budget = config["budget"]
    fields(raw_budget, ("steps", "calls", "seconds", "experiments"),
           ("concurrency", "retry_limit", "input_tokens", "output_tokens", "followups", "agent_seconds"))
    budget = {
        "steps": limit(raw_budget["steps"], 1, 100),
        "calls": limit(raw_budget["calls"], 1, 250),
        "seconds": limit(raw_budget["seconds"], 0.1, 604_800, integer=False),
        "experiments": limit(raw_budget["experiments"], 1, 100),
        "concurrency": limit(raw_budget.get("concurrency", 1), 1, 8),
        "retry_limit": limit(raw_budget.get("retry_limit", 1), 0, 3),
        "input_tokens": limit(raw_budget.get("input_tokens", 1_000_000), 0, 100_000_000),
        "output_tokens": limit(raw_budget.get("output_tokens", 100_000), 0, 100_000_000),
        "followups": limit(raw_budget.get("followups", 1), 0, 8),
        "agent_seconds": limit(raw_budget.get("agent_seconds", raw_budget["seconds"]), 0.1, 604_800, integer=False),
        "task_timeout": min(provider_settings(config["provider"]).get("timeout", 4) + 1, 600),
        "gpu_ids": gpu_ids,
    }
    return {"files": files, "editable": editable, "sandbox": sandbox, "commands": prepared,
            "experiments": matrix, "budget": budget, "provider": provider_settings(config["provider"])}


def register(store, project, config_path):
    config_path = config_path.resolve()
    raw = decode(config_path.read_bytes())
    settings = validate(raw)
    project_path = store.project_path(project.id)
    source = (config_path.parent / raw["source"]).resolve()
    dataset = dataset_from_path(project_path, (config_path.parent / raw["dataset"]).resolve())
    if "validation_count" not in dataset:
        raise ResearchError("the harness requires train, validation and independent test splits")
    directory, commit, sha = workspace.stage(project_path, source, settings["files"])
    settings.update(workspace_id=directory.name, baseline_sha=sha, commit=commit)
    settings["weights_sha"] = (workspace.copy_weights(config_path.parent / raw["weights"], directory)
                               if "weights" in raw else None)
    settings["supervisor_sha"] = fingerprint(SUPERVISOR.read_bytes())
    router = router_for(settings["provider"])
    resources = {"provider": settings["provider"], "providers": router.roles, "dataset": dataset}
    return settings, resources, router


def verify(store, plan, roles=None):
    doc = plan.document
    cfg = doc["harness"]
    dataset = doc["resources"]["dataset"]
    dataset_bytes(store.project_path(plan.project_id), dataset)
    workspace.snapshot_root(store, plan, cfg["baseline_sha"])
    if cfg["weights_sha"]:
        path = workspace.regular(workspace.root_for(store, plan), "weights")
        if workspace.file_digest(path) != cfg["weights_sha"]:
            raise ResearchError("registered weights changed")
    if fingerprint(SUPERVISOR.read_bytes()) != cfg["supervisor_sha"]:
        raise ResearchError("approved execution supervisor changed")
    if roles is not None and roles != doc["resources"]["providers"]:
        raise ResearchError("approved harness provider roles changed")

