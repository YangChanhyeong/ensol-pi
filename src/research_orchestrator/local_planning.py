import asyncio
import sys
import time
from pathlib import Path
from uuid import uuid4

from . import model_calls
from .artifacts import read_file
from .files import canonical, decode, write_json
from .providers import ProviderError, Router
from .provider_usage import record as record_provider_usage
from .models import Task, utc_now
from .registry import fingerprint
from .research_schema import METRICS, STRATEGIES, check_dataset
from .store import ResearchError
from .vllm import VLLMConfig, VLLMProvider


WORKER = Path(__file__).with_name("dynamic_worker.py").resolve()
PARTITIONED_WORKER = Path(__file__).with_name("partitioned_worker.py").resolve()
MAX_DATA = 2 * 1024 * 1024


def provider_settings(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ProviderError("provider configuration must be a JSON object")
    adapter = value.get("adapter", "vllm")
    if adapter in ("mock", "mock_alt"):
        if set(value) != {"adapter"}:
            raise ProviderError("mock settings only support adapter")
        return {"adapter": adapter}
    if adapter != "vllm":
        raise ProviderError("unknown local provider adapter")
    try:
        config = VLLMConfig(**{key: item for key, item in value.items() if key != "adapter"})
    except TypeError as exc:
        raise ProviderError("unrecognized vLLM configuration field") from exc
    return {"adapter": "vllm", **config.public()}


def router_for(settings: dict) -> Router:
    config = provider_settings(settings)
    adapter = config["adapter"]
    providers = {}
    if adapter == "vllm":
        providers["vllm"] = VLLMProvider(VLLMConfig(**{k: v for k, v in config.items() if k != "adapter"}))
    roles = {role: adapter for role in ("researcher", "planner", "coder", "reviewer", "evaluator", "reporter")}
    return Router(roles, providers)


def dataset_from_path(project: Path, path: Path) -> dict:
    if not path.is_file():
        raise ResearchError("dataset must be an explicitly supplied JSON file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_DATA + 1)
    if len(raw) > MAX_DATA:
        raise ResearchError("dataset exceeds 2 MiB")
    dataset = decode(raw)
    description = check_dataset(dataset)
    source = canonical(dataset)
    sha = fingerprint(source)
    name = f"{sha}.json"
    output = project / "datasets" / name
    write_json(output, dataset)
    return {"id": sha, "path": f"datasets/{name}", **description}


def dataset_bytes(project: Path, dataset: dict) -> bytes:
    raw = read_file(project / "datasets", Path(dataset["path"]).name, 8 * MAX_DATA)
    value = decode(raw)
    if fingerprint(canonical(value)) != dataset["id"] or check_dataset(value) != {
        key: item for key, item in dataset.items() if key not in {"id", "path"}
    }:
        raise ResearchError("registered dataset changed; import and approve a new version")
    return canonical(value)


def prepare(store, project, previous, options):
    old = previous.get("resources", {}) if previous else {}
    settings = options.get("provider")
    if settings is None:
        settings = old.get("provider")
    if settings is None:
        raise ResearchError("local_llm requires an explicitly supplied --provider-config")
    settings = provider_settings(settings)
    root = store.project_path(project.id)
    dataset = old.get("dataset")
    if options.get("dataset") is not None:
        dataset = dataset_from_path(root, options["dataset"])
    if dataset:
        dataset_bytes(root, dataset)
    client = router_for(settings)
    resources = {
        "provider": settings, "providers": dict(client.roles), "dataset": dataset,
        "worker_sha256": fingerprint(PARTITIONED_WORKER.read_bytes()),
        "interpreter": str(Path(sys.executable).resolve()), "python_version": list(sys.version_info[:3]),
    }
    return client, resources


def verify_local(store, plan, roles=None):
    resources = plan.document["resources"]
    if dict(router_for(resources["provider"]).roles) != resources["providers"]:
        raise ResearchError("local provider configuration changed")
    if roles is not None and roles != resources["providers"]:
        raise ResearchError("role bindings do not match the approved plan")
    worker = PARTITIONED_WORKER if plan.document.get("format_version") == 2 else WORKER
    if (
        fingerprint(worker.read_bytes()) != resources["worker_sha256"]
        or str(Path(sys.executable).resolve()) != resources["interpreter"]
        or list(sys.version_info[:3]) != resources["python_version"]
    ):
        raise ResearchError("approved CPU worker or interpreter changed")
    if resources["dataset"]:
        dataset_bytes(store.project_path(plan.project_id), resources["dataset"])


def summary(resources):
    dataset = resources["dataset"]
    if dataset is None:
        return {"dataset": None, "catalog": {"metrics": {}, "strategies": [], "cpu": 1, "gpu": 0}}
    return {
        "dataset": {key: value for key, value in dataset.items() if key != "path"},
        "catalog": {"metrics": METRICS[dataset["kind"]], "strategies": STRATEGIES[dataset["kind"]],
                    "cpu": 1, "gpu": 0},
    }


def planning_limits(settings, *, role_count=2):
    provider = settings["provider"]
    retries = provider.get("format_retries", 0)
    calls = role_count * (1 + retries)
    return {
        "external_calls": 0, "paid_calls": 0, "approved_local_calls_per_plan": calls,
        "input_tokens": calls * provider.get("max_prompt_tokens", 0),
        "output_tokens": calls * provider.get("max_tokens", 0),
        "seconds": calls * provider.get("timeout", 5.0),
    }


async def propose(store, project_id, version, router, settings, context, *, roles=("researcher", "planner")):
    provider = settings["provider"]
    limits = planning_limits(settings, role_count=len(roles))
    deadline = time.monotonic() + limits["seconds"]
    results = {}
    calls_left = limits["approved_local_calls_per_plan"]
    charged = (provider.get("max_prompt_tokens", 0), provider.get("max_tokens", 0))
    for role in roles:
        role_context = dict(context)
        for attempt in range(1 + provider.get("format_retries", 0)):
            seconds = min(provider.get("timeout", 5.0), deadline - time.monotonic())
            if calls_left <= 0 or seconds <= 0:
                raise ProviderError("planning call or time budget exhausted", category="budget_exhausted")
            call_id = uuid4().hex
            began = time.monotonic()
            with store.transaction() as db:
                current = store.get(db, project_id)
                if current.state != "PLANNING" or current.plan_version != version - 1:
                    raise ResearchError("project changed during planning")
                db.execute("INSERT INTO planning_usage VALUES(?,?,?,?,?)",
                           (project_id, router.roles[role], role, 1, utc_now()))
                model_calls.reserve(db, call_id, project_id, version, "planning", role, router.roles[role], charged)
                model_calls.start(db, call_id)
            calls_left -= 1
            try:
                async with asyncio.timeout(seconds):
                    result = await router.dispatch(Task(role, "planning", role), call_id, role_context)
            except (TimeoutError, ProviderError) as failure:
                if isinstance(failure, TimeoutError):
                    failure = ProviderError("planning call timed out", category="timeout")
                with store.transaction() as db:
                    model_calls.finish(db, call_id, usage=failure.token_usage, error=failure.category,
                                       detail=str(failure), seconds=time.monotonic() - began)
                    if failure.token_usage:
                        record_provider_usage(db, project_id, version, role, failure)
                if failure.category not in model_calls.FORMAT_ERRORS or attempt >= provider.get("format_retries", 0):
                    raise failure
                role_context["format_feedback"] = {"kind": failure.category, "detail": str(failure)[:300]}
            else:
                with store.transaction() as db:
                    model_calls.finish(db, call_id, usage=result.token_usage, seconds=time.monotonic() - began)
                    if result.token_usage:
                        record_provider_usage(db, project_id, version, role, result)
                results[role] = result
                if role == "researcher":
                    context["findings"] = result.payload
                break
    return results


def document_fields(payload, researcher, refs, resources, followup):
    dataset = resources["dataset"]
    gaps = [*researcher["missing"], *payload["missing"]]
    imported_ids = {source["id"] for source in refs if source.get("path")}
    if not imported_ids:
        gaps.append("검토할 로컬 문헌을 제공해야 합니다.")
    if not any(source["id"] in imported_ids for source in researcher["sources"]):
        gaps.append("문헌에 근거한 검토를 완료하지 못했습니다.")
    if dataset is None or payload["dataset"] is None:
        gaps.append("등록된 학습·평가 데이터셋을 확인해야 합니다.")
    if payload["required_resources"] != {"cpu": 1, "gpu": 0}:
        gaps.append("요청한 자원이 로컬 CPU 범위를 벗어납니다.")
    experiments = payload["experiments"]
    baseline = next((item for item in experiments if item["role"] == "baseline"), None)
    candidates = [item for item in experiments if item["role"] == "candidate"]
    if not baseline or not candidates or not payload["metrics"] or not payload["hypotheses"]:
        gaps.append("기준선·후보·지표·가설과 판정 규칙을 확정해야 합니다.")
    matrix = {item["id"]: item for item in experiments}
    if any(
        (matrix[c]["strategy"], matrix[c]["features"]) ==
        (matrix[h["baseline_experiment_id"]]["strategy"], matrix[h["baseline_experiment_id"]]["features"])
        for h in payload["hypotheses"] for c in h["candidate_experiment_ids"]
    ):
        gaps.append("기준선과 같은 설정의 후보를 비교에서 제외해야 합니다.")
    metrics = {name: METRICS[dataset["kind"]][name] for name in payload["metrics"]} if dataset else {}
    return {
        "question": payload["question"], "scope": "등록된 데이터와 고정 CPU 학습 전략의 비교",
        "hypotheses": [{**item, "acceptance": "improvement > minimum_improvement",
                        "falsification": "improvement <= minimum_improvement"}
                       for item in payload["hypotheses"]],
        "claims": researcher["sources"], "missing": list(dict.fromkeys(gaps)),
        "baseline": baseline["id"] if baseline else None, "candidates": [item["id"] for item in candidates],
        "experiment_matrix": experiments, "required_resources": payload["required_resources"],
        "evaluation": {"metrics": metrics,
                       "split": "validation" if dataset and "validation_count" in dataset else "legacy_train_test",
                       "dataset": dataset["id"] if dataset else None, "aggregation": "whole_holdout"},
        "followup_scope": {
            "rounds": 2 if followup else 0,
            "actions": ["validate", "ablation", "revise", "review_failure"] if followup else [],
            "strategies": sorted({exp["strategy"] for exp in experiments}),
            "feature_indices": sorted({index for exp in experiments for index in exp["features"]}),
        },
    }

