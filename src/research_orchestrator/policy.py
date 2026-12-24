from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Plan:
    project_id: str
    version: int
    digest: str
    document: dict[str, Any]


@dataclass(frozen=True)
class Approval:
    project_id: str
    version: int
    digest: str
    approved_at: str


@dataclass(frozen=True)
class Request:
    kind: str
    resource_id: str | None = None
    argv: tuple[str, ...] = ()
    gpu_count: int = 0
    task_kind: str | None = None


@dataclass(frozen=True)
class Verdict:
    action: str
    reason: str


def check(request: Request, plan: Plan, approval: Approval | None) -> Verdict:
    if (request.kind not in {"mock", "cpu_fixture", "trusted_cpu", "local_provider", "harness_exec"}
            or request.argv or request.gpu_count and request.kind != "harness_exec"):
        return Verdict("deny", "only fixed offline requests are allowed")
    if request.kind == "mock":
        if request.resource_id is not None or plan.document["mode"] in {"local_llm", "harness"}:
            return Verdict("deny", "mock requests cannot access resources")
    elif request.kind == "harness_exec":
        if plan.document["mode"] != "harness":
            return Verdict("deny", "isolated commands require a harness approval")
        command = plan.document["harness"]["commands"].get(request.resource_id)
        if (
            not command or request.task_kind != "harness_" + command["kind"]
            or request.gpu_count != command["gpus"]
        ):
            return Verdict("deny", "command or device count is outside the approval")
    elif request.kind in {"trusted_cpu", "local_provider"}:
        if (plan.document["mode"] not in {"local_llm", "harness"}
                or request.kind == "trusted_cpu" and plan.document["mode"] != "local_llm"):
            return Verdict("deny", "dynamic requests require the local plan")
        resources = plan.document["resources"]
        if request.kind == "trusted_cpu":
            dataset = resources.get("dataset")
            if not dataset or request.resource_id != dataset["id"] or request.task_kind not in {
                "research_experiment", "research_final"
            } or (request.task_kind == "research_final" and "validation_count" not in dataset):
                return Verdict("deny", "dataset is outside the approved scope")
        elif (
            request.task_kind not in ("coder", "reviewer", "evaluator", "reporter")
            or request.resource_id != resources["providers"].get(request.task_kind)
        ):
            return Verdict("deny", "provider is outside the approved scope")
    elif (
        plan.document["mode"] != "cpu_fixture"
        or request.resource_id != "builtin-linear-v1"
        or request.task_kind not in {"baseline", "candidate", "followup", "smoke"}
    ):
        return Verdict("deny", "CPU fixture is outside the approved scope")
    if approval is None or (approval.project_id, approval.version, approval.digest) != (
        plan.project_id, plan.version, plan.digest
    ):
        return Verdict("wait", "matching plan approval required")
    return Verdict("allow", "within offline approval")

