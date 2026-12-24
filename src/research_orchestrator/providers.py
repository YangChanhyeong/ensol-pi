from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Protocol

from .models import Task, TaskResult
from .store import ResearchError


ROLES = ("researcher", "planner", "executor", "reviewer", "evaluator", "reporter", "coder")


class ProviderError(ResearchError):
    def __init__(self, message, *, provider_id=None, token_usage=None, retryable=False, category="provider_error"):
        super().__init__(message)
        self.provider_id = provider_id
        self.token_usage = token_usage
        self.retryable = retryable
        self.category = category


@dataclass(frozen=True)
class Capabilities:
    text: bool = True
    files: bool = False
    executable_tools: bool = False
    streaming: bool = False
    session: bool = False
    usage_reporting: bool = False
    cancel: bool = False
    is_mock: bool = False


class Provider(Protocol):
    id: str
    def describe_capabilities(self) -> Capabilities: ...
    async def run(self, task: Task, attempt_id: str, context: dict) -> TaskResult: ...
    async def cancel(self, run_id: str) -> bool: ...


class MockProvider:
    def __init__(self, provider_id: str = "mock"):
        self.id = provider_id

    def describe_capabilities(self) -> Capabilities:
        return Capabilities(usage_reporting=True, is_mock=True)

    async def cancel(self, run_id: str) -> bool:
        return False

    async def run(self, task: Task, attempt_id: str, context: dict) -> TaskResult:
        if context.get("contract") == "harness-v1":
            from .harness_protocol import mock
            return TaskResult(task.id, attempt_id, self.id, mock(task.role, context), usage_calls=1)
        if context.get("contract") == "dynamic-v1":
            from .research_schema import mock_payload
            return TaskResult(task.id, attempt_id, self.id, mock_payload(task.role, context), usage_calls=1)
        if task.role == "researcher":
            payload = {"sources": context.get("source_ids", [])}
        elif task.role == "planner":
            topic = context["topic"]
            payload = {
                "question": f"비교 조건을 고정했을 때 후보가 기준선보다 개선되는가? 연구 주제 — {topic}",
                "hypothesis": "후보의 평균 절대 오차가 기준선보다 낮다.",
            }
        elif task.role == "reviewer":
            payload = {"accepted": True}
        elif task.role == "evaluator":
            payload = {"proposal": "followup" if context.get("allow_followup") else None}
        elif task.role == "reporter":
            payload = {"note": "고정 시나리오에서 측정 경로와 결과 추적성을 확인했다."}
        else:
            mae = {"baseline": 3.0, "candidate": 0.5, "followup": 0.25}.get(task.kind)
            payload = {"mae": mae} if mae is not None else {"smoke": True}
        return TaskResult(task.id, attempt_id, self.id, payload, usage_calls=1)


class Router:
    def __init__(self, roles: Mapping[str, str] | None = None, providers=None):
        if roles is not None and not set(roles) <= set(ROLES):
            raise ProviderError("unknown provider role")
        self.roles = {role: (roles or {}).get(role, "mock") for role in ROLES}
        self.providers = {"mock": MockProvider(), "mock_alt": MockProvider("mock_alt"), **(providers or {})}
        if any(not isinstance(name, str) or name not in self.providers for name in self.roles.values()):
            raise ProviderError("only registered offline providers are available")

    async def dispatch(self, task: Task, attempt_id: str, context: dict) -> TaskResult:
        provider = self.providers[self.roles[task.role]]
        capability = provider.describe_capabilities()
        if capability.files or capability.executable_tools:
            raise ProviderError("offline provider cannot request file or tool capability")
        result = await provider.run(task, attempt_id, context)
        if (
            not isinstance(result, TaskResult)
            or (result.task_id, result.attempt_id, result.provider_id) !=
               (task.id, attempt_id, provider.id)
            or result.is_mock is not capability.is_mock or result.status not in {"COMPLETED", "FAILED"}
            or type(result.usage_calls) is not int or result.usage_calls != 1
            or not isinstance(result.payload, dict)
        ):
            raise ProviderError("invalid provider result envelope", category="schema_validation")
        if result.status == "FAILED":
            raise ProviderError(result.failure_reason or "provider reported failure")
        payload = result.payload
        if context.get("contract") == "harness-v1":
            from .harness_protocol import validate
            try:
                validate(task.role, payload, context)
            except ProviderError as exc:
                raise ProviderError(str(exc), provider_id=result.provider_id, token_usage=result.token_usage,
                                    category="schema_validation") from exc
            return result
        if context.get("contract") == "dynamic-v1":
            from .research_schema import validate_payload
            try:
                validate_payload(task.role, payload, context)
            except ProviderError as exc:
                raise ProviderError(str(exc), provider_id=result.provider_id, token_usage=result.token_usage,
                                    category="schema_validation") from exc
            return result
        expected = {
            "researcher": {"sources"}, "planner": {"question", "hypothesis"},
            "reviewer": {"accepted"}, "evaluator": {"proposal"}, "reporter": {"note"},
            "executor": {"mae"} if task.is_experiment else {"smoke"},
        }[task.role]
        if set(payload) != expected:
            raise ProviderError("unexpected provider payload fields")
        for key, value in payload.items():
            if key in {"question", "hypothesis", "note"}:
                valid = isinstance(value, str) and 0 < len(value) <= 4_000
            elif key in {"accepted", "smoke"}:
                valid = value is True
            elif key == "proposal":
                valid = value is None or value == "followup"
            elif key == "sources":
                valid = isinstance(value, list) and all(
                    isinstance(item, str) and item in context.get("source_ids", [])
                    for item in value
                )
            else:
                valid = type(value) in (float, int) and 0 <= value <= 1e12 and math.isfinite(value)
            if not valid:
                raise ProviderError(f"invalid provider field: {key}")
        return result

