from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Project:
    id: str
    topic: str
    mode: str
    state: str
    reason: str | None
    plan_version: int
    stop_request: str | None


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    role: str
    dependencies: tuple[str, ...] = ()
    expected: tuple[str, ...] = ()
    timeout: float = 5.0
    retry_limit: int = 1
    gpu_count: int = 0
    round_id: int = 1
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def is_experiment(self) -> bool:
        return self.kind in {"baseline", "candidate", "followup", "research_experiment", "research_final",
                             "harness_experiment"}


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    attempt_id: str
    provider_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    status: str = "COMPLETED"
    is_mock: bool = True
    failure_reason: str | None = None
    usage_calls: int | None = None
    token_usage: dict[str, int] | None = None

