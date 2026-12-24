import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

from .files import decode
from .store import ResearchError


class ArtifactError(ResearchError):
    pass


@dataclass(frozen=True)
class Artifact:
    name: str
    sha256: str
    size: int
    origin: str


def read_file(root: Path, name: str, maximum: int = 8 * 1024 * 1024) -> bytes:
    path = root / name
    if root.resolve() != root or path.parent != root or path.is_symlink():
        raise ArtifactError(f"invalid artifact path: {name}")
    if not path.is_file():
        raise ArtifactError(f"required artifact missing: {name}")
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if not data or len(data) > maximum:
        raise ArtifactError(f"invalid artifact size: {name}")
    return data


def read_metrics(data: bytes, origin: str) -> dict:
    try:
        metrics = decode(data)
        if origin in {"trusted_cpu", "harness_measurement"}:
            if (
                not isinstance(metrics, dict) or metrics.get("origin") != origin
                or metrics.get("is_mock") is not False or not isinstance(metrics.get("metrics"), dict)
                or not metrics["metrics"] or not set(metrics["metrics"]) <= {"mae", "rmse", "accuracy", "f1"}
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                       or (name in {"accuracy", "f1"} and value > 1)
                       for name, value in metrics["metrics"].items())
                or type(metrics.get("test_count")) is not int or metrics["test_count"] <= 0
            ):
                raise ValueError("invalid trusted CPU metrics")
            return metrics
        value = metrics.get("mae") if isinstance(metrics, dict) else None
        if (
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            or metrics.get("origin") != origin
        ):
            raise ValueError("invalid metric or origin")
        return metrics
    except (ValueError, OverflowError) as exc:
        raise ArtifactError("metrics must be finite and match the measured origin and metric schema") from exc


def collect(root: Path, names: tuple[str, ...], origin: str) -> list[Artifact]:
    artifacts = []
    for name in names:
        data = read_file(root, name)
        if name == "metrics.json":
            read_metrics(data, origin)
        artifacts.append(Artifact(name, hashlib.sha256(data).hexdigest(), len(data), origin))
    return artifacts


def recheck(artifact: Artifact, root: Path) -> bool:
    try:
        return collect(root, (artifact.name,), artifact.origin) == [artifact]
    except (ArtifactError, OSError):
        return False

