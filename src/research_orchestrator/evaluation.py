from .artifacts import read_metrics
from .files import decode
from .memory import verified_content
from .policy import Plan
from .store import Store


def classify(improvements: list[float], *, minimum: int, threshold: float,
             allow_partial: bool = False) -> str:
    """Classify comparable research observations under a predeclared rule."""
    if len(improvements) < minimum:
        return "inconclusive"
    successes = sum(value > threshold for value in improvements)
    if successes == len(improvements):
        return "supported"
    if successes and allow_partial:
        return "partially_supported"
    return "refuted" if successes == 0 else "inconclusive"


def observation(store: Store, plan: Plan, task_id: str) -> dict | None:
    metric = verified_content(store, plan, task_id, "metrics.json")
    manifest = verified_content(store, plan, task_id, "manifest.json")
    if metric is None or manifest is None or metric[1:3] != manifest[1:3]:
        return None
    metadata = decode(manifest[3])
    if (
        metadata["plan_sha256"] != plan.digest or metadata["evaluation"] != plan.document["evaluation"]
        or metadata["attempt_id"] != metric[1] or metadata["origin"] != plan.document["mode"]
    ):
        return None
    result = read_metrics(metric[3], metric[2])
    return {
        "mae": result["mae"], "attempt_id": metric[1], "origin": metric[2],
        "path": str(metric[0].relative_to(store.project_path(plan.project_id))),
    }


def compare(store: Store, plan: Plan) -> dict | None:
    baseline = observation(store, plan, "baseline")
    candidate = observation(store, plan, "candidate")
    if not baseline or not candidate or baseline["origin"] != candidate["origin"]:
        return None
    followup = observation(store, plan, "followup")
    return {
        "baseline": baseline, "candidate": candidate, "followup": followup,
        "improvement": baseline["mae"] - candidate["mae"],
    }


def decision(plan: Plan, state: str, reason: str, comparison=None, note=None) -> dict:
    return {
        "state": state, "reason": reason, "mode": plan.document["mode"], "version": plan.version,
        "plan_sha256": plan.digest, "research_verdict": None, "comparison": comparison, "note": note,
    }

