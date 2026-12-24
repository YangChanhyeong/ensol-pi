"""Deterministic control policy for the supplied fixtures."""
import json

from research_orchestrator.harness_protocol import mock
from research_orchestrator.models import TaskResult
from research_orchestrator.providers import MockProvider


PATCHES = {
    "repair": ("return missing_factor(x, coefficient)", "return coefficient * x"),
    "algorithm": ("return sum(ratios) / len(ratios)", "return sorted(ratios)[len(ratios) // 2]"),
}
STRUCTURE = {"entrypoint": "train.py", "predictor": "model.py", "tests": "checks.py"}


def action(name, **arguments):
    return {"kind": "tool", "tool": name, "arguments": arguments}


class BenchmarkMock(MockProvider):
    def __init__(self, case_id):
        super().__init__("mock")
        self.case_id = case_id

    async def run(self, task, attempt_id, context):
        role, name = task.role, self.case_id
        if role == "coder":
            steps = {
                "explore": [action("list_files"), action("search_code", query="def predict"),
                            *(action("read_file", path=path) for path in STRUCTURE.values()),
                            action("run_test", id="unit"), action("run_experiment", id="candidate")],
                "compare": [action("run_test", id="unit"), *(action("run_experiment", id=key)
                            for key in ("under", "fit", "over"))],
                "followup": [action("read_file", path="model.py"), action("run_test", id="unit"),
                             action("run_experiment", id="primary")],
            }.get(name)
            if name in PATCHES:
                observed = next((row["result"] for row in context["observations"]
                                 if row["tool"] == "read_file" and row["ok"]), {})
                old, new = PATCHES[name]
                steps = [action("read_file", path="model.py"), action("run_experiment", id="candidate"),
                         action("apply_patch", path="model.py", sha256=observed.get("sha256", "0"*64),
                                old=old, new=new),
                         action("run_test", id="unit"), action("run_experiment", id="candidate")]
            index = context["cycle_step"] - 1
            payload = steps[index] if index < len(steps) else {
                "kind": "done", "note": json.dumps(STRUCTURE) if name == "explore" else "Recorded measured results."
            }
        elif role == "reporter" and name == "followup":
            findings = context["final_test"][0]
            best = max(findings["validation_evidence"], key=lambda item: item["improvement"])
            payload = {
                "summary": json.dumps({
                    "best_validation": best["candidate"], "final_test": findings["final_test_evidence"][0]["candidate"],
                    "generalization": findings["generalization_status"],
                }),
                "limitations": ["Synthetic data"],
            }
        else:
            payload = mock(role, context)
        return TaskResult(task.id, attempt_id, self.id, payload, usage_calls=1)

