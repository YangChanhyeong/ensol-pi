from pathlib import Path

from .context import sources_for
from .harness_config import register
from .harness_workspace import read_source
from .local_planning import planning_limits, propose
from .planning import persist
from .references import import_source
from .research_schema import METRICS
from .store import ResearchError


async def build(store, project_id, config_path: Path, references):
    project = store.load(project_id)
    if project.mode != "harness":
        raise ResearchError("register a harness project first")
    if project.state in ("RUNNING", "ANALYZING", "CANCELLED"):
        raise ResearchError("stop execution before preparing a harness plan")
    if len(references) > 12:
        raise ResearchError("register up to twelve references")
    cfg, resources, router = register(store, project, config_path)
    root = store.project_path(project_id)
    sources = [import_source(root, path) for path in references]
    with store.transaction() as db:
        if db.execute("SELECT 1 FROM attempts WHERE project_id=? AND ended_at IS NULL", (project_id,)).fetchone():
            raise ResearchError("resolve outstanding attempts before planning")
        project = store.move(db, project_id, "PLANNING")
    version = project.plan_version + 1
    dataset = resources["dataset"]
    metrics = METRICS[dataset["kind"]]
    context = {
        "contract": "harness-v1", "schema_revision": 2, "topic": project.topic,
        "sources": sources_for(store, project_id, sources), "files": cfg["files"],
        "metrics": metrics, "experiments": cfg["experiments"],
        "dataset": {key: dataset[key] for key in ("kind", "width", "train_count", "validation_count", "test_count")},
        "remaining": cfg["budget"],
    }
    baseline = root / "harness" / cfg["workspace_id"] / "baseline"
    context["source_previews"] = [
        {"path": name, "excerpt": read_source(baseline, name).decode(errors="replace")[:1000]}
        for name in cfg["files"][:8]
    ]
    roles = ("researcher", "planner") if context["sources"] else ("planner",)
    if not context["sources"]:
        context["findings"] = {"sources": [], "missing": ["No reference documents were supplied."]}
    try:
        response = await propose(store, project_id, version, router, resources, context, roles=roles)
    except ResearchError:
        store.transition(project_id, "INCONCLUSIVE", "planning_provider_failed")
        raise
    budget = cfg.pop("budget")
    cfg.pop("provider")
    results = response["planner"].payload
    document = {
        "project_id": project_id, "version": version, "mode": "harness", "format_version": 2,
        "topic": project.topic, **results, "harness": cfg, "budget": budget,
        "references": sources, "claims": context["findings"]["sources"],
        "resources": resources, "planning_policy": planning_limits(resources, role_count=len(roles)), "missing": [],
        "baseline": next(key for key, value in cfg["experiments"].items() if value["role"] == "baseline"),
        "evaluation": {"dataset": dataset["id"], "split": "validation", "metrics": metrics},
        "followup": bool(budget["followups"]),
    }
    return persist(store, project_id, project.plan_version, document)

