from pathlib import Path
from uuid import uuid4

from .files import canonical, decode, write_json
from .models import Task, utc_now
from .policy import Approval, Plan
from .providers import ProviderError, Router
from .provider_usage import record as record_provider_usage
from .references import import_source, unverified_url, verify_sources
from .registry import fingerprint, snapshot
from .store import ResearchError, Store


DEFAULT_BUDGET = {
    "experiments": 4, "calls": 20, "seconds": 90.0, "concurrency": 1,
    "task_timeout": 5.0, "retry_limit": 1, "gpu_ids": [],
}
TOKEN_BUDGET = {"input_tokens": 1_000_000, "output_tokens": 100_000}


def plan_path(store: Store, project_id: str, version: int) -> Path:
    path = store.project_path(project_id) / "plans" / f"plan_v{version:03d}.yaml"
    if path.resolve() != path:
        raise ResearchError("plan path escapes the project")
    return path


async def build(
    store: Store, project_id: str, router: Router, *,
    sources: list[Path] | None = None, urls: list[str] | None = None,
    require_evidence: bool | None = None, budget: dict | None = None, followup: bool | None = None,
    local_options: dict | None = None, clear_references: bool = False, planner_selected: bool = False,
    regenerate: bool = False,
) -> Plan:
    project_path = store.project_path(project_id)
    if len(sources or []) + len(urls or []) > 20:
        raise ResearchError("at most 20 supplied references per plan")
    # Perform local input validation before changing project state.
    with store.connection() as db:
        project = store.get(db, project_id)
        previous_plan = read_plan(store, project_id, db=db, verify_file=False) if project.plan_version else None
    previous = previous_plan.document if previous_plan else {}
    if project.state in {"RUNNING", "ANALYZING", "CANCELLED"}:
        raise ResearchError("stop the active project before making a new plan")
    refs = [] if clear_references else list(previous.get("references", []))
    refs.extend(import_source(project_path, path) for path in sources or [])
    refs.extend(unverified_url(url) for url in urls or [])
    refs = list({source["id"]: source for source in refs}.values())
    if len(refs) > 20:
        raise ResearchError("at most 20 supplied references per plan")
    verify_sources(project_path, refs)
    followup = previous.get("followup", True) if followup is None else followup
    require_evidence = previous.get("require_evidence", False) if require_evidence is None else require_evidence
    defaults = dict(DEFAULT_BUDGET)
    is_local = project.mode == "local_llm"
    if is_local:
        from . import local_planning
        defaults.update(TOKEN_BUDGET)
        router, settings = local_planning.prepare(store, project, previous, local_options or {})
        if settings["provider"]["adapter"] == "vllm":
            timeout = settings["provider"]["timeout"]
            defaults.update(task_timeout=min(600, timeout + 1), seconds=max(600, timeout * 12))
        else:
            defaults.update(seconds=180)
        if (settings["dataset"] or {}).get("validation_count"):
            defaults.update(experiments=6)
    else:
        if local_options and any(value is not None for value in local_options.values()):
            raise ResearchError("local provider settings require a local_llm project")
        if previous_plan and not planner_selected and router.roles["planner"] == "mock":
            roles = previous.get("resources", {}).get("providers", {})
            if roles.get("planner") == "mock_alt" and "mock_alt" in router.providers:
                router = Router(roles, router.providers)
        settings = snapshot(project.mode, router.roles)
    limits = {**defaults, **previous.get("budget", {}), **(budget or {})}
    validate_budget(limits, local=is_local)
    with store.transaction() as db:
        if db.execute(
            "SELECT 1 FROM attempts WHERE project_id=? AND ended_at IS NULL", (project_id,)
        ).fetchone():
            raise ResearchError("resolve outstanding attempts before replanning")
        project = store.move(db, project_id, "PLANNING")
        stamp = project.plan_version
        if stamp != (previous_plan.version if previous_plan else 0):
            raise ResearchError("project changed during planning")

    version = stamp + 1
    if is_local and previous.get("format_version") == 2 and not regenerate and not any(
        (sources, urls, clear_references, (local_options or {}).get("dataset"))
    ):
        scope = {**previous["followup_scope"], "rounds": 2 if followup else 0,
                 "actions": ["validate", "ablation", "revise", "review_failure"] if followup else []}
        document = {**previous, "version": version, "budget": limits, "resources": settings,
                    "require_evidence": require_evidence, "followup": bool(followup), "followup_scope": scope,
                    "planning_policy": local_planning.planning_limits(settings)}
        return persist(store, project_id, stamp, document)

    context = {"topic": project.topic, "source_ids": [ref["id"] for ref in refs]}
    if is_local:
        from .context import prior_context, sources_for
        from .dynamic_loop import comparisons, measurements
        history = prior_context(store, project_id, stamp)
        with store.connection() as db:
            latest = db.execute(
                "SELECT MAX(version) FROM approvals WHERE project_id=?", (project_id,),
            ).fetchone()[0]
            approved = read_plan(store, project_id, latest, db=db, verify_file=False) if latest else None
        plan_keys = ("version", "question", "hypotheses", "evaluation", "experiment_matrix")
        context.update(
            contract="dynamic-v1", schema_revision=2, sources=sources_for(store, project_id, refs),
            **local_planning.summary(settings),
            previous_plan={key: previous[key] for key in plan_keys if key in previous},
            previous_approved_plan={key: approved.document[key] for key in plan_keys} if approved else None,
            results=measurements(store, previous_plan)[-12:] if previous_plan else [],
            comparisons=comparisons(store, previous_plan)[-24:] if previous_plan else [],
            failures=history["failures"], decisions=history["decisions"],
            remaining={key: max(0, limits[key] - value)
                       for key, value in {**history["usage"], **history["token_usage"]}.items()},
        )
    try:
        if is_local:
            results = await local_planning.propose(store, project_id, version, router, settings, context)
        else:
            results = {}
            for role in ("researcher", "planner"):
                with store.transaction() as db:
                    if store.get(db, project_id).state != "PLANNING":
                        raise ResearchError("project changed during planning")
                    db.execute("INSERT INTO planning_usage VALUES(?,?,?,?,?)",
                               (project_id, router.roles[role], role, 1, utc_now()))
                results[role] = await router.dispatch(Task(role, "planning", role), uuid4().hex, context)
        researcher, planner = results["researcher"], results["planner"]
    except ResearchError as exc:
        with store.transaction() as db:
            if not is_local and isinstance(exc, ProviderError) and exc.token_usage:
                record_provider_usage(db, project_id, stamp + 1, role, exc)
            current = store.get(db, project_id)
            if current.state == "PLANNING" and current.plan_version == stamp:
                store.move(db, project_id, "INCONCLUSIVE", "planning_provider_failed")
        raise

    missing = []
    if require_evidence and not any(ref["status"] == "imported_unreviewed" for ref in refs):
        missing.append("사용자가 제공한 오프라인 문헌이 필요합니다.")
    claims = [
        {"reference_id": ref["id"], "status": ref["status"], "location": ref.get("location"),
         "assertion": "자료를 등록했다. 문헌의 내용 및 연구 주제와의 관련성은 독립적으로 검증하지 않았다."}
        for ref in refs if ref["id"] in researcher.payload["sources"]
    ]
    document = {
        "project_id": project_id, "version": version, "mode": project.mode,
        "topic": project.topic, "question": planner.payload["question"],
        "scope": "고정 오프라인 검증 시나리오. 연구 주제의 실증 연구 근거는 별도 확보.",
        "references": refs, "claims": claims, "missing": missing,
        "hypotheses": [{
            "id": "h01", "statement": planner.payload.get("hypothesis", ""),
            "support": {"operator": ">", "improvement": 0.0},
            "falsification": {"operator": "<=", "improvement": 0.0},
            "minimum_comparisons": 1, "partial_support": None,
        }],
        "baseline": "predict-zero-v1", "candidates": ["linear-v1"],
        "experiment_matrix": {
            "baseline": {"strategy": "constant_zero", "seed": 0},
            "candidate": {"strategy": "fixed_linear", "coefficient": 2, "seed": 0},
            "followup": {"strategy": "repeat_fixed_linear", "coefficient": 2, "seed": 0}
            if followup else None,
        },
        "evaluation": {
            "metric": "mae", "unit": "absolute error", "direction": "lower", "aggregation": "mean",
            "dataset": "builtin-linear-v1", "split": "fixture-v1", "seeds": [0],
            "code": "fixture-mae-v1", "test_reuse": "predeclared_fixture_only",
        },
        "followup": bool(followup), "budget": limits, "resources": settings,
        "require_evidence": require_evidence,
        "planning_policy": {"external_calls": 0, "paid_calls": 0, "offline_calls_per_plan": 2},
    }
    if is_local:
        document["format_version"] = 2
        document.update(local_planning.document_fields(planner.payload, researcher.payload, refs, settings, followup))
        provider_config = settings["provider"]
        document["planning_provenance"] = {
            "adapter": planner.provider_id, "version": version, "is_mock": planner.is_mock,
            "model_name": provider_config.get("model_name"),
            "endpoint_kind": provider_config.get("endpoint_kind"),
        }
        document["planning_policy"] = local_planning.planning_limits(settings)
        missing = document["missing"]
    return persist(store, project_id, stamp, document)


def persist(store: Store, project_id: str, stamp: int, document: dict) -> Plan:
    version = document["version"]
    missing = document["missing"]
    digest = fingerprint(canonical(document))
    with store.transaction() as db:
        current = store.get(db, project_id)
        if current.state != "PLANNING" or current.plan_version != stamp:
            raise ResearchError("project changed during planning")
        write_json(plan_path(store, project_id, version), document)
        write_json(store.project_path(project_id) / "hypotheses" / f"v{version:03d}.json", document["hypotheses"])
        db.execute(
            "INSERT INTO plans VALUES(?,?,?,?)",
            (project_id, version, digest, canonical(document).decode()),
        )
        db.execute("UPDATE projects SET plan_version=? WHERE id=?", (version, project_id))
        store.event(db, project_id, "plan_created", version=version, digest=digest, missing=missing)
        store.move(db, project_id, "INCONCLUSIVE" if missing else "AWAITING_APPROVAL",
                   "blocked" if missing else None)
    return Plan(project_id, version, digest, document)


def validate_budget(budget: dict, *, local=False) -> None:
    expected = set(DEFAULT_BUDGET) | (set(TOKEN_BUDGET) if local else set())
    if set(budget) != expected or budget["gpu_ids"] != []:
        raise ResearchError("real GPU resources are unavailable in offline mode")
    for name, lo, hi in (
        ("experiments", 0, 100), ("calls", 0, 1_000), ("concurrency", 1, 8), ("retry_limit", 0, 5),
    ):
        value = budget[name]
        if type(value) is not int or not lo <= value <= hi:
            raise ResearchError(f"{name} must be an integer from {lo} to {hi}")
    for name, lo, hi in (("seconds", 0, 86_400), ("task_timeout", 0.05, 600 if local else 30)):
        value = budget[name]
        if type(value) not in {int, float} or not lo <= value <= hi:
            raise ResearchError(f"{name} must be from {lo} to {hi}")
    if local:
        for name in TOKEN_BUDGET:
            if type(budget[name]) is not int or not 0 <= budget[name] <= 100_000_000:
                raise ResearchError(f"{name} must be an integer from 0 to 100000000")


def read_plan(
    store: Store, project_id: str, version: int | None = None, *, db=None, verify_file: bool = True
) -> Plan:
    if db is None:
        with store.connection() as connection:
            return read_plan(store, project_id, version, db=connection, verify_file=verify_file)
    project = store.get(db, project_id)
    version = project.plan_version if version is None else version
    row = db.execute(
        "SELECT digest,document FROM plans WHERE project_id=? AND version=?", (project_id, version)
    ).fetchone()
    if row is None:
        raise ResearchError("create a plan first")
    if not verify_file:
        return Plan(project_id, version, row["digest"], decode(row["document"]))
    try:
        visible = decode(plan_path(store, project_id, version).read_bytes())
        actual_digest = fingerprint(canonical(visible))
    except (ValueError, OSError) as exc:
        raise ResearchError("cannot read the plan file; regenerate the plan") from exc
    if actual_digest != row["digest"]:
        raise ResearchError("plan content changed; create and approve a new version")
    return Plan(project_id, version, row["digest"], decode(row["document"]))


def load_approval(db, plan: Plan) -> Approval | None:
    row = db.execute(
        "SELECT project_id,version,digest,approved_at FROM approvals WHERE project_id=? AND version=?",
        (plan.project_id, plan.version),
    ).fetchone()
    return Approval(*row) if row else None


def verify_snapshots(store: Store, plan: Plan, roles: dict | None = None) -> None:
    expected = plan.document["resources"]
    if plan.document["mode"] == "local_llm":
        from .local_planning import verify_local
        verify_local(store, plan, roles)
    elif plan.document["mode"] == "harness":
        from .harness_config import verify
        verify(store, plan, roles)
    elif snapshot(plan.document["mode"], expected["providers"] if roles is None else roles) != expected:
        raise ResearchError("approved resources changed; create and approve a new plan")
    verify_sources(store.project_path(plan.project_id), plan.document["references"])


def approve(store: Store, project_id: str, version: int, expected_hash: str | None = None) -> Approval:
    with store.transaction() as db:
        project = store.get(db, project_id)
        if project.plan_version != version:
            raise ResearchError("only the current plan version can be approved")
        plan = read_plan(store, project_id, version, db=db)
        if expected_hash is not None and expected_hash != plan.digest:
            raise ResearchError("reviewed plan hash does not match")
        verify_snapshots(store, plan)
        if plan.document["mode"] == "harness":
            from .harness_protocol import validate
            doc = plan.document
            validate("planner", {"question": doc["question"], "hypotheses": doc["hypotheses"]},
                     {"experiments": doc["harness"]["experiments"], "metrics": doc["evaluation"]["metrics"]})
        elif plan.document.get("format_version") == 2:
            from .research_schema import validate_mappings
            validate_mappings(plan.document["hypotheses"], plan.document["experiment_matrix"])
        existing = load_approval(db, plan)
        if existing is not None:
            return existing
        if plan.document["missing"] or project.state != "AWAITING_APPROVAL":
            raise ResearchError("plan is not ready for approval")
        approved_at = utc_now()
        db.execute("INSERT INTO approvals VALUES(?,?,?,?)", (project_id, version, plan.digest, approved_at))
        db.execute(
            """UPDATE tasks SET state='CANCELLED',reason='superseded'
               WHERE project_id=? AND version<>? AND state IN ('PENDING','READY','WAITING_APPROVAL')""",
            (project_id, version),
        )
        store.event(db, project_id, "approved", version=version, digest=plan.digest)
        store.move(db, project_id, "APPROVED")
        return Approval(project_id, version, plan.digest, approved_at)

