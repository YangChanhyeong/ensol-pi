from .dynamic_loop import comparisons, measurements, outcomes, validation_partition
from .files import atomic_write, decode
from .memory import lookup, verified, verified_content
from .planning import plan_path
from .report import link, text
from .workflow import status


def evidence_table(store, plan, directory, records):
    rows = ["| 실험 | 지표 | 평가 값 | 원본 |", "|---|---|---:|---|"]
    for item in records:
        artifact = verified(store, plan, item["task"], "metrics.json")
        if artifact is None:
            continue
        for metric, value in item["metrics"].items():
            rows.append(f"| {text(item['experiment'])} | {text(metric)} | {value:.8g} | "
                        + link(artifact[0], directory, "metrics.json") + " |")
    if len(rows) == 2:
        rows.extend(["", "검증된 수치가 없다."])
    return rows


def render_local(store, project, plan, directory):
    doc = plan.document
    provider = doc["resources"]["provider"]
    adapter = provider["adapter"]
    identity = ("Mock HTTP" if provider.get("endpoint_kind") == "test_server" else
                text(provider.get("model_name", "모의 응답")))
    provenance = doc.get("planning_provenance")
    validation = measurements(store, plan)
    final = measurements(store, plan, final=True)
    records = validation + final
    verdicts = outcomes(store, plan)
    snapshot = status(store, project.id)
    decision = next(
        (item["value"] for item in reversed(lookup(store, project.id, ("decision",)))
         if item["version"] == plan.version and item["value"]["state"] == project.state), {},
    )
    dataset = doc["resources"]["dataset"]
    lines = [
        "# 연구 보고서 · 등록 CPU 평가", "",
        f"- 연구 질문 — {text(doc['question'])}",
        f"- 실행 상태 — {text(project.state)} · {text(project.reason or '결론 대기')}",
        f"- 연구 판정 상태 — {text(decision.get('research_status', '근거 확인'))}",
        f"- 계획 — {link(plan_path(store, project.id, plan.version), directory, f'v{plan.version:03d}')} · `{plan.digest}`",
        f"- 해석 Provider — {text(adapter)} · {identity}", "",
        "## 제공 자료", "",
    ]
    if provenance:
        model = ("Mock HTTP" if provenance.get("endpoint_kind") == "test_server" else
                 text(provenance.get("model_name") or "모의 응답"))
        lines.insert(6, f"- 계획 생성 — v{provenance['version']:03d} · {text(provenance['adapter'])} · {model}")
    if dataset:
        sizes = f"학습 {dataset['train_count']}건 · test {dataset['test_count']}건"
        if "validation_count" in dataset:
            sizes += f" · validation {dataset['validation_count']}건"
        lines.append(f"- 데이터 — `{dataset['id']}` · {sizes}")
    for source in doc["references"]:
        lines.append(f"- {text(source['title'])} · {text(source['status'])}")
    for claim in doc["claims"]:
        lines.append(f"- 자료 `{claim['id']}`의 Provider 해석 — {text(claim['summary'])}")
    lines.extend(f"- 필요한 입력 — {text(message)}" for message in doc["missing"])

    split = validation_partition(plan)
    heading = "Validation" if split == "validation" else "호환 평가 (train/test)"
    lines += ["", f"## {heading} 성능", "", *evidence_table(store, plan, directory, validation)]
    lines += ["", "## Final test 성능", ""]
    if split == "validation":
        lines += evidence_table(store, plan, directory, final)
        for result in comparisons(store, plan, final=True):
            lines.append(f"- {text(result['hypothesis_id'])} · {text(result['baseline_experiment_id'])} → "
                         f"{text(result['experiment'])} · {text(result['metric'])} · "
                         f"개선량 {result['improvement']:.8g}")
        lines.append("Final test는 고정된 방법을 별도로 평가한 기록이다.")
    else:
        lines.append("두 분할 호환 모드에는 독립적인 최종 평가가 없다.")
    broken = [
        row["id"] for row in snapshot["tasks"]
        if row["version"] == plan.version and row["state"] == "COMPLETED"
        and row["id"].startswith(("exp-", "final-")) and not any(item["task"] == row["id"] for item in records)
    ]
    if broken:
        lines += ["", f"산출물 검증 실패 · {text(', '.join(broken))}"]

    lines += ["", "## 가설별 판정과 근거", ""]
    hypothesis_rows = {item["id"]: item for item in doc["hypotheses"]}
    for judgment in verdicts:
        hypothesis = hypothesis_rows[judgment["id"]]
        verdict = judgment["verdict"] if project.state in {"COMPLETED", "INCONCLUSIVE", "PARTIAL"} else "pending"
        lines.append(f"- {text(judgment['id'])} · {text(hypothesis['statement'])} · **{verdict}** · "
                     f"최소 비교 {hypothesis['minimum_comparisons']}건, 지지 임계값 {hypothesis['minimum_improvement']:g}")
        if not judgment["baseline_experiment_id"]:
            lines.append("  - 기준선과 후보의 연결을 명시한 새 계획 승인이 필요하다.")
        for result in judgment["evidence"]:
            lines.append(f"  - {text(result['baseline_experiment_id'])} → {text(result['experiment'])} · "
                         f"{text(result['metric'])} · 개선량 {result['improvement']:.8g} · "
                         f"기준선 `{result['baseline_attempt_id']}` · 후보 `{result['attempt_id']}`")
    if decision.get("note"):
        lines.append(f"- 다음 단계 — {text(decision['note'])}")

    interpretation = verified_content(store, plan, "report-notes", "result.json")
    lines += ["", "## Provider 해석 및 한계", ""]
    if interpretation:
        payload = decode(interpretation[3])
        lines.extend([text(payload["summary"]), "", *(f"- {text(item)}" for item in payload["limitations"])])
    elif (project.reason or "").startswith("reporter_"):
        lines.append(f"Reporter 산출물을 확인할 수 없다 · {text(project.reason)}")
    lines.append("- 연구 판정은 승인된 비교 규칙과 검증된 탐색 평가를 사용한다.")

    lines += ["", "## 시도 및 증거", ""]
    for item in records:
        links = []
        for name in ("config.yaml", "manifest.json", "runner.log"):
            result = verified(store, plan, item["task"], name)
            if result and result[1] == item["attempt_id"]:
                links.append(link(result[0], directory, name))
        lines.append(f"- {text(item['partition'])} · {text(item['experiment'])} · `{item['attempt_id']}` · " + " · ".join(links))
    for job in snapshot["attempts"]:
        if job["version"] == plan.version and job["reason"]:
            lines.append(f"- {text(job['task_id'])} · {text(job['reason'])} · `{job['id']}`")
    target = directory / "research_report.md"
    atomic_write(target, ("\n".join(lines) + "\n").encode())
    return target

