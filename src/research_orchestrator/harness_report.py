from .files import atomic_write, decode
from .harness_loop import experiments, findings
from .harness_tools import tools
from .memory import verified_content
from .planning import plan_path
from .report import link, text
from .workflow import status


def render(store, project, plan, directory):
    records = status(store, plan.project_id)
    cfg = plan.document["harness"]
    provider = plan.document["resources"]["provider"]
    model = ("Mock HTTP" if provider.get("endpoint_kind") == "test_server" else
             provider.get("model_name", "Mock"))
    lines = [
        "# Autonomous research report", "",
        f"- 상태 — {text(project.state)} · {text(project.reason or '진행 전')}",
        f"- 주제 — {text(plan.document['question'])}",
        f"- 해석 Provider — {text(model)}", f"- 격리 백엔드 — {text(cfg['sandbox']['backend'])}",
        f"- 승인 계획 — {link(plan_path(store, project.id, plan.version), directory, 'plan')} · `{plan.digest}`",
    ]
    for partition, title in (("validation", "Validation 측정"), ("test", "Final test 측정")):
        lines.extend(["", "## " + title, "", "| 실험 | 지표 | 값 | 실행 장치 | 산출물 |",
                      "|---|---|---:|---|---|"])
        for row in experiments(store, plan, partition=partition):
            metrics = verified_content(store, plan, row["task"], "metrics.json")
            if not metrics:
                continue
            artifact = link(metrics[0], directory, "metrics.json")
            for key, value in row["metrics"].items():
                lines.append(f"| {text(row['experiment_id'])} | {text(key)} | {value:.8g} | "
                             f"{text(row['device_mode'])} | {artifact} |")
    lines.extend(["", "## 가설별 판정", ""])
    for finding in findings(store, plan):
        lines.append(f"- {text(finding['id'])} · validation_verdict={finding['validation_verdict']} · "
                     f"final_test_verdict={finding['final_test_verdict']} · "
                     f"generalization_status={finding['generalization_status']}")
        for field in ("validation_evidence", "final_test_evidence"):
            for item in finding[field]:
                lines.append(f"  - {field} · {text(item['baseline'])} → {text(item['candidate'])} · "
                             f"{text(item['metric'])} 개선량 {item['improvement']:.8g} · "
                             f"시도 `{item['candidate_attempt']}`")
    lines.extend(["", "## 코드 변경 및 실행 이력", ""])
    for item in tools(store, plan):
        observation = item["observation"] or {}
        outcome = observation.get("result", {})
        lines.append(f"- Tool {item['step']} · {text(item['tool'])} · {text(outcome.get('state', observation.get('ok', 'pending')))}")
        if item["tool"] == "apply_patch" and observation.get("ok"):
            lines.append(f"  - 코드 해시 `{outcome['revision']}`")
    for attempt in records["attempts"]:
        if attempt["version"] == plan.version:
            lines.append(f"- {text(attempt['task_id'])} · `{attempt['id']}` · {text(attempt['state'])} "
                         f"· 종료 코드 {text(attempt['exit_code'])} · 사유 {text(attempt['reason'] or '')}")
            parent = store.project_path(project.id)
            artifacts = [item for item in records["artifacts"] if item["attempt_id"] == attempt["id"]
                         and item["name"] in {"manifest.json", "config.yaml", "checkpoint.bin", "stdout.log", "stderr.log"}]
            if artifacts:
                lines.append("  - " + " · ".join(link(parent / item["path"], directory, item["name"]) for item in artifacts))
    interpretation = verified_content(store, plan, "h-report", "result.json")
    lines.extend(["", "## 모델 해석", ""])
    if interpretation:
        item = decode(interpretation[3])
        lines.append(text(item["summary"]))
        lines.extend(f"- {text(note)}" for note in item["limitations"])
    else:
        lines.append("검증된 Reporter 해석이 아직 없다.")
    lines.extend(["", "최종 평가는 방법 고정 뒤 별도 실행했고 탐색 역할에 전달하지 않았다.", ""])
    target = directory / "research_report.md"
    atomic_write(target, "\n".join(lines).encode())
    return target

