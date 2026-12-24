import html
import os
from pathlib import Path

from .artifacts import ArtifactError
from .evaluation import observation
from .files import atomic_write
from .memory import lookup, verified
from .planning import read_plan
from .references import verify_sources
from .store import ResearchError, Store
from .workflow import status


def text(value) -> str:
    value = html.escape(str(value), quote=False).replace("\n", " ").replace("\r", " ")
    for symbol in ("\\", "`", "*", "_", "[", "]", "|"):
        value = value.replace(symbol, "\\" + symbol)
    return value


def link(path: Path, report_directory: Path, label: str) -> str:
    return f"[{label}]({os.path.relpath(path, report_directory)})"


def render(store: Store, project_id: str) -> Path:
    project = store.load(project_id)
    root = store.project_path(project_id)
    directory = root / "reports"
    if directory.resolve() != directory:
        raise ResearchError("report path escapes project")
    plan = read_plan(store, project_id)
    if project.mode == "harness":
        from .harness_report import render as harness_render
        return harness_render(store, project, plan, directory)
    if project.mode == "local_llm":
        from .dynamic_report import render_local
        return render_local(store, project, plan, directory)
    document = plan.document
    data = status(store, project_id)
    decisions = [
        item["value"] for item in lookup(store, project_id, ("decision",))
        if item["version"] == plan.version and item["value"]["state"] == project.state
    ]
    note = decisions[-1]["note"] if decisions else None
    mode = "모의 결과" if project.mode == "mock" else "CPU Fixture 실측"
    lines = [
        f"# 연구 보고서 · {mode}", "",
        "## 1. 연구 목적 및 가설", "",
        f"- 주제 — {text(project.topic)}",
        f"- 연구 질문 — {text(document['question'])}",
        f"- 실행 범위 — {text(document['scope'])}",
    ]
    for item in document["hypotheses"]:
        lines.append(
            f"- {text(item['id'])} — {text(item['statement'])} "
            f"반증 조건은 개선량 {text(item['falsification']['operator'])} "
            f"{item['falsification']['improvement']:g}이다."
        )

    lines += ["", "## 2. 선행 연구와 출처", ""]
    if not document["references"]:
        lines.append("제공된 문헌이 없다.")
    for ref in document["references"]:
        if "path" in ref:
            try:
                verify_sources(root, [ref])
                src = link(root / ref["path"], directory, "가져온 파일")
                lines.append(f"- {text(ref['title'])} · 내용 미확인 · {src}")
            except (ResearchError, OSError):
                lines.append(f"- {text(ref['title'])} · 저장 파일 검증 실패")
        else:
            lines.append(f"- {text(ref['title'])} · 접근 및 내용 미확인")

    rule = document["evaluation"]
    lines += [
        "", "## 3. 실험 환경과 평가 규약", "",
        f"- 기준선 — {text(document['baseline'])}",
        f"- 데이터와 분할 — {text(rule['dataset'])}, {text(rule['split'])}",
        f"- 지표와 집계 — {text(rule['metric'])}, {text(rule['aggregation'])}, 값이 낮을수록 개선",
        f"- 계획 v{plan.version:03d} · SHA-256 `{plan.digest}`",
        "", "## 4. 실험 결과", "",
        "| 실험 | 출처 | MAE | 원본 |",
        "|---|---|---:|---|",
    ]
    found = {}
    problems = []
    completed = {row["id"] for row in data["tasks"]
                 if row["state"] == "COMPLETED" and row["version"] == plan.version}
    for task_id in ("baseline", "candidate", "followup"):
        try:
            metric = observation(store, plan, task_id)
        except (ArtifactError, OSError, ValueError, KeyError):
            metric = None
        if metric is None:
            if task_id in completed:
                problems.append(task_id)
            continue
        found[task_id] = metric
        original = link(root / metric["path"], directory, "metrics.json")
        lines.append(f"| {task_id} | {mode} | {metric['mae']:g} | {original} |")
    if not found:
        lines += ["", "검증된 수치가 없다."]
    if problems:
        lines += ["", f"산출물 검증 실패 · {', '.join(problems)}"]

    lines += ["", "## 5. 관찰과 해석", ""]
    if "baseline" in found and "candidate" in found:
        improvement = found["baseline"]["mae"] - found["candidate"]["mae"]
        lines += [
            f"- 관찰 — 기준선 대비 후보의 MAE 감소량은 {improvement:g}이다.",
            "- 해석 범위 — 고정 입력과 평가 규약으로 측정 경로를 확인했다.",
        ]
    notes = verified(store, plan, "report_notes", "result.json")
    if notes is not None:
        lines.append(f"- 보고 단계 기록 — {link(notes[0], directory, 'result.json')}")

    lines += ["", "## 6. 결론 및 부정적 결과", "",
              f"- 상태 — {text(project.state)} · {text(project.reason or '결론 대기')}",
              "- 연구 가설 판정 — 보류"]
    for attempt in data["attempts"]:
        if attempt["version"] == plan.version and attempt["reason"]:
            lines.append(
                f"- {text(attempt['task_id'])} · `{attempt['id']}` · {text(attempt['reason'])}"
            )
    lines += ["", "## 7. 한계와 후속 실험", ""]
    lines.extend(f"- {text(item)}" for item in document["missing"])
    if note:
        lines.append(f"- 후속 실험 결과 — {text(note)}")
    lines.append("- 실제 연구의 검증에는 승인된 실험 데이터, 독립 평가 규약, 검토된 문헌이 필요하다.")

    lines += ["", "## 8. 실행 및 산출물 참조", ""]
    for task_id, metric in found.items():
        references = []
        for item in ("config.yaml", "manifest.json", "runner.log", "analysis.md"):
            record = verified(store, plan, task_id, item)
            if record and record[1] == metric["attempt_id"]:
                references.append(link(record[0], directory, item))
            else:
                references.append(f"{item} 검증 실패")
        lines.append(f"- {task_id} · attempt `{metric['attempt_id']}` · " + " · ".join(references))
    path = directory / "research_report.md"
    atomic_write(path, ("\n".join(lines) + "\n").encode())
    return path

