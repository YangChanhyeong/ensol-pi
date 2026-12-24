# Research Orchestrator v0.3

`harness` 모드는 승인된 기존 프로젝트에서 Local LLM이 코드 탐색, 수정, 격리 실행, 오류 복구를 수행한다. 기준선과 후보는 validation에서 검증하고 최종 방법을 고정한 뒤 독립 test에서 평가한다.

[Agent Harness 아키텍처](docs/agent-harness.md) · [도구 및 실행 환경](docs/harness-tools.md) · [Local LLM 실행 가이드](docs/v0.3-local-llm.md) · [End-to-End 예제](examples/harness-lab/README.md) · [v0.3 검증 결과](docs/v0.3-results.md)

[Local LLM 실행 가이드](docs/local-llm.md) · [vLLM smoke test](docs/llm-smoke.md) · [v0.2.1 검증 보고서](docs/v0.2.1-results.md) · [변경 이력](CHANGELOG.md)

배포 wheel은 `python3 -m pip install --no-index research_orchestrator-0.3.0-py3-none-any.whl`로 오프라인 설치할 수 있다.

## v0.1 호환 모드

자연어 주제로 프로젝트를 만들고, 오프라인 계획을 승인한 뒤 Mock 또는 고정 CPU Fixture를 실행하는 Linux CLI다. 기본 모드는 Mock이며 CPU Fixture 모드에서는 별도 Python 프로세스가 평균 절대 오차를 계산한다.

## 빠른 실행

Python 3.11 이상이 필요하다. 소스에서 실행할 때 런타임 패키지 설치가 필요 없다.

```bash
cd /workspace/research-orchestrator
export PYTHONPATH="$PWD/src"
export RESEARCH_HOME="$PWD/.research"
PROJECT_ID=$(python3 -m research_orchestrator init \
  --topic "선형 예측기의 오차 비교" --mode cpu_fixture \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
python3 -m research_orchestrator plan "$PROJECT_ID"
python3 -m research_orchestrator approve "$PROJECT_ID" --plan-version 1
python3 -m research_orchestrator run "$PROJECT_ID"
python3 -m research_orchestrator report "$PROJECT_ID"
```

`plan`은 검토할 계획과 SHA-256을 JSON으로 출력한다. 검토한 해시를 명시하려면 `approve`에 `--plan-hash`를 추가한다. CPU Fixture의 기대값은 기준선 MAE 3.0, 후보 MAE 0.0이다. Mock 시연에서는 프로젝트 생성 시 `--mode cpu_fixture`를 생략한다.

이미 설치된 setuptools와 wheel을 사용하는 환경에서는 `python3 -m pip install --no-index --no-build-isolation .`로 `research` 명령을 설치할 수 있다. 아래 예시는 설치된 명령을 사용한다.

| 목적 | 명령 |
|---|---|
| 현재 계획 다시 보기 | `research plan "$PROJECT_ID" --show` |
| 검토할 로컬 문헌 등록 | `research plan "$PROJECT_ID" --reference ./paper.md --require-evidence` |
| 확인할 URL 기록 | `research plan "$PROJECT_ID" --reference-url https://example.org/paper` |
| 한도를 바꾼 새 계획 생성 | `research plan "$PROJECT_ID" --max-experiments 3 --max-calls 20 --max-seconds 90 --concurrency 2` |
| 실행 상태 및 시도 이력 확인 | `research status "$PROJECT_ID"` |
| 별도 터미널에서 일시정지 | `research stop "$PROJECT_ID"` |
| 중단된 작업 재개 | `research resume "$PROJECT_ID"` |
| 프로젝트 실행 취소 | `research stop "$PROJECT_ID" --cancel` |

URL은 미확인 문헌으로 등록된다. 로컬 문헌은 명시적으로 전달한 UTF-8 Markdown·텍스트 파일만 복사해 해시를 기록한다. `--require-evidence`를 설정하면 제공 문헌이 없는 계획은 차단된다. 가져온 문헌의 학술적 타당성 확인은 사용자가 수행한다.

## 저장과 복구

- `RESEARCH_HOME/storage/state.db`에 상태, 승인, 예약, 시도, 사용량, 산출물 메타데이터와 이벤트를 저장한다. 기본 위치는 실행 디렉터리의 `.research`다.
- `projects/<id>/plans`의 YAML 파일은 JSON 호환 구문을 사용한다. 새 계획을 만들면 승인 버전이 증가한다. 이미 승인된 저장본의 서식만 고쳐도 해시는 유지된다. 내용 변경은 새 계획에 반영한다.
- `projects/<id>/experiments/<experiment>/attempts/<attempt>`에서 원본 지표, 로그, Config, manifest를 확인한다. 보고서를 다시 만들면 현재 해시가 검증된 수치만 표시한다.
- 실행을 멈추면 새 배정을 중지한다. 진행 중인 CPU 작업은 신원이 확인되면 종료한다. 재개 명령은 이전 실행의 완료 기록 또는 종료 여부를 먼저 확인한다. 종료 여부 확인이 필요한 시도는 `INTERRUPTED`로 보존한다.
- Mock과 고정 CPU Fixture 완료는 보고서에 모드를 표시한다. 실제 사내 모델, GPU, 외부 검색, 생성 코드의 무인 실행은 Phase 5 이후의 연동 범위다. 운영 대상은 신뢰된 로컬 작업 공간의 단일 Controller다. 대기 시간과 프로세스 정리로 OS 스케줄링 지연이 생길 수 있으며 예약과 실제 사용량을 상태에 기록한다.

## 테스트

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Git Worktree 검증 테스트에는 `git`이 필요하다. [MVP 인수 기록](docs/mvp-acceptance.md)에서 각 합격 기준의 확인 경로를 볼 수 있다.

