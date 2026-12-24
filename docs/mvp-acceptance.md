# 오프라인 MVP 인수 기록

원본 명세서의 AC01~AC12를 오프라인 실행 범위에 맞춰 확인한다. 고정 CPU Fixture에서 계산한 지표는 연구 가설의 실증 판정과 별개다.

| ID | 검증 포인트 | 테스트 |
|---|---|---|
| AC01 | 주제 한 줄에서 계획과 가설·반증 규칙 생성 | test_planning, test_cli |
| AC02 | 승인 전 실행 거부, 계획 버전·내용·문헌 해시 변경 거부 | test_planning, test_cli, test_recovery |
| AC03 | 잘못된 Provider 응답과 누락·비수치·오래된 시도의 산출물 거부 | test_core |
| AC04 | 순환·없는 의존성 거부, 기준선 및 검토·Smoke 순서, 병렬 예약 | test_execution, test_workflow, test_cli |
| AC05 | 실패·재시도·시간 초과·취소, PID와 시작 식별자 검증, Controller 강제 종료 뒤 시도 재사용 | test_recovery, test_runner, test_workflow |
| AC06 | 실험·호출·시간 한도, 프로젝트 누적 사용량, 가상 GPU lease, 경쟁 예약 | test_execution, test_workflow |
| AC07 | 고정 후속 실험 라운드, 반복 실패 제한 및 예산 종료 | test_workflow, test_recovery |
| AC08 | 오프라인 문헌과 미확인 URL, 자료 부족 차단 및 보고서 | test_planning, test_cli |
| AC09 | 수치와 원본 Artifact 링크, 변경된 수치 제외, 관찰과 해석 표시 | test_cli |
| AC10 | 두 모드를 별도 프로젝트에서 재현하고 독립 CPU 프로세스가 MAE 계산 | test_runner, test_cli |
| AC11 | 엔진 변경 없이 대체 Mock Planner 및 Provider를 동일 계약으로 호출 | test_core, test_cli |
| AC12 | 허용 범위를 벗어난 파일 경로, 인수, 다운로드, 전송 거부 | test_core, test_planning, test_runner |

## 구현 선택

- Python 표준 라이브러리 검증과 unittest, JSON 호환 YAML을 사용한다. Runtime 패키지 의존성은 없다.
- 고정 CPU Fixture에는 소스 해시를 귀속한다. 별도 Git checkout이 없는 실행의 Commit은 `missing`으로 기록한다. 신뢰된 checkout을 사용하는 detached Worktree 기능은 별도로 검증한다.
- Controller 중단 구간은 worker guard와 구조화된 종료 기록으로 구분한다. 종료를 확인한 시도만 예약을 정산하고, 미확인 시도에는 예약을 유지한다.
- Phase 5에 해당하는 실제 Provider와 GPU 연동, OS 격리, 실제 연구 데이터 및 모델을 사용한 학술 판정은 검증 범위 밖이다.


## 실행 결과

Linux와 Python 3.12.14에서 테스트 33개가 모두 통과했다. 별도 wheel을 오프라인으로 빌드·설치한 후 설치된 `research` 명령으로 두 모드의 승인·실행·보고 절차를 검증했다.

| 경로 | 기준선 MAE | 후보 MAE | 표시 |
|---|---:|---:|---|
| Mock | 3.0 | 0.5 | 모의 |
| CPU Fixture | 3.0 | 0.0 | CPU Fixture 실측 |
