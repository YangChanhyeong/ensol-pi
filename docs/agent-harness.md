# Agent Harness 아키텍처

`harness` 모드는 기존 Controller, SQLite, Scheduler, DAG, 승인과 Provider 계약을 사용한다. `mock`, `cpu_fixture`, `local_llm` 모드의 실행 경로는 유지된다. SQLite 버전 4는 Tool 원장, 대상별 중단 요청, 최종 방법 고정 기록을 추가한다.

## 연구 흐름

1. 사용자가 프로젝트 경로, 데이터, 등록 명령, 실험과 자원 예산을 지정한다. Git 프로젝트는 로컬 복제본의 detached Worktree에서 고정 Commit을 가져온다. Controller는 선택된 파일과 데이터의 해시를 계획에 묶는다.
2. Planner는 등록된 실험 ID에 가설을 연결한다. 사용자가 해당 계획 버전과 해시를 승인하면 별도 원본 스냅샷으로 기준선을 실행한다.
3. Coder는 한 번에 하나의 구조화 행동을 제안한다. Controller는 권한을 검사하고 Tool 관찰을 SQLite와 프로젝트의 JSON 로그에 남긴다. 파일 패치는 SHA-256 전제와 고유한 일치 구간을 요구한다. 패치마다 코드 스냅샷을 만든다.
4. Test와 실험은 별도 DAG 작업으로 예약된다. 작업의 실패 상태, stderr, 종료 코드를 Coder가 읽고 패치·테스트·재실행할 수 있다. 동일하게 실패하는 설정은 재시도 한도가 적용된다. 승인한 병렬 슬롯이 둘 이상이면 백그라운드 실행과 후속 상태·중단 요청을 함께 처리한다.
5. Reviewer는 검증된 테스트 및 후보 결과를 확인한다. Evaluator는 validation 측정에서 등록된 후속 ID를 선택하거나, 등록 범위의 Coder 재작업을 요청한다. 승인 밖의 가설 연결이나 실험은 재승인 상태로 이동한다.
6. Controller는 validation 측정과 승인된 가설 목록으로 기준선·후보의 코드 해시와 실험 설정을 고정한다. 이후 final test를 한 단계로 실행하고 Reporter에게만 최종 측정값을 제공한다.

실험 작업은 분할별 특성과 학습 데이터만 받는다. 평가 정답은 Controller의 독립 평가 코드에 남는다. 생성 코드는 예측값을 출력하고, Controller가 출력 형식과 행 수를 확인한 뒤 고정 평가기로 MAE·RMSE 또는 정확도·F1을 계산한다. 가설별 `validation_verdict`, `final_test_verdict`, `generalization_status`가 보고서에 별도로 기록된다.

## 실행과 복구

- 실행 시도에는 독립 코드 선택, config, 예측, 지표, stdout, stderr, 종료 코드, 선택적 checkpoint와 manifest가 남는다.
- Supervisor는 sandbox 바깥에 시도 핸들과 완료 영수증을 저장한다. 생성 코드는 이 디렉터리를 마운트받지 않는다.
- Controller 재시작 시 활성 Supervisor와 완료 영수증을 확인한다. Docker 컨테이너의 정리를 확인할 수 없으면 자원 예약을 유지한다. `stop` 및 `resume`은 기존 승인·재시도 예산을 사용한다.
- 편집 결과는 사본 Worktree와 해시 스냅샷에 남는다. 이전 실험을 수정하지 않으며, 실패 시 승인된 파일에 역패치를 적용하거나 저장된 스냅샷에 근거해 수정할 수 있다.

