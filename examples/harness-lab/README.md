# Autonomously repaired regression

작은 회귀 예제다. 원본 `train.py`의 후보 예측 경로에는 의도적으로 정의되지 않은 함수 호출이 있다. Mock Coder는 파일을 읽고 실패 로그를 확인한 뒤, 학습 데이터에서 적합한 기울기를 사용하도록 수정한다. 테스트와 수정된 후보를 실제로 실행하고, 등록된 Ablation을 검증한다. 마지막으로 고정한 기준선과 후보를 독립 test에서 평가한다.

프로젝트 최상위에서 `research init --mode harness --topic "선형 회귀 후보 검증"`으로 생성한 ID에 대해 `research plan <id> --harness-config examples/harness-lab/registration.json`을 실행한다. 계획 버전 1을 승인하고 `research run <id>`, `research report <id>`를 실행한다.

예상 결과는 validation MAE 7.0 → 0.0과 final test MAE 11.0 → 0.0이다. 실제 Git 분리는 예제의 사본을 Git에 등록한 통합 테스트에서 검증한다.

