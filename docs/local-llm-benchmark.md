# v0.3 Local LLM Benchmark

v0.3 wheel을 설치한 Linux 서버에서 실행한다. 기존 v0.3 Harness, SQLite, Tool 권한과 격리 정책을 사용한다. 준비된 다섯 과제에는 작은 합성 숫자 데이터와 Python 코드만 들어 있다. 추가 패키지나 외부 인터넷은 필요 없다.

## 사내 실행

이미 성공한 `llm-smoke`에서 사용한 JSON 파일을 그대로 지정한다. 키가 필요한 설정은 기존 환경 변수 방식으로 제공한다. 벤치마크 폴더를 v0.3 소스 옆에 풀거나, v0.3 wheel을 설치한 Python 환경에서 실행한다.

```bash
python3 benchmarks/run.py prepare ./benchmark-qwen-01 \
  --mode vllm --provider-config /path/to/smoke-provider.json
```

`prepare`는 각 과제의 별도 프로젝트, SQLite, 소스 사본과 승인 대기 계획을 만든다. 계획 시간과 계획 수립에 쓴 모델 호출도 기록한다. 생성된 `benchmark-qwen-01/approval-request.json`에 적힌 계획 경로에서 명령, 데이터, 수정 범위, 예산을 검토한다. 검토한 배치 해시를 다음 명령에 전달하면 Harness가 과제별 정확한 계획 해시로 승인한 뒤 실행한다.

```bash
APPROVED_DIGEST=replace_with_reviewed_suite_digest
python3 benchmarks/run.py run ./benchmark-qwen-01 --approve "$APPROVED_DIGEST"
```

결과는 `results.json`과 `results.md`에 있다. 과제별 `status.json`, 프로젝트 SQLite, Tool 관찰과 실행 로그, 검증 지표 및 연구 보고서는 과제 폴더에 남는다. 완료한 과제는 실행 중에도 결과에 추가된다. 종료 코드는 전체 통과 시 0, 하나 이상 실패 시 1, 인수·승인·실행 디렉터리 오류 시 2다. 동일 디렉터리에 새 실행을 덮어쓰지 않는다. 다음 반복에는 새 디렉터리를 사용한다.

- Mock 기준선은 준비 명령에서 `--mode mock`을 지정한다. Mock은 정해진 행동을 제안하고 CPU 실험과 채점은 격리 안에서 실제로 진행한다.
- Docker는 `prepare`에 `--backend docker --docker-image sha256:...`를 붙인다. 승인한 기존 로컬 Python 이미지 ID를 사용한다. 기본 실행 명령 timeout은 Bubblewrap 3초, Docker 12초다. 시작과 정리를 포함한 설정은 `--command-timeout`으로 조정한다.
- `--case explore`처럼 대상을 줄일 수 있다. `--budgets budgets.json`은 과제별 상한을 덮어쓴다. 예를 들어 `{"repair":{"steps":18,"calls":30,"seconds":900,"agent_seconds":600,"input_tokens":300000,"output_tokens":40000,"retry_limit":1}}`을 쓸 수 있다. 계획 수립 별도 한도와 형식 재시도는 기존 Provider 정책을 적용한다.
- 결과의 `provider_type`은 `mock`, `mock_http`, `vllm`을 구분한다. 테스트 서버용 설정에는 기존 v0.3 키 `endpoint_kind=test_server`를 사용한다. 모델 이름은 등록 설정의 값을 표시하고 서버의 실제 모델 신원을 추정하지 않는다.

## 과제와 등급 기준

| 과제 | 증거 |
|---|---|
| explore | 검색과 세 소스 파일 읽기, 파일 역할의 정답 매핑, 원본 코드 유지, 검증된 측정 |
| repair | 실패한 후보의 실제 실행, 동일 후보의 수정 후 성공, 같은 코드 해시의 테스트, validation·final test 지표 |
| algorithm | 이상치가 있는 학습 데이터에서 변경 전·후 같은 후보의 실측 개선, 고정 테스트와 독립 평가 |
| compare | 기준선과 세 후보의 validation MAE 순위, 미리 정한 최선 후보의 독립 평가 |
| followup | Evaluator가 제출한 등록 후속 실험의 실제 측정, 고정된 최종 후보와 측정 결과에 일치하는 Reporter의 구조화 요약 |

판정은 Harness가 해시를 확인한 산출물, 실행 시도, Tool 관찰을 사용한다. 각 과제는 그 과제의 조건을 모두 충족하고 연구 보고서가 완료돼야 통과한다. 코드 변경이 필요한 과제에만 Code Modification Success Rate를 적용한다. Error Recovery Rate는 실제로 실패한 validation 후보 시도 중 수정된 코드로 같은 후보를 다시 측정해 복구한 비율이다. 분모가 없으면 `null`로 기록한다.

Tool Call Success Rate는 관찰 기록이 있는 성공과 실패를 포함해 등록된 Tool 요청 전체를 분모에 둔다. 백그라운드 요청의 성공은 실제 완료를 확인한 뒤 집계한다. Research Completion Rate는 Harness 완료와 검증된 Reporter·독립 측정의 비율이다. Input/Output Token Usage는 Provider가 보고한 토큰만 합치며, 미보고 호출 수를 따로 보존한다. Execution Time은 승인 후 실행 단계의 벽시계 시간을 뜻하며 계획 시간은 별도다. Human Intervention Count는 배치 승인 1회, 기존 개별 승인, SQLite에 남은 중단·Reporter 재시도 요청을 센다. 기록 밖의 직접 파일 수정 등은 집계할 수 없다.

실패에 여러 진단 범주가 붙을 수 있다. `llm_reasoning_planning`, `tool_selection_json`, `code_modification_execution`, `harness_environment`, `budget_exceeded`, `research_analysis`는 관찰된 상태와 미충족 기준에 대한 분류다. 원인 상세는 각 과제의 상태와 로그를 확인한다.

합성 과제의 성공률을 일반적인 연구 능력 점수로 해석할 수 없다. v0.3.1을 결정할 때 같은 모델 설정과 예산에서 반복 실행하고, 원인별 실패 건수와 미보고 사용량을 함께 비교한다.

## 개발 테스트

`PYTHONPATH=src python3 -m unittest discover -s tests -p test_benchmark.py -v`는 기본적으로 Bubblewrap을 사용한다. `BENCHMARK_TEST_DOCKER_IMAGE`에 로컬 이미지 ID를 지정하면 같은 통합 테스트를 Docker에서 실행한다. vLLM 경로를 검증하는 테스트는 loopback Mock HTTP 서버만 사용한다.

