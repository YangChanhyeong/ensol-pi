# Local LLM 실행 가이드

Python 3.11 이상과 단일 Linux 서버가 필요하다. vLLM 서비스와 Controller는 같은 서버에 둔다. vLLM에서 제공하는 모델 이름을 구성 파일의 `model_name`에 입력한다. Qwen3.8-27B가 예제 기본값이다.

## 빠른 실행

소스 디렉터리에서 시작한다. `examples/mock.json`은 vLLM 없이 동일한 동적 계획·승인·실험·보고 흐름을 검증하는 설정이다.

```bash
export PYTHONPATH="$PWD/src"
export RESEARCH_HOME="$PWD/.research-v02"
PROJECT_ID=$(python3 -m research_orchestrator init \
  --topic "선형 회귀와 평균 예측의 MAE 비교" --mode local_llm \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
python3 -m research_orchestrator plan "$PROJECT_ID" \
  --provider-config examples/vllm.json \
  --reference examples/fixture_notes.md \
  --dataset examples/regression_dataset.json
python3 -m research_orchestrator approve "$PROJECT_ID" --plan-version 1
python3 -m research_orchestrator run "$PROJECT_ID"
python3 -m research_orchestrator status "$PROJECT_ID"
python3 -m research_orchestrator report "$PROJECT_ID"
```

패키지를 설치했다면 `python3 -m research_orchestrator` 대신 `research`를 사용한다. 계획의 JSON 출력에서 `missing`이 비어 있고 설정이 원하는 값인지 확인한다. `approve --plan-hash <digest>`로 검토한 해시까지 명시할 수 있다.

## 연결 설정

| 설정 | 동작 |
|---|---|
| `base_url` | loopback HTTP의 API prefix. 보통 `http://127.0.0.1:8000/v1` |
| `model_name` | vLLM이 노출한 모델 이름 |
| `api_key_env` | 선택 사항. Bearer 키가 들어 있는 환경 변수 이름. 실제 키 값은 환경에서만 읽는다. |
| `temperature`, `max_tokens` | 샘플링 온도와 각 요청의 출력 토큰 상한 |
| `max_prompt_tokens`, `format_retries` | 요청 입력 토큰 상한과 JSON·스키마 오류 재생성 횟수. 실행 재생성은 승인된 Task 재시도 한도도 적용한다. |
| `timeout` | 요청 전체 제한 시간(초). 별도로 승인된 작업·프로젝트 시간과 호출 횟수도 적용한다. |
| `enable_thinking` | 선택 사항. `chat_template_kwargs.enable_thinking`으로 전송한다. |
| `reasoning_effort` | 선택 사항. `low`, `medium`, `high`를 서버가 지원할 때 지정한다. |
| `json_mode` | 기본 `true`. 지원 서버에는 OpenAI 호환 JSON object 모드를 요청한다. 끄더라도 결과 JSON 검증은 유지된다. |
| `endpoint_kind` | 기본 `local_model`. Mock HTTP 응답을 받는 검증 환경은 `test_server`로 지정해 보고서에 표시한다. |

지원 옵션은 vLLM 버전과 모델 서버 설정에 따라 다르다. `reasoning_content`는 저장하지 않는다. 토큰과 오류는 `status`의 `model_calls`, `model_role_usage`, `runtime_token_charge`로 확인한다. 첫 `plan --provider-config`는 로컬 Researcher와 Planner 사용을 승인한다. 각 계획 수립은 두 역할의 최초 호출과 설정된 형식 재시도에 별도의 예산을 사용한다. `--max-input-tokens`, `--max-output-tokens`는 실행 전체의 토큰 한도를 지정한다.

## 데이터, 승인 및 재계획

- 데이터 행은 `{"x":[수치,...],"y":표적}` 형태다. `train`, `validation`, `test`를 제공하면 탐색은 validation으로 진행하고 최종 평가는 test에서 한 번의 단계로 수행한다. 기존 `train`과 `test`만 있는 입력은 호환 모드로 평가한다. 회귀는 MAE·RMSE와 평균·일변량 선형 회귀를, 이진 분류는 정확도·F1과 최빈값·최근접 중심 전략을 지원한다.
- 승인하는 계획에는 자료와 Worker 해시, 역할별 Provider, 실험 매트릭스, 지표 방향, 가설마다 필요한 비교 수와 판정 기준이 포함된다. 등록한 로컬 문헌의 발췌문만 모델에 전달한다. URL은 가져오지 않는다. 자료가 부족하면 승인 대기 가능한 계획 대신 보완 항목을 저장한다.
- 다음 명령은 나머지 입력과 연구 설계를 보존하면서 호출 한도만 수정한다. 새 계획은 다시 승인한다.

  ```bash
  python3 -m research_orchestrator plan "$PROJECT_ID" --max-calls 32
  ```

  과거의 승인·측정·실패를 바탕으로 모델에게 새 설계를 제안하게 하려면 `--regenerate`를 붙인다. 새 데이터나 문헌을 전달해도 설계를 다시 검토한다.
- 실행 때 모델은 검증·Ablation·방법 수정·실패 검토·종료·승인을 제안한다. 구체적인 후속 작업에는 승인 범위와 누적 예산을 다시 적용한다. 검증 반복은 재현 경로를 확인하되 동일 설정을 독립 비교 횟수로 추가하지 않는다.

## 범위와 사용상 한계

- 지원 실험은 등록된 숫자형 데이터와 패키지의 고정 CPU 전략이다. 데이터 제공자가 독립된 분할을 준비한다. 세 분할 구성에선 탐색 결과와 독립 test 결과를 보고서에서 따로 표시한다.
- Coder 초안은 JSON 산출물로 보관한다. 패치는 도구 인터페이스에서 해시를 확인해 검토용 diff를 반환한다. 등록된 테스트·실험 요청은 Controller에 위임할 요청으로 반환한다. 생성 코드의 실제 적용·실행과 격리는 v0.3 범위다.
- 연결 종료 시 Controller가 로컬 요청의 대기를 중단한다. 서버가 이미 시작한 생성을 중단하는지는 서버 구현에 달려 있다. 재시도는 승인 한도에 포함한다.
- 검증에는 실제 loopback Mock HTTP 서버를 사용했다. 실제 Qwen 서버와 실제 GPU, Cursor, Copilot, GPT 연동은 별도 환경에서 확인해야 한다.

