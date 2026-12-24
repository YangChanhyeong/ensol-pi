# Local LLM smoke test

같은 Linux 서버에서 vLLM을 loopback HTTP로 구동하고 [설정 예시](../examples/vllm.json)의 `base_url`과 `model_name`을 서버에 맞춘다. 예시 모델 이름은 Qwen3.8-27B다. 인증이 필요하면 `api_key_env`에 환경 변수 이름만 지정한다.

```bash
research llm-smoke --provider-config examples/vllm.json
```

소스 실행 환경에서는 다음과 같이 실행한다.

```bash
PYTHONPATH=src python3 -m research_orchestrator llm-smoke --provider-config examples/vllm.json
```

명령은 고정된 합성 Context와 요청 한 건을 사용한다. 성공하면 `structured_output_valid`, 구성된 모델 이름, `json_mode_requested`, 서버가 반환한 토큰 사용량을 JSON으로 출력한다. 실제 연구 파일이나 프로젝트 상태는 사용하지 않는다. 서버의 `response_format`, `truncate_prompt_tokens`, `max_tokens` 지원 여부를 함께 확인할 수 있다.

- 연결과 인증 실패는 표준 오류와 종료 코드 2에 표시된다.
- JSON 파싱 실패와 올바른 JSON의 스키마 오류는 서로 다른 원인으로 기록된다.
- `endpoint_kind=test_server`를 지정한 Mock HTTP 서버는 출력과 보고서에 검증용 엔드포인트로 표시된다.
- 요청에 표시된 모델 이름은 vLLM이 제공하는 이름이다. 실제 배포 모델과 템플릿은 서버 구성을 확인한다.

v0.2.1 개발 검증은 loopback Mock HTTP로 수행했다. 실제 Qwen 서버에서 위 명령을 실행한 결과는 이번 배포 검증에 포함되지 않는다.

