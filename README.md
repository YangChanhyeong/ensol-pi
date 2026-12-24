# Qwen 오프라인 코딩 키트

`research-orchestrator 0.3.0.post1+offline.1` · Linux / Python 3.11 이상

이미 기동한 로컬 vLLM에 연결한다. **DinoMIL 코드를 읽거나 수정안을 만들 때는 기존 연구 계획·데이터셋·5개 벤치마크가 필요 없다.** 코딩 모드는 원본에 쓰지 않는다. 선택한 파일을 읽고, 수정 사본을 검사한 뒤 사람이 검토할 패치를 남긴다. 기존 연구 모드와 벤치마크는 별도로 사용할 수 있다.

## 1. 회사 서버에서 시작

아래 두 파일을 `/home/chanhyeong_y`로 복사한다. 동일 이름의 폴더가 이미 있으면 새 위치를 사용한다. 기존 `/home/chanhyeong_y/orchestrator`와 가상환경은 그대로 둔다. 일반 사용자로 실행한다.

```bash
cd /home/chanhyeong_y
sha256sum -c qwen-offline-kit.zip.sha256 &&
  test ! -e qwen-offline-kit &&
  python3 -m zipfile -e qwen-offline-kit.zip .
cd /home/chanhyeong_y/qwen-offline-kit
sha256sum --quiet -c SHA256SUMS
python3 -I -S -B kit.py doctor
```

체크섬이 맞지 않으면 중단한다. `doctor`는 Python, Git, 대상 경로와 같은 UID의 스레드 수를 표시한 다음 실제 Bubblewrap 안에서 시스템 Python을 실행한다. 모델에 접속하지 않는다. 경로가 없어도 격리 점검은 가능하다. `-I -S -B`는 기존 설치본·`PYTHONPATH`·사이트 패키지를 사용하지 않고 바이트코드 캐시도 남기지 않는다.

```bash
# 기존에 smoke가 통과했던 vLLM HTTP 서버를 그대로 사용
python3 -I -S -B kit.py smoke
python3 -I -S -B kit.py demo
python3 -I -S -B kit.py files
```

- `smoke`: 기본 `examples/vllm.json`은 `http://127.0.0.1:8000/v1`, 모델 ID `Qwen3.8-27B`, thinking 끔이다. 서버가 `/data/qwen3.8-27B`에서 가중치를 읽더라도 요청에는 **서버가 제공하는 모델 ID**를 넣는다. 기존 설정이 다르면 `smoke`, `demo`, `review`, `edit`에 동일하게 `--provider-config /절대경로/설정.json`을 붙인다. API 키는 값 대신 `api_key_env`에 환경 변수 이름만 둔다.
- `demo`: 실제 로컬 모델이 `examples/code-demo`의 평균 계산 오류를 고치고 격리된 `checks.py` 검사를 통과해야 패치가 생긴다. `smoke` 성공은 코딩 성공을 보장하지 않는다.
- `files`: 기본 대상 `/home/chanhyeong_y/IRS.RES2VAI/model/DinoMIL`의 선택 가능한 파일 이름을 로컬에 표시한다. 모델 요청은 없다. 다른 프로젝트는 `--root /절대경로`로 지정한다.

## 2. DinoMIL에서 먼저 읽기 전용 리뷰

실제 디렉터리 구조를 가정하지 않는다. `files` 출력에서 원하는 `.py`의 **상대경로**를 하나 입력한다.

```bash
cd /home/chanhyeong_y/qwen-offline-kit
python3 -I -S -B kit.py files
read -r -p '리뷰할 상대경로: ' FILE
python3 -I -S -B kit.py review --read "$FILE" \
  --task '입력 텐서부터 출력까지 shape 흐름을 추적해. 코드에서 확인한 사실과 추정을 구분하고 오류 후보에 파일과 줄 번호를 붙여줘.'
```

`--read`를 반복하면 연관 파일을 함께 볼 수 있다. 모델은 지정한 파일 안에서만 문자열을 검색하고 구간을 읽는다. `review`에서는 프로젝트 코드를 실행할 수 없다. 결과 디렉터리의 `summary.md`를 확인한다.

## 3. 수정안 생성 및 확인

```bash
read -r -p '수정할 .py 상대경로: ' FILE
read -r -p '원하는 구체적인 변경: ' TASK
python3 -I -S -B kit.py edit --edit "$FILE" --task "$TASK" --steps 18
```

- `--edit`는 수정 허용 파일, `--read`는 참조 전용이다. 여러 번 지정할 수 있다. UTF-8 `.py`·`.md` 일반 파일 최대 32개, 각 1 MiB 이하. 숨김 경로, 링크, 공백이 있는 경로는 제외한다. 모델은 읽은 버전에서 한 번만 일치하는 문자열을 교체할 수 있다. 재편집 전에 다시 읽어야 한다.
- `edit`의 기본 검사는 선택한 Python 파일의 **문법 검사**다. `--test 상대경로.py`를 추가하면 지정한 읽기 전용 스크립트도 실행한다. 이는 pytest 자동 탐색이 아니다. 필요한 모듈도 `--read`로 선택한다. 검사 시 `/code`에서 시스템 Python(`-I -S -B`)과 표준 라이브러리만 사용한다. 네트워크·호스트 가상환경·GPU·데이터·가중치는 연결하지 않는다. 검사 한 번당 벽시계 15초, 프로세스당 주소 공간 512 MiB다. 임의 셸 명령 도구는 없다.
- **DinoMIL의 실제 GPU 학습, torch 의존 테스트, 병리 데이터 전처리·성능 측정은 이 검사에 포함되지 않는다.** 패치를 검토하고 별도 실험 사본과 원래 학습 환경에서 확인해야 한다. 검사를 통과해도 모델이 만든 코드의 정확성이나 안전성이 보장되지는 않는다.
- 출력은 `~/research-code-runs/{review,edit}-…/`에 매번 새로 생성한다. `--out`은 원본 밖으로 지정한다. `session.json`은 상태와 원본 해시, `step-*.json`은 행동·응답·검사 로그, `summary.md`는 모델 요약이다. 최종 변경본 검사 성공과 원본 일치가 확인되면 `changes.patch`를 만든다. 기본 14단계(1~40) 안에 완료하지 못하면 종료 코드 1이다. 수정안은 자동 적용되지 않는다.

```bash
# edit 실행 직후 출력된 디렉터리의 절대경로를 입력한다. 두 명령 모두 원본을 변경하지 않는다.
read -r -p '결과 디렉터리: ' RUN
ROOT=/home/chanhyeong_y/IRS.RES2VAI/model/DinoMIL
git -C "$ROOT" apply --stat "$RUN/changes.patch"
git -C "$ROOT" apply --check "$RUN/changes.patch"
```

선택 파일의 내용과 검사 로그 일부는 로컬 vLLM에 전달되며 결과 폴더에도 남는다. 실제 내부 서버인지 확인하고 비밀값이나 환자 정보가 있는 파일은 선택하지 않는다. 터미널에 표시되는 모델의 제안은 실행 명령으로 간주하지 않는다.

## 4. 기존 연구 벤치마크 (선택)

`post1`의 수정 사항을 포함했다. 참조 문헌이 없으면 연구자 호출을 건너뛰고 계획을 작성한다. 문헌이 있으면 기존 인용 ID 검증을 유지한다. `prepare`는 계획 실패가 있으면 종료 코드 1과 `planning_errors`를 반환한다. `planned: 0`이면 실행할 수 없다. 일부만 성공한 경우에도 실패한 과제는 분모에서 빠지지 않는다.

```bash
cd /home/chanhyeong_y/qwen-offline-kit
SUITE="$HOME/qwen-bench-$(date +%s)"
python3 -I -S -B kit.py bench prepare "$SUITE" --mode vllm \
  --provider-config examples/vllm.json --case explore --command-timeout 12 --nproc 1024
# 준비 성공 후 approval-request.json의 plan_path별 계획, 명령·수정 범위·예산을 검토한다.
python3 -m json.tool "$SUITE/approval-request.json"
read -r -p '검토한 suite_digest: ' APPROVED
python3 -I -S -B kit.py bench run "$SUITE" --approve "$APPROVED"
```

처음에는 `explore` 한 건만 확인한다. 전체 다섯 과제는 **새 폴더**에서 `--case explore`를 빼고 실행한다. 모델 없이 실행 경로만 확인하려면 `--mode vllm --provider-config examples/vllm.json`을 `--mode mock`으로 대체한다. 결과는 `results.md`, `results.json`과 과제별 `status.json`에 남는다. 채점 기준은 [벤치마크 설명](docs/local-llm-benchmark.md), 기존 기능은 [v0.3 문서](README-v03.md)와 `python3 -I -S -B kit.py research --help`를 참고한다.

## 5. 장애 구분

| 현상 | 확인할 것 |
|---|---|
| `connection failed or was incomplete` | 모델 로드뿐 아니라 HTTP 서버가 준비됐는지 확인한다. `curl -fsS http://127.0.0.1:8000/v1/models`로 ID를 대조하고 `smoke`를 다시 실행한다. 서버에 인증이 필요하면 해당 서버의 인증 설정을 사용한다. |
| `Resource temporarily unavailable` | Linux의 `RLIMIT_NPROC`는 같은 실제 UID의 스레드까지 센다. 기존 128 대신 새 계획 기본은 1024다. 필요하면 `doctor`, `edit`, `demo`, `bench prepare`에서 `--nproc 4096`으로 확인한다. 범위 32~4096이며 더 엄격한 상속값·cgroup 제한은 그대로 적용된다. 기존 승인 계획은 기존 한도를 유지한다. |
| `Permission denied`, `uid_map` | 일반 사용자로 `doctor`가 통과해야 격리 실행이 가능하다. 실패하면 호스트의 사용자 네임스페이스 및 Bubblewrap 설정을 관리자와 확인한다. 자동으로 비격리 실행하지 않는다. |
| `unattributed source` | 기존 설치본 대신 이 폴더에서 `kit.py`를 쓰고 새 벤치마크 폴더로 준비한다. 문헌을 등록한 경우 실제 허용 ID를 확인한다. |
| `budget_exhausted` | 연구 모드는 같은 프로젝트 버전 간 사용량이 누적된다. 새 실험으로 분리하거나 예산과 로그를 검토한다. 코딩 모드는 마지막 `step-*.json`에서 모델 행동과 검사 오류를 확인한다. |

## 6. 오프라인 의존성 및 검증

키트 자체의 외부 Python 런타임 의존성은 **0개**다. 소스와 `wheelhouse/`의 설치용 wheel, 예제, 합성 과제, 테스트, 내부 체크섬을 동봉했다. `kit.py`에는 pip도 필요 없다. 설치형 CLI가 필요할 때만 **별도 가상환경**에서 다음을 사용한다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check --no-index --no-deps wheelhouse/*.whl
.venv/bin/research-code files
```

Python 3.11+와 SQLite 모듈, `/usr/bin/python3`, Bubblewrap, Git, 기존 vLLM 서비스는 서버의 것을 사용한다. Python·OS 패키지, GPU 드라이버, CUDA, PyTorch, vLLM, 모델 가중치, DinoMIL 소스·학습 데이터는 ZIP에 없다. 새 GPU 서버 전체를 구축하는 번들이 아니다.

```bash
# 실제 모델 없이 로컬 HTTP 모의 응답으로 코딩 루프와 패치 검증
PYTHONPATH=src python3 -S -B -m unittest discover -s tests -p 'test_offline_coding.py' -v
# 전체 테스트
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

개발용 Git 체크아웃에서만 `python3 tools/bundle.py`로 HEAD의 배포본을 다시 만들 수 있다. 빌드 머신에는 pip, setuptools, wheel이 필요하다.

## 참고한 공개 프로젝트

- [Aider](https://github.com/Aider-AI/aider) · [OpenAI 호환 로컬 API 설정](https://aider.chat/docs/llms/openai-compat.html): 저장소에서 파일을 골라 모델과 편집하기에 적합하다.
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) · [로컬 모델 안내](https://github.com/SWE-agent/mini-swe-agent/blob/main/docs/models/local_models.md): 모델의 행동과 실행 결과를 번갈아 전달하는 간단한 에이전트 구조다.
- [OpenHands](https://github.com/OpenHands/OpenHands): CLI나 웹 UI와 별도 실행 환경이 필요한 경우 비교할 수 있다.

이 키트는 위 프레임워크를 재배포하지 않는다. 외부망이 없는 기존 서버에서 별도 의존성 설치 없이 쓰도록 제공된 Orchestrator의 vLLM 클라이언트, 파일 검증, Bubblewrap 실행 코드를 재사용했다.
