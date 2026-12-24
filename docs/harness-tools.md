# Harness 도구와 실행 환경

## 설정과 승인

[예제 등록 파일](../examples/harness-lab/registration.json)은 일반 디렉터리에서 바로 실행할 수 있다. Git 프로젝트는 프로젝트 루트를 `source`에 지정하면 승인 시점의 Commit을 사용한다. 경로는 등록 파일에 상대적이다. Git의 미커밋 변경은 승인 스냅샷에 포함되지 않는다.

| 등록 항목 | 의미 |
|---|---|
| `source`, `files`, `editable` | 로컬 프로젝트와 노출할 파일, 편집할 파일을 지정한다. 숨은 경로와 심볼릭 링크는 배제한다. |
| `dataset`, `weights` | `train`·`validation`·`test`가 있는 숫자형 JSON. 선택적 단일 가중치 파일은 해시를 확인한 뒤 읽기 전용으로 제공한다. |
| `commands` | 이름별 test/experiment 구분, 고정 `argv` 배열, timeout, 선택적 GPU 개수와 checkpoint 파일 이름. |
| `experiments` | 등록 명령을 가리키는 baseline·candidate·followup ID와 고정 JSON 파라미터. Ablation과 Hyperparameter 후보는 별도 ID로 등록한다. |
| `budget` | Agent step과 시간, 프로젝트 호출·토큰·시간·실험 수, 동시 실행 수, 재시도와 후속 라운드 한도. |

Command는 `/code`, `/input`, `/output`을 사용한다. 입력에는 `train.json`, `features.json`, `config.json`과 선택적 `weights`가 있다. `features.json`에는 현재 평가 분할의 특성 배열이 들어 있다. 학습 행에는 `x`와 `y`가 있다.

실험의 기본 출력은 `/output/predictions.json`의 `{"predictions":[...]}`이다. 명령의 `predictions` 설정에 `path`와 `format`으로 `json_object`, `json_array`, `csv`를 지정할 수 있다. CSV는 `column`도 지정한다. 모델 예측은 등록된 분할과 동일한 행 순서로 작성한다. Controller가 최종 지표를 계산한다.

## Tool 계약

| Tool | 입력 | 동작 |
|---|---|---|
| `list_files` | 없음 | 등록 파일과 현재 코드 해시 |
| `search_code` | `query` | 등록 파일 안의 리터럴 검색 |
| `read_file` | `path` | UTF-8 발췌문 및 전체 파일 해시 |
| `apply_patch` | `path`, `sha256`, `old`, `new` | 승인된 파일의 유일한 일치 부분을 수정하고 스냅샷 보관 |
| `git_diff` | 없음 | 승인 기준선과 현재 코드의 구조화된 diff |
| `run_test`, `run_experiment` | `id`, 선택적 `background` | 등록 ID를 DAG에 제출하고 상태 또는 검증된 결과 반환 |
| `get_process_status` | `id` | 프로젝트 작업 상태, 시도 종료 코드, 검증된 지표 |
| `read_log` | `id`, `stream` | stdout 또는 stderr의 제한된 마지막 부분 |
| `stop_process` | `id` | 같은 계획의 탐색 작업만 중단 |
| `read_metrics` | `id` | 같은 계획에서 해시를 검증한 탐색 결과 |

오류는 `ok=false`와 오류 코드·메시지로 반환한다. 승인되지 않은 argv, 경로와 실험 ID는 실행되지 않는다. 백그라운드 작업과 Coder의 병행 호출에는 동시 실행 슬롯이 둘 이상 필요하다.

## 격리 실행

- **Bubblewrap CPU**는 Linux의 사용자·PID·네트워크 네임스페이스를 사용하고, 시스템 Python과 라이브러리, 승인된 코드와 데이터만 읽을 수 있게 마운트한다. 출력 디렉터리와 임시 영역만 쓰기가 가능하다. 자식 프로세스는 OS 자원 제한과 Controller timeout을 적용받는다. 환경에서 사용자·네트워크 네임스페이스가 막혀 있으면 실행할 수 없다.
- **Docker**는 로컬에 이미 있는 `sha256:…` 이미지 ID를 승인한다. `--pull never`, `--network none`, 읽기 전용 루트, 권한 제거, 비루트 사용자, 메모리·CPU·PID 상한과 제한된 마운트를 사용한다. 등록된 사전 빌드 이미지에 의존성을 포함한다. 호스트 자격 증명이나 Docker 소켓을 컨테이너에 마운트하지 않는다.
- **GPU**는 Docker의 승인된 `gpu_ids`에 lease를 예약한다. `gpu_mode=mock`은 장치 예약을 CPU에서 시험하고 보고서에 모의 장치로 표시한다. `gpu_mode=device`는 GPU 런타임과 실제 장치가 설치된 환경이 필요하다.
- Sandbox를 시작할 수 없으면 작업이 실패한다. 승인 명령을 호스트에서 직접 실행하는 경로는 제공하지 않는다. Bubblewrap은 시스템 Python을 사용하는 CPU 환경용이며, Docker에서 사용할 수 있는 CPU cgroup 제한과 배포 환경별 디스크 quota는 운영 설정으로 확인한다.

현재 등록은 명시적으로 선택한 기존 파일의 텍스트 패치와 수치형 데이터셋을 지원한다. Tool 출력과 stdout/stderr 관찰은 크기가 제한되며, 큰 로그는 원래 길이와 제한된 내용을 보관한다.

