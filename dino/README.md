# Dino Pi

[Pi](https://github.com/earendil-works/pi) 1.11 코딩 에이전트 SDK를 바탕으로 만든 사내 폐쇄망용 도구입니다. 이미 켜 둔 로컬 vLLM(`Qwen3.8-27B`)에 연결하고, DinoMIL 원본은 건드리지 않은 채 사본을 읽고 고칩니다.

이전 `qwen-offline-kit`보다 이 도구를 쓰세요. 연속 대화, 파일 목록·검색, Pi의 읽기·편집·새 파일 도구, 검사 실패 후 재수정, 세션 저장이 됩니다. vLLM에 `--enable-auto-tool-choice` 를 켜지 않아도 됩니다. 모델은 JSON 한 개만 반환하고, Pi가 도구를 검증·실행합니다.

## 받을 파일

GitHub의 **Code → Download ZIP** 은 소스만 들어 있습니다. `node_modules` 와 Linux용 Node가 없어서 회사 서버에서 `npm install` 이 필요합니다.

의존성까지 포함한 파일은 릴리스입니다.

- https://github.com/YangChanhyeong/ensol-pi/releases/tag/offline-linux-x64
- `dino-pi-linux-x64.zip`
- `dino-pi-linux-x64.zip.sha256`

휴대폰에서는 이 릴리스 ZIP을 받은 뒤, USB나 파일 전송으로 회사 PC에 옮기면 됩니다. 휴대폰에서 `npm install` 을 할 필요는 없습니다.

## 서버에서 시작

`dino-pi-linux-x64.zip` 과 `.sha256` 을 `/home/chanhyeong_y` 로 옮깁니다. 기존 orchestrator 폴더는 그대로 둡니다. 일반 사용자로 실행합니다.

```bash
cd /home/chanhyeong_y
sha256sum -c dino-pi-linux-x64.zip.sha256 &&
  test ! -e dino-pi &&
  python3 -m zipfile -e dino-pi-linux-x64.zip .
cd /home/chanhyeong_y/dino-pi
sha256sum --quiet -c SHA256SUMS
bash start.sh doctor
bash start.sh smoke
bash start.sh --demo
```

`doctor` 는 동봉 Node, 시스템 Python, Git, Bubblewrap, 스레드 한도를 확인합니다. `smoke` 는 기존과 같이 `http://127.0.0.1:8000/v1` 의 `Qwen3.8-27B` 에 한 번 요청합니다. 설정이 다르면 `--config /절대경로/vllm.json` 을 붙입니다.

`--demo` 는 예제 `metrics.py` 의 정확도 계산 오류를 실제 모델이 고치고 `checks.py` 를 통과해야 패치를 남깁니다.

## DinoMIL

```bash
cd /home/chanhyeong_y/dino-pi
bash start.sh files
bash start.sh --review --root /home/chanhyeong_y/IRS.RES2VAI/model/DinoMIL
```

대화가 시작되면 예를 들어 이렇게 묻습니다.

```text
모델 정의 파일을 찾아서 입력부터 출력까지 shape 흐름을 설명해. 확인한 사실과 추정을 구분해.
```

수정하려면 `--review` 없이 실행합니다.

```bash
bash start.sh --root /home/chanhyeong_y/IRS.RES2VAI/model/DinoMIL --test checks.py
```

`--only 상대경로` 를 반복하면 그 파일만 읽습니다. `--test` 는 읽기 전용 `.py` 검사이고 pytest 자동 탐색이 아닙니다. 기본 검사는 바뀐 Python 문법입니다.

대화 명령:

| 명령 | 하는 일 |
|---|---|
| `/files` | 이번 세션이 읽는 파일 |
| `/diff` | 사본 변경 |
| `/check` | Bubblewrap 안에서 검사 |
| `/undo` | 마지막 파일 변경 취소 |
| `/export` | `changes.patch` 작성. 원본은 그대로 |
| `/quit` | 종료 |

세션은 `~/dino-pi-runs/session-…/` 에 저장됩니다. 이어서 쓰려면 `bash start.sh --resume 세션경로` 입니다.

```bash
git -C /home/chanhyeong_y/IRS.RES2VAI/model/DinoMIL apply --check ~/dino-pi-runs/session-…/changes.patch
```

패치를 원본에 적용하는 것은 사람이 검토한 뒤에만 합니다.

## 범위와 한계

- 읽는 파일은 UTF-8 `.py`·`.md` 입니다. `data`, `checkpoints`, 숨김 경로, 링크, 이름에 secret/token 등이 들어간 파일은 제외합니다.
- 검사 샌드박스는 시스템 Python과 표준 라이브러리만 씁니다. DinoMIL의 GPU 학습, torch, 병리 데이터 평가는 여기서 하지 않습니다.
- 선택한 파일 내용과 검사 로그 일부는 로컬 vLLM과 세션 폴더에 남습니다. 환자 정보나 비밀 파일은 넣지 마세요.
- 임의 셸, 원본 자동 반영, 외부망 호출은 없습니다.
- `Resource temporarily unavailable` 이면 `--nproc 4096` 을 붙입니다. Linux는 같은 사용자 스레드까지 셉니다.

## 포함물

ZIP에는 Node 24.24.0 Linux x64, Pi 1.11과 그 의존성, Python 브리지, Orchestrator의 루프백 HTTP·Bubblewrap 코드가 들어 있습니다. 회사 서버에 npm/pip 설치가 필요 없습니다. vLLM, CUDA, PyTorch, 모델 가중치, DinoMIL 소스는 서버에 이미 있는 것을 씁니다.

라이선스 목록은 `THIRD_PARTY_NOTICES.txt` 와 각 패키지 폴더에 있습니다. Pi는 MIT입니다.

## 개발 확인

```bash
node_modules/node-linux-x64/bin/node --test tests/*.test.mjs
```

모의 HTTP 서버로 수정·검사·패치 경로를 확인합니다. 실제 사내 Qwen 성능은 서버에서 `--demo` 로 확인해야 합니다.
