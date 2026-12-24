import hashlib
import sys
from pathlib import Path

from .files import canonical


FIXTURE = Path(__file__).with_name("fixture_worker.py").resolve()
DATASET = {"id": "builtin-linear-v1", "x": [0, 1, 2, 3], "y": [0, 2, 4, 6], "split": "fixture-v1"}


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot(mode: str, roles: dict) -> dict:
    result = {"providers": {role: value for role, value in roles.items() if role != "coder"},
              "dataset": fingerprint(canonical(DATASET))}
    if mode == "cpu_fixture":
        result.update(
            fixture_id=DATASET["id"], worker_sha256=fingerprint(FIXTURE.read_bytes()),
            interpreter=str(Path(sys.executable).resolve()), python_version=list(sys.version_info[:3]),
        )
    return result

