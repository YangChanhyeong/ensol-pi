import re
import subprocess
from pathlib import Path

from .store import ResearchError


def prepare(source: Path, project: Path, experiment_id: str, commit: str) -> Path:
    """Create a detached worktree for a trusted local checkout and pinned revision."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", experiment_id):
        raise ResearchError("invalid worktree name")
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ResearchError("worktree requires a full commit ID")
    root = project / "worktrees"
    target = root / experiment_id
    if root.resolve() != root or target.exists() or target.is_symlink():
        raise ResearchError("worktree destination is invalid or already exists")
    try:
        subprocess.run(
            ["git", "-C", str(source.resolve()), "-c", "core.hooksPath=/dev/null",
             "worktree", "add", "--detach", "--", str(target), commit],
            env={"PATH": "/usr/bin:/bin:/usr/local/bin", "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0"},
            check=True, capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ResearchError("failed to create trusted detached worktree") from exc
    return target

