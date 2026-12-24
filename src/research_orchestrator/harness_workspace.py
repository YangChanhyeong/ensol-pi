"""Approved source snapshots and detached checkouts for the research harness."""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from uuid import uuid4

from .files import atomic_write, canonical, write_json
from .registry import fingerprint
from .store import ResearchError


MAX_SOURCE = 1024 * 1024


def relative(value):
    if not isinstance(value, str) or not value or len(value) > 210 or "\x00" in value or "\\" in value:
        raise ResearchError("invalid path")
    candidate = PurePosixPath(value)
    if (candidate.is_absolute() or str(candidate) != value
            or any(part.startswith(".") or part == "node_modules" for part in candidate.parts)):
        raise ResearchError("path is outside the approved source set")
    return value


def regular(root: Path, name: str) -> Path:
    path = root / relative(name)
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ResearchError("approved file must be regular and within its snapshot")
    return path


def read_source(root, name):
    with regular(root, name).open("rb") as source:
        data = source.read(MAX_SOURCE + 1)
    if len(data) > MAX_SOURCE:
        raise ResearchError("source file exceeds the registered size limit")
    return data


def digest_tree(path: Path, paths) -> str:
    return fingerprint(canonical({name: fingerprint(read_source(path, name)) for name in paths}))


def git(argv):
    env = {"PATH": os.defpath + ":/usr/local/bin", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0",
           "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": "/dev/null"}
    try:
        return subprocess.run(["git", *argv], env=env, text=True, capture_output=True, timeout=20,
                              check=True).stdout.strip()
    except (subprocess.SubprocessError, OSError) as exc:
        raise ResearchError("unable to prepare the local Git worktree") from exc


def stage(project: Path, source: Path, paths):
    if not source.is_dir():
        raise ResearchError("source directory does not exist")
    source = source.resolve()
    target = project / "harness" / uuid4().hex
    if target.parent.resolve() != target.parent:
        raise ResearchError("harness workspace escaped project")
    target.mkdir(parents=True, mode=0o700)
    checked = target / "workspace"
    commit = None
    if (source / ".git").exists():
        if git(["-C", str(source), "rev-parse", "--show-toplevel"]) != str(source):
            raise ResearchError("register the Git project root")
        commit = git(["-C", str(source), "rev-parse", "--verify", "HEAD"])
        repo = target / "git-copy"
        git(["clone", "--local", "--no-hardlinks", "--no-checkout", "--no-tags", "--", str(source), str(repo)])
        git(["-C", str(repo), "worktree", "add", "--detach", "--", str(checked), commit])
        origin = checked
    else:
        origin = source
        checked.mkdir()
    baseline = target / "baseline"
    baseline.mkdir()
    for name in paths:
        content = read_source(origin, name)
        atomic_write(baseline / name, content)
        if origin != checked:
            atomic_write(checked / name, content)
    return target, commit, digest_tree(baseline, paths)


def root_for(store, plan):
    path = store.project_path(plan.project_id) / "harness" / plan.document["harness"]["workspace_id"]
    if path.resolve() != path or not path.is_dir():
        raise ResearchError("harness workspace is missing or redirected")
    return path


def snapshot_root(store, plan, digest):
    root = root_for(store, plan)
    settings = plan.document["harness"]
    if digest == settings["baseline_sha"]:
        path = root / "baseline"
    else:
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ResearchError("invalid code digest")
        path = root / "revisions" / digest
    if digest_tree(path, settings["files"]) != digest:
        raise ResearchError("code snapshot content changed")
    return path


def edit(store, plan, digest, args):
    settings = plan.document["harness"]
    name = relative(args["path"])
    if name not in settings["editable"]:
        raise ResearchError("file is not approved for editing")
    original = snapshot_root(store, plan, digest)
    data = read_source(original, name)
    if fingerprint(data) != args["sha256"]:
        raise ResearchError("patch precondition failed")
    text = data.decode("utf-8")
    old, new = args["old"], args["new"]
    if not old or text.count(old) != 1:
        raise ResearchError("patch anchor must occur exactly once")
    updated = text.replace(old, new, 1).encode()
    if len(updated) > MAX_SOURCE or updated == data:
        raise ResearchError("patch is empty or exceeds the size limit")
    all_files = {
        path: (updated if path == name else read_source(original, path)) for path in settings["files"]
    }
    revised = fingerprint(canonical({path: fingerprint(contents) for path, contents in all_files.items()}))
    root = root_for(store, plan)
    if revised != settings["baseline_sha"]:
        destination = root / "revisions" / revised
        for path, content in all_files.items():
            atomic_write(destination / path, content)
    snapshot_root(store, plan, revised)
    # This checkout is an inspection copy. Execution consumes only verified revisions.
    for path, contents in all_files.items():
        if path in settings["editable"]:
            atomic_write(root / "workspace" / path, contents)
    return {"revision": revised, "path": name, "sha256": fingerprint(updated)}


def copy_weights(source: Path, root: Path):
    if source.is_symlink() or not source.is_file():
        raise ResearchError("weights must be an explicitly supplied regular file")
    target = root / "weights"
    with source.open("rb") as incoming, target.open("xb") as output:
        shutil.copyfileobj(incoming, output)
    return file_digest(target)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

