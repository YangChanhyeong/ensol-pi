"""Scoped interfaces for a future coding-agent adapter."""
import difflib
import hashlib
from dataclasses import dataclass
from pathlib import Path

from .files import decode
from .store import ResearchError


@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: dict


SCHEMAS = {
    "list_files": (),
    "read_file": ("path",),
    "search_code": ("query",),
    "apply_patch": ("path", "sha256", "old", "new"),
    "run_test": ("id",),
    "run_experiment": ("id",),
    "read_metrics": ("path",),
    "get_gpu_status": (),
}


class CodingTools:
    def __init__(self, root: Path, *, permitted_paths: tuple[str, ...], tests=(), experiments=(), gpus=()):
        self.root = root.resolve()
        self.permitted_paths = frozenset(permitted_paths)
        self.tests, self.experiments, self.gpus = frozenset(tests), frozenset(experiments), tuple(gpus)

    def read(self, value):
        if not isinstance(value, str) or value not in self.permitted_paths:
            raise ResearchError("file is outside the approved coding context")
        relative = Path(value)
        target = self.root / relative
        if (
            relative.is_absolute() or not relative.parts
            or any(part in (".", "..") or part.startswith(".") for part in relative.parts)
            or target.resolve() != target or not target.is_file()
        ):
            raise ResearchError("invalid coding context path")
        with target.open("rb") as stream:
            data = stream.read(65_537)
        if len(data) > 65_536:
            raise ResearchError("tool file exceeds 64 KiB")
        try:
            return data.decode("utf-8")
        except UnicodeError as exc:
            raise ResearchError("tool file is not UTF-8 text") from exc

    def handle(self, request: ToolRequest) -> dict:
        if request.name not in SCHEMAS or not isinstance(request.arguments, dict):
            raise ResearchError("unknown coding tool or invalid arguments")
        args = request.arguments
        if set(args) != set(SCHEMAS[request.name]):
            raise ResearchError("invalid tool arguments")
        if request.name == "list_files":
            return {"files": sorted(self.permitted_paths)[:100]}
        if request.name == "get_gpu_status":
            return {"registered": self.gpus}
        if request.name in ("run_test", "run_experiment"):
            ids = self.tests if request.name == "run_test" else self.experiments
            if not isinstance(args["id"], str) or args["id"] not in ids:
                raise ResearchError("unregistered test or experiment")
            return {"disposition": "controller_required", "tool": request.name, "id": args["id"]}
        if request.name == "search_code":
            query = args["query"]
            if not isinstance(query, str) or not 0 < len(query) <= 200 or "\n" in query:
                raise ResearchError("invalid literal search query")
            matches = []
            for name in sorted(self.permitted_paths)[:100]:
                for line, value in enumerate(self.read(name).splitlines(), 1):
                    if query in value:
                        matches.append({"path": name, "line": line, "text": value[:300]})
                        if len(matches) == 30:
                            return {"matches": matches}
            return {"matches": matches}
        content = self.read(args["path"])
        if request.name == "read_file":
            return {"content": content}
        if request.name == "read_metrics":
            if not args["path"].endswith(".json"):
                raise ResearchError("metrics require an approved JSON file")
            result = decode(content)
            if not isinstance(result, dict):
                raise ResearchError("metrics must be a JSON object")
            return {"metrics": result}
        if hashlib.sha256(content.encode()).hexdigest() != args["sha256"]:
            raise ResearchError("draft patch is based on a different file version")
        old, new = args["old"], args["new"]
        if not isinstance(old, str) or not old or not isinstance(new, str) or len(new) > 20_000:
            raise ResearchError("invalid patch text")
        if content.count(old) != 1:
            raise ResearchError("patch anchor must occur exactly once")
        proposed = content.replace(old, new, 1)
        name = args["path"]
        diff = "".join(difflib.unified_diff(
            content.splitlines(keepends=True), proposed.splitlines(keepends=True), f"a/{name}", f"b/{name}",
        ))
        return {"disposition": "review_only", "diff": diff}

