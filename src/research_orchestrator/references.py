from pathlib import Path
from urllib.parse import urlsplit

from .artifacts import read_file
from .files import atomic_write
from .registry import fingerprint
from .store import ResearchError


def import_source(project: Path, path: Path) -> dict:
    if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
        raise ResearchError("references must be supplied as local .md or .txt files")
    with path.open("rb") as stream:
        data = stream.read(1_048_577)
    if not 0 < len(data) <= 1_048_576 or not data.decode("utf-8").strip():
        raise ResearchError("reference must be nonempty UTF-8 text up to 1 MiB")
    sha = fingerprint(data)
    stored = f"references/{sha}.txt"
    destination = project / stored
    if destination.parent.resolve() != destination.parent or destination.is_symlink():
        raise ResearchError("reference storage escapes the project")
    if not destination.exists():
        atomic_write(destination, data)
    return {"id": sha, "title": path.name, "sha256": sha, "path": stored,
            "location": "entire imported file", "status": "imported_unreviewed"}


def unverified_url(url: str) -> dict:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
        raise ResearchError("reference URL must use public HTTP(S) syntax without credentials")
    if len(url) > 2_000 or any(ord(character) < 32 for character in url):
        raise ResearchError("invalid reference URL")
    return {"id": fingerprint(url.encode()), "title": url, "url": url, "status": "unverified"}


def verify_sources(project: Path, sources: list[dict]) -> None:
    for source in sources:
        if "path" in source:
            root = project / "references"
            data = read_file(root, Path(source["path"]).name, 1_048_576)
            if fingerprint(data) != source["sha256"]:
                raise ResearchError("imported reference changed; create a new plan")

