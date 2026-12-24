"""Build from committed files only. Run on the packaging machine, not the offline server."""
import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "qwen-offline-kit"


def checksum(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    target = out / (NAME + ".zip")
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / NAME
        archive = Path(scratch) / "source.zip"
        subprocess.run(["git", "archive", "--format=zip", "-o", archive, "HEAD"], cwd=ROOT, check=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(source)
            files = [source / name for name in z.namelist() if not name.endswith("/")]
        wheelhouse = source / "wheelhouse"
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-index", "--disable-pip-version",
                        "--no-deps", "--no-build-isolation", "--no-cache-dir", "-w", wheelhouse, "."],
                       cwd=source, check=True, env={**os.environ, "SOURCE_DATE_EPOCH": "1704067200"})
        wheel, = wheelhouse.glob("*.whl")
        with zipfile.ZipFile(wheel) as z:
            meta, = [name for name in z.namelist() if name.endswith(".dist-info/METADATA")]
            if b"Requires-Dist:" in z.read(meta):
                raise RuntimeError("Bundle the new runtime dependencies before distributing")
        files.append(wheel)
        sums = source / "SHA256SUMS"
        sums.write_text("".join(f"{checksum(f)}  {f.relative_to(source)}\n" for f in sorted(files)))
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for file in sorted([*files, sums]):
                info = zipfile.ZipInfo(f"{NAME}/{file.relative_to(source)}")
                z.writestr(info, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    digest = f"{checksum(target)}  {target.name}\n"
    target.with_suffix(".zip.sha256").write_text(digest)
    print(digest, end="")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "dist")
