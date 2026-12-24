"""Build the offline Linux x86_64 ZIP from Git HEAD and installed npm packages."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


DINO = Path(__file__).resolve().parent
MODULES = DINO / "node_modules"
RUNTIME = "node_modules/node-linux-x64/bin/node"
ARCHIVE = "dino-pi-linux-x64.zip"
CHUNK = 1024 * 1024


def git(*args):
    return subprocess.check_output(["git", *args], cwd=DINO.parent)


def tracked_files():
    # Pin both trees in a single read. Never look up their contents in the checkout.
    tree = git("ls-tree", "-rz", "HEAD", "--", "dino/", "src/research_orchestrator/")
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        meta, path = entry.decode().split("\t", 1)
        mode, kind, oid = meta.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError(f"Unsupported Git entry: {path}")
        yield path.removeprefix("dino/"), git("cat-file", "blob", oid), mode == "100755"


def excluded(path):
    name = path.name.lower()
    return (
        path.is_symlink()
        or name in {
            ".bin", ".cache", ".git", ".npm", ".npmrc", ".yarnrc", ".yarnrc.yml",
            ".package-lock.json", ".ds_store", "__pycache__", ".pytest_cache",
            ".nyc_output", ".env", ".ssh", ".aws", ".netrc", ".pi", ".research",
        }
        or name.startswith(".env.")
        or name.endswith((".pyc", ".pyo", ".log", ".tsbuildinfo"))
    )


def package_files(directory):
    # Nested packages are visited separately, with their own license records.
    for item in sorted(directory.iterdir()):
        if item.name == "node_modules" or excluded(item):
            continue
        if item.is_dir():
            yield from package_files(item)
        elif item.is_file():
            yield item


def packages(modules):
    for item in sorted(modules.iterdir()):
        if item.name.startswith(".") or item.is_symlink() or not item.is_dir():
            continue
        if item.name.startswith("@"):
            yield from packages(item)
            continue
        manifest = item / "package.json"
        if manifest.is_symlink():
            raise ValueError(f"Unexpected package manifest symlink: {manifest}")
        info = json.loads(manifest.read_bytes())
        yield item, info
        nested = item / "node_modules"
        if not nested.is_symlink() and nested.is_dir():
            yield from packages(nested)


def digest(stream, output=None):
    sha = hashlib.sha256()
    for chunk in iter(lambda: stream.read(CHUNK), b""):
        sha.update(chunk)
        if output is not None:
            output.write(chunk)
    return sha.hexdigest()


def build(archive):
    checksums = {}
    locked = {}
    notices = [
        "Third-party software distributed with Dino Pi",
        "See the corresponding package directories for original license and notice files.",
        "",
        "Package\tVersion\tLicense\tDirectory",
    ]
    with ZipFile(archive, "w") as bundle:
        def add(name, source, executable=False):
            if name in checksums or any(c in name for c in "\r\n\\"):
                raise ValueError(f"Duplicate or invalid bundle path: {name!r}")
            # Fixed ZIP timestamp and permissions; no owner or host metadata.
            entry = ZipInfo(f"dino-pi/{name}")
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = (0o100755 if executable else 0o100644) << 16
            with bundle.open(entry, "w") as output:
                checksums[name] = digest(source, output)

        for name, data, executable in tracked_files():
            if name == "package-lock.json":
                locked = json.loads(data).get("packages", {})
                locked.pop("", None)
            add(name, io.BytesIO(data), executable)
        if "package.json" not in checksums or not any(
            name.startswith("src/research_orchestrator/") for name in checksums
        ):
            raise ValueError("Git HEAD must contain dino/package.json and src/research_orchestrator/")

        if MODULES.is_symlink() or not MODULES.is_dir():
            raise ValueError("Expected a local dino/node_modules installation")
        installed = set()
        for directory, info in packages(MODULES):
            path = directory.relative_to(DINO).as_posix()
            if locked and locked.get(path, {}).get("version") != info["version"]:
                raise ValueError(f"Installed package does not match HEAD package-lock.json: {path}")
            installed.add(path)
            license_id = info.get("license") or info.get("licenses") or "UNKNOWN"
            if not isinstance(license_id, str):
                license_id = json.dumps(license_id, ensure_ascii=False)
            notices.append(f"{info['name']}\t{info['version']}\t{license_id}\t{path}")
            for file in package_files(directory):
                with file.open("rb") as source:
                    add(file.relative_to(DINO).as_posix(), source)
        if RUNTIME not in checksums:
            raise ValueError(f"Missing bundled runtime: {RUNTIME}")
        for path, spec in locked.items():
            if path not in installed and not spec.get("optional"):
                raise ValueError(f"Missing package required by HEAD package-lock.json: {path}")

        add("THIRD_PARTY_NOTICES.txt", io.BytesIO(("\n".join(notices) + "\n").encode()))
        sums = "".join(f"{checksums[name]}  {name}\n" for name in sorted(checksums))
        add("SHA256SUMS", io.BytesIO(sums.encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    destination = parser.parse_args().output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        archive = Path(tmp) / ARCHIVE
        build(archive)
        with archive.open("rb") as stream:
            checksum = digest(stream)
        sidecar = archive.with_suffix(".zip.sha256")
        sidecar.write_text(f"{checksum}  {ARCHIVE}\n", encoding="ascii")
        for file in (archive, sidecar):
            file.replace(destination / file.name)
    print(destination / ARCHIVE)


if __name__ == "__main__":
    main()
