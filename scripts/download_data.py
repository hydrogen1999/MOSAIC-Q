"""Download and verify selected research data from the MOSAIC-Q GitHub release."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
BASE = "https://github.com/hydrogen1999/MOSAIC-Q/releases/download/datasets-v1/"
ASSETS = json.loads((HERE / "datasets.json").read_text())
NAMES = {name.removeprefix("mosaic-q-").removesuffix(".tar.gz"): name for name in ASSETS}
PHOTOS = json.loads((HERE / "opencv_samples.json").read_text())


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name, url, expected, scratch, source):
    path = (source or scratch) / name
    if source is None:
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--output",
                str(path),
                url,
            ],
            check=True,
        )
    if checksum(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return path


def install(source, dest):
    """Leave existing, modified results intact even if a download is repeated."""
    for part in dest.parents:
        if part.is_symlink():
            raise ValueError(f"Refusing to write through symlink {part}")
    if dest.is_symlink():
        raise ValueError(f"Refusing symlink {dest}")
    if dest.exists():
        if checksum(dest) != checksum(source):
            raise FileExistsError(
                f"{dest} differs from the release. Choose a clean --dest directory."
            )
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def unpack(path, scratch, dest, expected_count):
    staging = scratch / "unpacked"
    files = []
    with tarfile.open(path, "r:gz") as archive:
        for entry in archive:
            rel = Path(entry.name)
            if (
                not entry.isfile()
                or rel.is_absolute()
                or ".." in rel.parts
                or rel.parts[0] not in {"experiments", "results", "vendor"}
            ):
                raise ValueError(f"Unexpected archive member {entry.name}")
            archive.extract(entry, staging, filter="data")
            files.append(rel)
    if len(set(files)) != expected_count or len(files) != expected_count:
        raise ValueError(f"File count mismatch for {path.name}")
    for rel in files:
        install(staging / rel, dest / rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=[*NAMES, "photos", "all"])
    parser.add_argument("--dest", type=Path, default=Path.cwd(), help="Project root for data files")
    parser.add_argument("--source-dir", type=Path, help="Use previously downloaded files offline")
    args = parser.parse_args()
    dest = args.dest.resolve()
    selected = [*NAMES, "photos"] if "all" in args.datasets else dict.fromkeys(args.datasets)
    for group in selected:
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            if group == "photos":
                for name, meta in PHOTOS.items():
                    path = fetch(name, meta["url"], meta["sha256"], scratch, args.source_dir)
                    install(path, dest / "results/evaluation/photos" / name)
                count = len(PHOTOS)
            else:
                name = NAMES[group]
                count = ASSETS[name]["files"]
                path = fetch(name, BASE + name, ASSETS[name]["sha256"], scratch, args.source_dir)
                unpack(path, scratch, dest, count)
            print(f"{group}: verified {count:,} files", flush=True)


if __name__ == "__main__":
    main()
