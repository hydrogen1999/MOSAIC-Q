"""Check release handling using only temporary local files."""

import hashlib
import io
from pathlib import Path
import tarfile

import pytest

from scripts.download_data import fetch, unpack


def archive_with_member(folder, name):
    data = b"archived value"
    path = folder / "example.tar.gz"
    with tarfile.open(path, "w:gz") as handle:
        member = tarfile.TarInfo(name)
        member.size = len(data)
        handle.addfile(member, io.BytesIO(data))
    return path


def test_source_dir_checks_digest(tmp_path: Path):
    name = "item"
    path = tmp_path / name
    path.write_bytes(b"sample")
    expected = hashlib.sha256(b"sample").hexdigest()
    assert fetch(name, "", expected, tmp_path, tmp_path) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(name, "", expected, tmp_path, tmp_path)


def test_repeated_download_preserves_local_edits(tmp_path: Path):
    dest = tmp_path / "project"
    path = archive_with_member(tmp_path, "results/example.json")
    unpack(path, tmp_path / "a", dest, 1)
    unpack(path, tmp_path / "b", dest, 1)
    result = dest / "results/example.json"
    result.write_bytes(b"local edit")
    with pytest.raises(FileExistsError):
        unpack(path, tmp_path / "c", dest, 1)
    assert result.read_bytes() == b"local edit"


@pytest.mark.parametrize("name", ["../outside", "results/../outside", "/absolute", ".git/config"])
def test_archive_cannot_write_outside_dataset_paths(tmp_path: Path, name):
    path = archive_with_member(tmp_path, name)
    with pytest.raises(ValueError, match="Unexpected archive member"):
        unpack(path, tmp_path / "tmp", tmp_path / "dest", 1)
