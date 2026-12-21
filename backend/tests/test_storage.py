"""Safe file storage: hashed names only, and nothing outside the storage folder."""

import hashlib
from pathlib import Path

import pytest

from app.services.storage import DocumentStorage

DATA = b"%PDF-1.7 fake bytes"
HASH = hashlib.sha256(DATA).hexdigest()


def test_save_names_the_file_by_hash_and_is_idempotent(storage: DocumentStorage) -> None:
    path, created = storage.save(HASH, DATA)
    assert path == f"{HASH}.pdf"
    assert created is True
    assert storage.resolve(path).read_bytes() == DATA
    assert storage.save(HASH, DATA) == (path, False)


def test_save_leaves_no_temporary_files(storage: DocumentStorage) -> None:
    storage.save(HASH, DATA)
    assert [p.name for p in storage.root.iterdir()] == [f"{HASH}.pdf"]


@pytest.mark.parametrize("bad", ["../escape", "ABC", HASH.upper(), HASH + "/../x", "", HASH[:-1]])
def test_save_rejects_anything_but_a_lowercase_sha256(storage: DocumentStorage, bad: str) -> None:
    with pytest.raises(ValueError):
        storage.save(bad, DATA)


@pytest.mark.parametrize("escape", ["../outside.pdf", "..\\outside.pdf", "sub/../../outside.pdf"])
def test_resolve_refuses_paths_outside_the_root(storage: DocumentStorage, escape: str) -> None:
    with pytest.raises(ValueError):
        storage.resolve(escape)


def test_resolve_refuses_absolute_paths(storage: DocumentStorage, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        storage.resolve(str(tmp_path / "elsewhere.pdf"))


def test_failed_write_removes_the_partial_file(storage: DocumentStorage, monkeypatch) -> None:
    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("app.services.storage.os.replace", broken_replace)
    with pytest.raises(OSError):
        storage.save(HASH, DATA)
    assert list(storage.root.iterdir()) == []


def test_delete_is_quiet_for_missing_files(storage: DocumentStorage) -> None:
    storage.delete(f"{HASH}.pdf")  # never saved: no error


def test_delete_logs_instead_of_raising_on_os_errors(storage: DocumentStorage, monkeypatch, caplog) -> None:
    storage.save(HASH, DATA)

    def locked(self, missing_ok=False):
        raise PermissionError("file is open in another program")

    monkeypatch.setattr(Path, "unlink", locked)
    storage.delete(f"{HASH}.pdf")
    assert "Could not delete" in caplog.text
