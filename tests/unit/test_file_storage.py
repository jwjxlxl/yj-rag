import hashlib
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.file_storage import FileStorage


def storage(tmp_path, **changes):
    return FileStorage(Settings(_env_file=None, upload_dir=tmp_path / "storage", **changes))


def upload(name="notes.txt", data=b"knowledge"):
    return SimpleNamespace(filename=name, file=BytesIO(data))


def test_random_file_save_hash_promote_and_cleanup(tmp_path):
    files = storage(tmp_path)
    stored = files.save_temporary(upload("../../notes.txt"))
    assert stored.original_name == "notes.txt"
    assert stored.path.parent.name == "tmp"
    assert stored.path.name != "notes.txt"
    assert stored.sha256 == hashlib.sha256(b"knowledge").hexdigest()
    promoted = files.promote(stored, 12, 34)
    assert promoted.read_bytes() == b"knowledge"
    assert not stored.path.exists()
    assert promoted.relative_to(files.root).as_posix() == "originals/12/34/source.txt"
    files.cleanup(promoted)
    files.cleanup(promoted)
    assert not promoted.exists()


def test_over_limit_and_empty_remove_partial_temp(tmp_path):
    files = storage(tmp_path, max_upload_mb=1)
    for data, expected in [(b"", "EMPTY_FILE"), (b"x" * (1024 * 1024 + 1), "FILE_TOO_LARGE")]:
        with pytest.raises(DomainError) as error:
            files.save_temporary(upload(data=data))
        assert error.value.code == expected
        assert not list((files.root / "tmp").iterdir())


@pytest.mark.parametrize("name", ["notes.exe", "", "x\x00.txt"])
def test_bad_name(tmp_path, name):
    with pytest.raises(DomainError):
        storage(tmp_path).save_temporary(upload(name))


def test_cleanup_cannot_touch_outside_or_root(tmp_path):
    files = storage(tmp_path)
    outside = tmp_path / "keep.txt"
    outside.write_text("keep")
    for path in [outside, files.root, files.root / ".." / "keep.txt"]:
        with pytest.raises(DomainError) as error:
            files.cleanup(path)
        assert error.value.code == "INVALID_STORAGE_PATH"
    assert outside.read_text() == "keep"


def test_promote_never_overwrites_existing_source(tmp_path):
    files = storage(tmp_path)
    first = files.save_temporary(upload(data=b"first"))
    target = files.promote(first, 1, 1)
    second = files.save_temporary(upload(data=b"second"))
    with pytest.raises(DomainError) as error:
        files.promote(second, 1, 1)
    assert error.value.code == "FILE_ALREADY_EXISTS"
    assert target.read_bytes() == b"first"
    assert second.path.read_bytes() == b"second"


def test_destination_plans_without_creating_or_moving_files(tmp_path):
    files = storage(tmp_path)
    saved = files.save_temporary(upload())
    planned = files.destination(saved, 12, 34)
    assert planned.relative_to(files.root).as_posix() == "originals/12/34/source.txt"
    assert not planned.parent.exists()
    assert saved.path.read_bytes() == b"knowledge"
    assert files.promote(saved, 12, 34) == planned


@pytest.mark.parametrize("document_id,version_id", [(0, 1), (1, -1), (True, 1), ("../other", 1)])
def test_destination_rejects_invalid_identifiers(tmp_path, document_id, version_id):
    files = storage(tmp_path)
    saved = files.save_temporary(upload())
    with pytest.raises(DomainError) as error:
        files.destination(saved, document_id, version_id)
    assert error.value.code == "INVALID_STORAGE_PATH"
    assert saved.path.exists()


def test_destination_rejects_untrusted_suffix(tmp_path):
    files = storage(tmp_path)
    saved = files.save_temporary(upload())
    with pytest.raises(DomainError):
        files.destination(replace(saved, suffix="/../../escape"), 1, 1)
