"""Database lock: ``lock_path`` and ``lock_db`` (LLD §4.2, HLD R13, ADR-0003).

Real OS locks of the running OS through the real ``platform.current()``, files in
``tmp_path``; the platform's own ``lock_file`` is covered in ``test_platform.py``.
Scripted platform failures use the ``fake_platform`` fixture.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from ard.core.db.lock import lock_db, lock_path
from ard.core.errors import DbLocked
from ard.core.platform import FileLock
from fakes import FakePlatform

DB_BYTES = b"synthetic database content\x00\x01\x02"


def _expected_lock_path(db_path: Path) -> Path:
    return Path(os.path.realpath(db_path) + ".lock")


def _existing(db_path: Path) -> Path:
    """A database file that exists (``lock_db`` without ``create`` requires one)."""
    db_path.write_bytes(DB_BYTES)
    return db_path


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:  # Windows without symlink privilege
        pytest.skip(f"symlinks unavailable: {exc}")


# --- lock_path ----------------------------------------------------------------------


def test_lock_path_is_db_name_plus_lock_beside_db(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    db.write_bytes(DB_BYTES)

    result = lock_path(db)

    assert result.name == "index.db.lock"
    assert result == _expected_lock_path(db)
    assert result.parent == Path(os.path.realpath(tmp_path))


def test_lock_path_for_missing_db_file(tmp_path: Path) -> None:
    db = tmp_path / "not_created_yet" / "index.db"

    assert lock_path(db) == _expected_lock_path(db)
    assert lock_path(db).name == "index.db.lock"


def test_lock_path_symlink_to_db_gives_real_path_lock(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    db = real_dir / "index.db"
    db.write_bytes(DB_BYTES)
    link = tmp_path / "link.db"
    _symlink_or_skip(link, db)

    assert lock_path(link) == lock_path(db)
    assert lock_path(link) == _expected_lock_path(db)


def test_lock_path_symlinked_folder_gives_real_path_lock(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    db = real_dir / "index.db"
    db.write_bytes(DB_BYTES)
    link_dir = tmp_path / "linked_dir"
    _symlink_or_skip(link_dir, real_dir)

    assert lock_path(link_dir / "index.db") == lock_path(db)


def test_lock_path_dotdot_gives_same_lock_as_real_path(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    db = tmp_path / "index.db"
    db.write_bytes(DB_BYTES)
    dotted = tmp_path / "sub" / ".." / "index.db"

    assert lock_path(dotted) == lock_path(db)
    assert ".." not in lock_path(dotted).parts


# --- lock_db: taking the lock -----------------------------------------------------------


def test_lock_db_returns_file_lock_on_lock_path(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db) as lock:
        assert isinstance(lock, FileLock)
        assert lock.path == lock_path(db)


def test_lock_db_creates_lock_file(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db):
        assert lock_path(db).is_file()


def test_lock_db_create_creates_missing_parent_directory(tmp_path: Path) -> None:
    db = tmp_path / "new_folder" / "deeper" / "index.db"

    with lock_db(db, create=True):
        assert db.parent.is_dir()
        assert lock_path(db).is_file()


def test_lock_db_create_does_not_create_db_file(tmp_path: Path) -> None:
    db = tmp_path / "index.db"

    with lock_db(db, create=True):
        assert not db.exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["index.db.lock"]


def test_lock_db_leaves_existing_db_bytes_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    db.write_bytes(DB_BYTES)

    with lock_db(db):
        assert db.read_bytes() == DB_BYTES
    assert db.read_bytes() == DB_BYTES
    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.db", "index.db.lock"]


@pytest.mark.parametrize(
    "missing",
    ["index.db", "unplugged/index.db"],
    ids=["db_file", "parent_folder"],
)
def test_lock_db_without_create_missing_db_raises_and_creates_nothing(
    tmp_path: Path, missing: str
) -> None:
    db = tmp_path / missing

    with pytest.raises(FileNotFoundError) as info:
        lock_db(db)
    assert info.value.filename == str(db)
    assert list(tmp_path.iterdir()) == []


def test_lock_db_without_create_missing_db_does_not_call_platform(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    with pytest.raises(FileNotFoundError):
        lock_db(tmp_path / "index.db")
    assert fake_platform.lock_calls == []


def test_lock_db_create_with_existing_db_locks_it(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db, create=True), pytest.raises(DbLocked):
        lock_db(db)


# --- lock_db: held lock -----------------------------------------------------------------


def test_lock_db_second_lock_same_process_raises_db_locked(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db), pytest.raises(DbLocked) as info:
        lock_db(db)
    assert info.value.code == "db.locked"


def test_lock_db_db_locked_reports_db_path_as_given(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db), pytest.raises(DbLocked) as info:
        lock_db(db)
    assert info.value.params["path"] == str(db)
    assert info.value.params["path"] != str(lock_path(db))


def test_lock_db_db_locked_cause_is_platform_db_locked(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db), pytest.raises(DbLocked) as info:
        lock_db(db)
    cause = info.value.__cause__
    assert isinstance(cause, DbLocked)
    assert cause is not info.value


def test_lock_db_via_symlink_while_real_path_locked_raises(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    db.write_bytes(DB_BYTES)
    link = tmp_path / "link.db"
    _symlink_or_skip(link, db)

    with lock_db(db), pytest.raises(DbLocked) as info:
        lock_db(link)
    assert info.value.params["path"] == str(link)


def test_lock_db_via_dotdot_while_real_path_locked_raises(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    db = _existing(tmp_path / "index.db")
    dotted = tmp_path / "sub" / ".." / "index.db"

    with lock_db(db), pytest.raises(DbLocked) as info:
        lock_db(dotted)
    assert info.value.params["path"] == str(dotted)


def test_lock_db_two_databases_in_same_folder_lock_independently(tmp_path: Path) -> None:
    first = _existing(tmp_path / "first.db")
    second = _existing(tmp_path / "second.db")

    with lock_db(first) as a, lock_db(second) as b:
        assert a.path != b.path


# --- lock_db: release -------------------------------------------------------------------


def test_lock_db_can_lock_again_after_close(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")
    lock_db(db).close()

    again = lock_db(db)
    again.close()


def test_lock_db_can_lock_again_after_with_block(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")
    with lock_db(db):
        pass

    with lock_db(db) as again:
        assert again.path == lock_path(db)


def test_lock_db_lock_file_kept_after_close(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")
    lock_db(db).close()

    assert lock_path(db).is_file()


# --- lock_db: platform interaction (fake) ---------------------------------------------


def test_lock_db_calls_platform_lock_file_once_with_lock_path(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db):
        pass

    assert fake_platform.lock_calls == [lock_path(db)]


def test_lock_db_rewraps_platform_db_locked_with_db_path_and_cause(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    db = _existing(tmp_path / "index.db")
    original = DbLocked("held elsewhere", path=str(lock_path(db)))
    fake_platform.lock_fail_with = original

    with pytest.raises(DbLocked) as info:
        lock_db(db)
    assert info.value.params["path"] == str(db)
    assert info.value.__cause__ is original


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENOLCK, "no locks available"),
        PermissionError(errno.EACCES, "permission denied"),
    ],
    ids=["enolck", "permission"],
)
def test_lock_db_other_os_error_propagates_unchanged(
    tmp_path: Path, fake_platform: FakePlatform, error: OSError
) -> None:
    fake_platform.lock_fail_with = error

    with pytest.raises(OSError) as info:
        lock_db(_existing(tmp_path / "index.db"))
    assert info.value is error
    assert not isinstance(info.value, DbLocked)


# --- lock_db: Windows spellings of the same database (HLD §8.4) ---------------------------


def _short_path_or_skip(path: Path) -> Path:
    import ctypes

    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))  # type: ignore[attr-defined,unused-ignore]
    if n == 0 or buf.value == str(path):
        pytest.skip("8.3 short names unavailable")
    return Path(buf.value)


@pytest.mark.windows_only
@pytest.mark.parametrize("create", [False, True], ids=["existing", "not_yet_created"])
def test_lock_db_windows_other_case_locks_same_file(tmp_path: Path, create: bool) -> None:
    db = tmp_path / "Index.db"
    if not create:
        _existing(db)

    with lock_db(db, create=create), pytest.raises(DbLocked):
        lock_db(Path(str(db).upper()), create=create)


@pytest.mark.windows_only
def test_lock_db_windows_forward_slashes_lock_same_file(tmp_path: Path) -> None:
    db = _existing(tmp_path / "index.db")

    with lock_db(db), pytest.raises(DbLocked):
        lock_db(Path(str(db).replace("\\", "/")))


@pytest.mark.windows_only
def test_lock_db_windows_short_name_locks_same_file(tmp_path: Path) -> None:
    folder = tmp_path / "a long folder name"
    folder.mkdir()
    db = _existing(folder / "index.db")
    short = _short_path_or_skip(folder) / "index.db"

    with lock_db(db), pytest.raises(DbLocked):
        lock_db(short)
