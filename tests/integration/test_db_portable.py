"""A database built on one OS opens on the other (M1 done criterion; HLD §4.2, §6.6).

CI: the Ubuntu leg sets ``ARD_PORTABLE_DB_OUT`` and uploads the file; the
``portable-db`` job on Windows sets ``ARD_PORTABLE_DB`` to it. Locally both tests skip
and only the same-OS round trip runs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from portable_db import build_portable_db, verify_portable_db


def test_portable_db_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "index.db"
    build_portable_db(path)

    verify_portable_db(path)


def test_build_portable_db_for_other_os() -> None:
    out = os.environ.get("ARD_PORTABLE_DB_OUT")
    if not out:
        pytest.skip("ARD_PORTABLE_DB_OUT not set (CI only)")
    path = Path(out)
    path.unlink(missing_ok=True)
    build_portable_db(path)

    verify_portable_db(path)
    assert not Path(f"{path}-wal").exists()  # a single self-contained file to move


def test_portable_db_from_other_os() -> None:
    given = os.environ.get("ARD_PORTABLE_DB")
    if not given:
        pytest.skip("ARD_PORTABLE_DB not set (CI only)")
    path = Path(given)
    assert path.is_file(), f"database from the other OS missing: {path}"

    verify_portable_db(path)
