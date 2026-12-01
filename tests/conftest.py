"""Shared fixtures (LLD §10.2)."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def ard_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated ARD_HOME, so no test touches the real configuration, models or database."""
    home = tmp_path / "ard_home"
    monkeypatch.setenv("ARD_HOME", str(home))
    return home
