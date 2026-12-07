"""Shared fixtures (LLD §10.2)."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import settings

from ard.core import platform
from fakes import FakePlatform

# Deterministic property tests in CI (LLD §10.1).
settings.register_profile("ci", derandomize=True, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `windows_only` / `linux_only` tests on the other OS (LLD §10)."""
    for item in items:
        if "windows_only" in item.keywords and sys.platform != "win32":
            item.add_marker(pytest.mark.skip(reason="Windows only"))
        if "linux_only" in item.keywords and not sys.platform.startswith("linux"):
            item.add_marker(pytest.mark.skip(reason="Linux only"))


@pytest.fixture(autouse=True)
def ard_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated ARD_HOME, so no test touches the real configuration, models or database."""
    home = tmp_path / "ard_home"
    monkeypatch.setenv("ARD_HOME", str(home))
    return home


@pytest.fixture
def fake_platform() -> Iterator[FakePlatform]:
    """Injects a recording `FakePlatform` as `platform.current()`; restores the previous one."""
    previous = platform._instance
    fake = FakePlatform()
    platform._instance = fake
    try:
        yield fake
    finally:
        platform._instance = previous
