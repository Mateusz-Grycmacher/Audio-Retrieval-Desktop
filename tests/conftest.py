"""Shared fixtures (LLD §10.2)."""

from __future__ import annotations

import faulthandler
import logging
import os
import signal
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


@pytest.fixture
def worker_process_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Lets a test run worker code in the pytest process (LLD §6.1, §9.3).

    The worker owns its process: it ignores SIGINT, sets `HF_HUB_OFFLINE`, redirects file
    descriptor 2 and configures logging. The test starts like a fresh process (no logging
    handlers) and everything is put back afterwards.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    # The real one would keep pointing at a closed worker log in the following tests.
    monkeypatch.setattr(faulthandler, "enable", lambda *args, **kwargs: None)
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    levels = {
        name: logger.level
        for name, logger in logging.root.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }
    sigint = signal.getsignal(signal.SIGINT)
    saved_fd = os.dup(2)
    root.handlers[:] = []
    try:
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        signal.signal(signal.SIGINT, sigint)
        root.handlers[:] = handlers
        root.setLevel(level)
        for name, logger in logging.root.manager.loggerDict.items():
            if isinstance(logger, logging.Logger):
                logger.setLevel(levels.get(name, logging.NOTSET))
