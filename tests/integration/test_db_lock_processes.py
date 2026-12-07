"""Database lock across processes (LLD §4.2, §3.4; HLD R13, ADR-0003).

A spawned child holds ``lock_db``; the parent must get ``DbLocked`` and can lock once the
child releases the lock, either by closing it or by being killed. Real OS locks, files in
``tmp_path``. The child target is module-level so it pickles under ``spawn``.
"""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Iterator
from multiprocessing.context import SpawnProcess
from multiprocessing.synchronize import Event
from pathlib import Path

import pytest

from ard.core.db.lock import lock_db
from ard.core.errors import DbLocked
from ard.core.platform import FileLock

HOLD_TIMEOUT_S = 30.0  # the child never waits longer than this, so it cannot hang
READY_TIMEOUT_S = 30.0  # spawn start-up plus imports
RELOCK_TIMEOUT_S = 5.0  # Windows may release the lock of a killed process with a delay
POLL_S = 0.02


def hold_lock(db_path: Path, ready: Event, release: Event) -> None:
    """Child target: take the lock, report it, keep it until ``release`` (or the timeout)."""
    lock = lock_db(db_path)
    ready.set()
    release.wait(HOLD_TIMEOUT_S)
    lock.close()


class Holder:
    """A spawned child that holds the lock of ``db`` until released or killed."""

    def __init__(self, db: Path) -> None:
        ctx = multiprocessing.get_context("spawn")
        self.db = db
        self.ready = ctx.Event()
        self.release = ctx.Event()
        self.proc: SpawnProcess = ctx.Process(
            target=hold_lock, args=(db, self.ready, self.release), daemon=True
        )

    def start(self) -> None:
        """Start the child and wait until it holds the lock; fail fast if it died first."""
        self.proc.start()
        deadline = time.monotonic() + READY_TIMEOUT_S
        while not self.ready.wait(POLL_S):
            if not self.proc.is_alive() or time.monotonic() > deadline:
                break
        assert self.ready.is_set(), f"child did not take the lock (exitcode={self.proc.exitcode})"

    def stop(self) -> None:
        # Kill, never `release.set()`: after a kill the Event's condition still counts the dead
        # child as a sleeper, and `set()` would block waiting for it to wake.
        if self.proc.pid is None:
            return  # never started
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join(HOLD_TIMEOUT_S)


@pytest.fixture
def holder(tmp_path: Path) -> Iterator[Holder]:
    """A not yet started holder of ``tmp_path / "index.db"``; always killed and reaped."""
    db = tmp_path / "index.db"
    db.write_bytes(b"synthetic database content")
    h = Holder(db)
    try:
        yield h
    finally:
        h.stop()


def _lock_with_retry(db: Path) -> FileLock:
    """Take the lock, retrying ``DbLocked`` briefly (Windows releases a killed holder late)."""
    deadline = time.monotonic() + RELOCK_TIMEOUT_S
    while True:
        try:
            return lock_db(db)
        except DbLocked:
            if time.monotonic() > deadline:
                raise
            time.sleep(POLL_S)  # poll interval of a bounded retry, not a synchronization sleep


def test_lock_db_held_by_other_process_raises_db_locked(holder: Holder) -> None:
    holder.start()

    with pytest.raises(DbLocked) as info:
        lock_db(holder.db)
    assert info.value.params["path"] == str(holder.db)


def test_lock_db_released_after_holder_killed(holder: Holder) -> None:
    holder.start()
    with pytest.raises(DbLocked):
        lock_db(holder.db)

    holder.proc.kill()
    holder.proc.join(HOLD_TIMEOUT_S)
    assert not holder.proc.is_alive()

    with _lock_with_retry(holder.db) as lock:
        assert lock.path.is_file()


def test_lock_db_released_after_holder_closes_lock(holder: Holder) -> None:
    holder.start()

    holder.release.set()
    holder.proc.join(HOLD_TIMEOUT_S)
    assert holder.proc.exitcode == 0

    with lock_db(holder.db) as lock:
        assert lock.path.is_file()
