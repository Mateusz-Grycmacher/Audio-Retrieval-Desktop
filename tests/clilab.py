"""The command line in the tests (LLD §6.6): files, database, backend and captured output.

`CliLab` runs `ard ingest`, `ard rechunk` and `ard status` from real argument lists. The
stages run in the pytest process through `FakeRunner`, with the real pipeline and the fake
models, so every run ends in a real database state. Synthetic data only.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import io
import json
import logging
import signal
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

import media
from ard.__main__ import _parser
from ard.cli import commands
from ard.core import appdirs, errors
from ard.core.config import Config, save_config
from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.failures import Failure
from ard.core.db.lock import lock_db, lock_path
from ard.core.models import device
from ard.ingest import messages as msg
from ard.ingest import pipeline, supervisor
from dbdata import Snapshot, snapshot
from fakes import FakeASR, FakeEmbedder, StateFlag
from stages import INDEX, SCRIPT, Lab, simple_stem

NO_GPU = "no NVIDIA GPU found by NVML"
PLENTY_MB = 24_000
VRAM_MB = {"asr": 4600, "asr_light": 2500, "embedding": 2110}


# --- fakes of the backend -----------------------------------------------------------------------


def detect_gpu(requested: Any) -> device.DeviceReport:
    """A computer with a usable GPU."""
    if requested == "cpu":
        return device.DeviceReport(
            "cpu", "cpu", "requested_cpu", "CPU requested", "525.60", None, None
        )
    gpu = device.GpuInfo("Fake GPU", "600.10", 6144, 6000)
    return device.DeviceReport(requested, "cuda", None, "driver is new", "525.60", gpu, None)


def detect_nothing(requested: Any) -> device.DeviceReport:
    """A computer without a usable GPU."""
    if requested == "cpu":
        return detect_gpu("cpu")
    return device.DeviceReport(requested, "cpu", "no_gpu", NO_GPU, "525.60", None, None)


@dataclasses.dataclass
class TokenCounter:
    """Counts words; `calls` shows whether the quality report was made."""

    calls: int = 0

    def __call__(self, text: str) -> int:
        self.calls += 1
        return len(text.split()) + 2


def write_pack(models_dir: Path, roles: Sequence[str] = tuple(VRAM_MB)) -> None:
    """A pack that the registry accepts; its embedding model is the one of `INDEX`."""
    models = []
    for role in roles:
        folder = models_dir / role
        folder.mkdir(parents=True, exist_ok=True)
        data = role.encode()
        (folder / "model.bin").write_bytes(data)
        embedding = role == "embedding"
        entry: dict[str, Any] = {
            "role": role,
            "id": INDEX.embedding_model if embedding else f"fake-{role}",
            "kind": "onnx" if embedding else "ct2",
            "precision": "float16",
            "vram_mb": VRAM_MB[role],
            "source": {"repo": "example/fake", "revision": INDEX.embedding_model_revision},
            "path": role,
            "files": [
                {"path": "model.bin", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            ],
        }
        if embedding:
            entry["dim"] = INDEX.embedding_dim
        models.append(entry)
    doc = {"format": 1, "pack_version": "2026.1.0", "models": models}
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")


def real_process_backend(loader: Any, **runner_options: Any) -> commands.Backend:
    """Real spawned workers with the fake models of `loader`."""
    return commands.Backend(
        loader=loader,
        detect=detect_gpu,
        index_info=lambda registry: INDEX,
        count_tokens=lambda registry: TokenCounter(),
        check_asr=lambda registry, device_name, model: None,
        runner=functools.partial(supervisor.StageRunner, **runner_options),
    )


class FakeRunner:
    """A `StageRunner` in the pytest process. `CliLab.on_run` scripts what its run does."""

    def __init__(
        self, cli: CliLab, stage: str, job: Any, on_message: Callable[[Any], None], loader: Any
    ) -> None:
        self.cli = cli
        self.stage = stage
        self.job = job
        self.loader = loader
        self.on_message = on_message
        self.interrupts: list[str] = []
        self.db_locked: bool | None = None  # while the stage ran
        self.db_open: bool | None = None  # another connection was open at the start

    def interrupt(self, how: str) -> None:
        self.interrupts.append(how)

    def run(self) -> msg.StageFinished:
        path = self.job.db_path  # the copy of a rechunk has no lock file: none is made here
        self.db_locked = lock_path(path).exists() and not can_lock(path)
        # The last connection that closes removes the -wal file.
        self.db_open = wal_of(path).exists()
        result = None if self.cli.on_run is None else self.cli.on_run(self)
        return self.work() if result is None else result

    def work(
        self,
        count: int | None = None,
        outcome: Any = None,
        error: errors.ArdError | None = None,
    ) -> msg.StageFinished:
        """The stage with the fake models.

        With `count` only for the first recordings of the job; `outcome` and `error` then
        replace the end of the stage.
        """
        job = self.job
        if count is not None:
            job = dataclasses.replace(
                job, recording_ids=job.recording_ids[:count], fingerprints=job.fingerprints[:count]
            )

        def emit(message: Any) -> None:
            if outcome is None or not isinstance(message, msg.StageFinished):
                self._deliver(message)

        flags: dict[str, Any] = {
            "emit": emit,
            "cancel": StateFlag(lambda: "now" in self.interrupts),
            "stop_after_current": StateFlag(lambda: "after_current" in self.interrupts),
        }
        with closing(open_db(job.db_path)) as conn:
            if self.stage == "transcription":
                done = pipeline.run_transcription(
                    conn, job, self.cli.engine, available_memory=lambda: 64 * 1024**3, **flags
                )
            else:
                done = pipeline.run_embedding(
                    conn, job, self.cli.embedder, index=INDEX, stem=simple_stem, **flags
                )
        if outcome is None:
            return done
        ended = dataclasses.replace(done, outcome=outcome, error=error)
        self._deliver(ended)
        return ended

    def _deliver(self, message: Any) -> None:
        self.on_message(message)
        if self.cli.react is not None:
            self.cli.react(self, message)


# --- files and locks ----------------------------------------------------------------------------


def wal_of(db_path: Path) -> Path:
    return db_path.with_name(db_path.name + "-wal")


def can_lock(db_path: Path) -> bool:
    try:
        lock_db(db_path, create=True).close()
    except errors.DbLocked:
        return False
    return True


def rewrite(path: Path, seconds: float) -> None:
    """Other content in the same file."""
    media.gap_wav(path, seconds)


# --- states of recordings -----------------------------------------------------------------------


def make_transcribed(lab: Lab, *rids: int) -> None:
    assert lab.transcribe(lab.job(*rids)).outcome == "completed"


def make_done(lab: Lab, *rids: int, index: Any = INDEX, **changes: Any) -> None:
    make_transcribed(lab, *rids)
    assert lab.embed(lab.job(*rids, **changes), index=index).outcome == "completed"


def make_error(lab: Lab, rid: int, detail: str = "synthetic detail") -> None:
    failure = Failure("transcription", "ingest.audio_decode", {}, detail)
    repo.mark_error(lab.conn, rid, failure, fingerprint=lab.row(rid).fingerprint)


# --- output -------------------------------------------------------------------------------------


class Stream(io.TextIOWrapper):
    """A stdout or stderr with its own encoding (strict) that may be a terminal."""

    def __init__(self, encoding: str, *, tty: bool = False) -> None:
        self.raw_bytes = io.BytesIO()
        self._tty = tty
        self._name = encoding
        super().__init__(self.raw_bytes, encoding=encoding, errors="strict", newline="")

    def isatty(self) -> bool:
        return self._tty

    def text(self) -> str:
        self.flush()
        return self.raw_bytes.getvalue().decode(self._name)


# --- the lab ------------------------------------------------------------------------------------


class CliLab:
    def __init__(
        self, base: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
    ) -> None:
        self.base = base
        self.root = base / "zrodlo"
        self.db = base / "ard.db"
        self.models = base / "models"
        self.out_db = base / "nowa.db"
        self._monkeypatch = monkeypatch
        self._capfd = capfd
        self.loader: Any = object()
        self.tokens = TokenCounter()
        self.engine = FakeASR(script=SCRIPT)
        self.embedder = FakeEmbedder()
        self.runs: list[FakeRunner] = []
        self.on_run: Callable[[FakeRunner], Any] | None = None
        self.react: Callable[[FakeRunner, Any], None] | None = None
        self.out = ""  # everything printed so far, stderr included
        self.err = ""
        self.signals: list[int] = []  # SIGINTs that reached the handler from before the command
        write_pack(self.models)
        self.free_vram(PLENTY_MB)

    def previous_handler(self, signum: int, frame: Any) -> None:
        self.signals.append(signum)

    # --- preparation ------------------------------------------------------------------

    def wav(self, rel_path: str, seconds: float = 1.0) -> Path:
        return media.gap_wav(self.root.joinpath(*rel_path.split("/")), seconds)

    @contextmanager
    def prepared(self) -> Iterator[Lab]:
        """The database and source folder before the command; call it first."""
        lab = Lab(self.base)
        assert (lab.db_path, lab.root) == (self.db, self.root)
        try:
            yield lab
        finally:
            lab.close()

    def configure(self, **changes: Any) -> Path:
        save_config(Config(**changes))
        return appdirs.config_dir() / "config.toml"

    def free_vram(self, mb: int | None) -> None:
        def free(**_: Any) -> int | None:
            return mb

        self._monkeypatch.setattr(device, "free_vram_mb", free)
        self._monkeypatch.setattr(commands, "free_vram_mb", free, raising=False)

    def replace_output(self, encoding: str, *, tty: bool = False) -> Callable[[], str]:
        """New stdout and stderr; returns what reads both."""
        streams = Stream(encoding, tty=tty), Stream(encoding, tty=tty)
        self._monkeypatch.setattr("sys.stdout", streams[0])
        self._monkeypatch.setattr("sys.stderr", streams[1])
        return lambda: streams[0].text() + streams[1].text()

    # --- running ----------------------------------------------------------------------

    def _runner(self, stage: str, job: Any, *, on_message: Any, loader: Any = None) -> FakeRunner:
        self.runs.append(FakeRunner(self, stage, job, on_message, loader))
        return self.runs[-1]

    def backend(self, *, defaults: Sequence[str] = (), **changes: Any) -> commands.Backend:
        """The fakes; `defaults` names the fields that keep their real implementation."""
        fields: dict[str, Any] = {
            "loader": self.loader,
            "detect": detect_gpu,
            "index_info": lambda registry: INDEX,
            "count_tokens": lambda registry: self.tokens,
            "check_asr": lambda registry, device_name, model: None,
            "runner": self._runner,
        }
        fields |= changes
        return commands.Backend(**{k: v for k, v in fields.items() if k not in defaults})

    def run(self, *argv: object, **backend: Any) -> int:
        words = [str(arg) for arg in argv]
        try:
            args = _parser().parse_args(words)
        except SystemExit:
            raise AssertionError(f"arguments refused: {self.drain()}") from None
        try:
            return commands.run(args, self.backend(**backend))
        finally:
            self.drain()

    def ingest(self, *options: object, **backend: Any) -> int:
        paths = (self.root, "--db", self.db, "--models", self.models)
        return self.run("ingest", *paths, *options, **backend)

    def rechunk(self, *options: object, out: Path | None = None, **backend: Any) -> int:
        paths = ("--db", self.db, "--models", self.models, "--out", out or self.out_db)
        return self.run("rechunk", *paths, *options, **backend)

    def status(self, *options: object) -> int:
        return self.run("status", "--db", self.db, *options)

    def drain(self) -> str:
        """What was printed since the last call."""
        out, err = self._capfd.readouterr()
        self.out += out + err
        self.err += err
        return out + err

    def press(self) -> None:
        """Ctrl+C: the handler runs before this returns."""
        assert signal.getsignal(signal.SIGINT) != self.previous_handler, "no handler installed"
        signal.raise_signal(signal.SIGINT)

    # --- results ----------------------------------------------------------------------

    @property
    def stages(self) -> list[str]:
        return [runner.stage for runner in self.runs]

    @contextmanager
    def open(self, path: Path | None = None) -> Iterator[Any]:
        with closing(open_db(path or self.db)) as conn:
            yield conn

    def rows(self, path: Path | None = None) -> dict[str, Any]:
        with self.open(path) as conn:
            return {row.rel_path: row for row in repo.list_recordings(conn)}

    def statuses(self, path: Path | None = None) -> dict[str, str]:
        return {rel_path: row.status for rel_path, row in self.rows(path).items()}

    def snapshot(self, path: Path | None = None) -> Snapshot:
        with self.open(path) as conn:
            return snapshot(conn)

    def files(self) -> set[str]:
        """Names next to the database, without the shared memory of readers of the source."""
        ignored = {f"{self.db.name}-wal", f"{self.db.name}-shm"}
        return {path.name for path in self.base.iterdir()} - ignored


@contextmanager
def cli_lab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> Iterator[CliLab]:
    """A lab whose commands may change the SIGINT handler and the logging of pytest."""
    (tmp_path / "cli").mkdir()
    cli = CliLab(tmp_path / "cli", monkeypatch, capfd)
    before = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, cli.previous_handler)
    try:
        with logging_restored():
            yield cli
    finally:
        signal.signal(signal.SIGINT, before)


@contextmanager
def logging_restored() -> Iterator[None]:
    """Closes the log file that `setup_logging` may open (Windows keeps open files locked)."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    levels = {
        name: logger.level
        for name, logger in logging.root.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            if handler not in handlers:
                root.removeHandler(handler)
                handler.close()
        root.handlers[:] = handlers
        root.setLevel(level)
        for name, logger in logging.root.manager.loggerDict.items():
            if isinstance(logger, logging.Logger):
                logger.setLevel(levels.get(name, logging.NOTSET))
