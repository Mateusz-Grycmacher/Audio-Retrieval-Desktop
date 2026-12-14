"""Inside the ingestion worker: `run_stage` and `ModelLoader` (LLD §6.1, §6.4, §9.4; ADR-0004).

`run_stage` runs in the pytest process with a recording connection (the fixture
`worker_process_state` undoes what it does to the process); only the crash needs a real
process. Synthetic data only.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import pickle
import signal
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import workers
from ard.core import errors
from ard.core.config import AsrConfig
from ard.core.db.types import IndexInfo
from ard.core.models import device as device_module
from ard.core.models import onnx, registry
from ard.core.models.device import DeviceReport
from ard.core.models.registry import ModelEntry
from ard.core.text.lemma import Lemmatizer, index_text
from ard.ingest import asr, messages, worker
from fakes import FakeASR, FakeEmbedder
from stages import INDEX, SCRIPT, Lab, check_protocol, simple_stem

A = "Sesja 1/a.wav"
STAGES = ["transcription", "embedding"]
JOIN_TIMEOUT_S = 30.0


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    made = Lab(tmp_path / "lab")
    try:
        yield made
    finally:
        made.close()


# --- run_stage -----------------------------------------------------------------------------------


@dataclass
class RecordingConnection:
    """The sending end of a pipe; messages must pickle, as on a real one."""

    sent: list[Any] = field(default_factory=list)
    closed: bool = False

    def send(self, message: Any) -> None:
        pickle.dumps(message)
        self.sent.append(message)

    def close(self) -> None:
        self.closed = True

    @property
    def of_stage(self) -> list[Any]:
        return [m for m in self.sent if not isinstance(m, messages.Log)]


class Loader(worker.ModelLoader):
    """Ready fakes; `before` runs at the start of a load and may raise."""

    def __init__(self, before: Callable[[], None] | None = None) -> None:
        self.before = before
        self.loads: list[str] = []
        self.engine = FakeASR(script=SCRIPT)
        self.embedder = FakeEmbedder()

    def _load(self, stage: str) -> None:
        self.loads.append(stage)
        if self.before is not None:
            self.before()

    def transcription(self, job: Any) -> Any:
        self._load("transcription")
        return self.engine

    def embedding(self, job: Any) -> Any:
        self._load("embedding")
        return worker.EmbeddingSetup(embedder=self.embedder, index=INDEX, stem=simple_stem)


class Stage:
    """`run_stage` in this process."""

    def __init__(self) -> None:
        self.cancel = threading.Event()
        self.stop = threading.Event()
        self.connection = RecordingConnection()

    def run(self, stage: Any, job: Any, loader: worker.ModelLoader) -> Any:
        events: Any = worker.WorkerEvents(cancel=self.cancel, stop_after_current=self.stop)  # type: ignore[arg-type]
        worker.run_stage(stage, job, events, self.connection, loader)  # type: ignore[arg-type]
        sent = self.connection.of_stage
        check_protocol(sent, sent[-1], stage)
        return sent[-1]


@pytest.fixture
def in_process(worker_process_state: None) -> Stage:
    return Stage()


def _recording(lab: Lab, stage: str) -> int:
    """A recording that waits for `stage`."""
    return lab.add_audio(A) if stage == "transcription" else lab.add_transcribed(A, ["Zdanie."])


@pytest.mark.parametrize(
    ("stage", "status"), [("transcription", "transcribed"), ("embedding", "done")]
)
def test_run_stage_loads_only_its_model_and_processes_the_job(
    lab: Lab, in_process: Stage, stage: str, status: str
) -> None:
    rid, loader = _recording(lab, stage), Loader()
    finished = in_process.run(stage, lab.job(rid), loader)
    assert (finished.outcome, finished.done) == ("completed", (rid,))
    assert loader.loads == [stage]
    assert lab.status(rid) == status


def test_run_stage_is_offline_and_ignores_ctrl_c_before_loading(
    lab: Lab, in_process: Stage
) -> None:
    seen: list[Any] = []

    def before() -> None:
        seen.append((os.environ.get("HF_HUB_OFFLINE"), signal.getsignal(signal.SIGINT)))

    in_process.run("transcription", lab.job(lab.add_audio(A)), Loader(before))
    assert seen == [("1", signal.SIG_IGN)]


def test_run_stage_forwards_log_records_as_messages(lab: Lab, in_process: Stage) -> None:
    def before() -> None:
        logging.getLogger("ard.fake").warning("ostrzeżenie %d", 5)

    in_process.run("transcription", lab.job(lab.add_audio(A)), Loader(before))
    expected = messages.Log(level=logging.WARNING, logger="ard.fake", message="ostrzeżenie 5")
    assert expected in in_process.connection.sent


@pytest.mark.parametrize("stage", STAGES)
def test_run_stage_reports_a_loader_error_as_a_failed_stage(
    lab: Lab, in_process: Stage, stage: str
) -> None:
    rid = _recording(lab, stage)
    status = lab.status(rid)

    def before() -> None:
        raise errors.ModelMissing("no such model", role="asr")

    finished = in_process.run(stage, lab.job(rid), Loader(before))
    assert len(in_process.connection.of_stage) == 2
    assert in_process.connection.of_stage[0] == messages.StageStarted(stage, 0)  # type: ignore[arg-type]
    assert finished.outcome == "failed"
    assert type(finished.error) is errors.ModelMissing
    assert finished.error.params == {"role": "asr"}
    assert lab.status(rid) == status


@pytest.mark.parametrize("stage", STAGES)
def test_run_stage_cancelled_before_loading_does_not_load(
    lab: Lab, in_process: Stage, stage: str
) -> None:
    loader = Loader()
    in_process.cancel.set()
    finished = in_process.run(stage, lab.job(_recording(lab, stage)), loader)
    assert finished.outcome == "cancelled"
    assert in_process.connection.of_stage[0] == messages.StageStarted(stage, 0)  # type: ignore[arg-type]
    assert loader.loads == []


@pytest.mark.parametrize("stage", STAGES)
def test_run_stage_cancelled_while_loading_processes_nothing(
    lab: Lab, in_process: Stage, stage: str
) -> None:
    rid = _recording(lab, stage)
    status, loader = lab.status(rid), Loader(in_process.cancel.set)
    finished = in_process.run(stage, lab.job(rid), loader)
    assert (finished.outcome, finished.done) == ("cancelled", ())
    assert loader.loads == [stage]
    assert (loader.engine.calls, loader.embedder.calls) == ([], [])
    assert lab.status(rid) == status


def test_run_stage_missing_database_is_a_failed_stage(lab: Lab, in_process: Stage) -> None:
    missing = lab.db_path.with_name("missing.db")
    loader = Loader()
    finished = in_process.run("transcription", lab.job(lab.add_audio(A), db_path=missing), loader)
    assert finished.outcome == "failed"
    assert isinstance(finished.error, errors.DbError)
    assert loader.loads == []
    assert not missing.exists()


def test_run_stage_unusable_database_is_a_failed_stage(lab: Lab, in_process: Stage) -> None:
    other = lab.db_path.with_name("other.db")
    other.write_bytes(b"not a database at all " * 100)
    finished = in_process.run("transcription", lab.job(lab.add_audio(A), db_path=other), Loader())
    assert finished.outcome == "failed"
    assert type(finished.error) is errors.NotAnArdDatabase


def _fail_loading() -> None:
    raise errors.ModelInitFailed("synthetic")


@pytest.mark.parametrize("before", [None, _fail_loading], ids=["completed", "failed"])
def test_run_stage_closes_the_database(
    lab: Lab, in_process: Stage, before: Callable[[], None] | None
) -> None:
    job = lab.job(lab.add_audio(A))
    lab.close()
    in_process.run("transcription", job, Loader(before))
    # SQLite removes the write-ahead log when the last connection is closed.
    assert not lab.db_path.with_name(lab.db_path.name + "-wal").exists()


def test_run_stage_closes_the_embedder(lab: Lab, in_process: Stage) -> None:
    loader = Loader()
    in_process.run("embedding", lab.job(_recording(lab, "embedding")), loader)
    assert loader.embedder.closed


def test_unexpected_exception_is_logged_and_ends_the_process_with_code_1(
    lab: Lab, tmp_path: Path
) -> None:
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    events = worker.WorkerEvents(cancel=ctx.Event(), stop_after_current=ctx.Event())
    job = lab.job(lab.add_audio(A))
    process = ctx.Process(
        target=worker.run_stage,
        args=("transcription", job, events, sender, workers.BuggyLoader(tmp_path)),
    )
    process.start()
    sender.close()
    received: list[Any] = []
    try:
        # The end of the pipe: BrokenPipeError from poll() on Windows.
        with pytest.raises((EOFError, BrokenPipeError)):
            while receiver.poll(JOIN_TIMEOUT_S):
                received.append(receiver.recv())
        process.join(JOIN_TIMEOUT_S)
        assert process.exitcode == worker.EXIT_CRASHED == 1
    finally:
        process.kill()
        process.join(JOIN_TIMEOUT_S)
        receiver.close()
    (critical,) = [
        m for m in received if isinstance(m, messages.Log) and m.level == logging.CRITICAL
    ]
    assert "Traceback" in critical.message
    assert "RuntimeError: synthetic bug" in critical.message
    assert not any(isinstance(m, messages.StageFinished) for m in received)


# --- ModelLoader ---------------------------------------------------------------------------------


def _entry(role: Any, models_dir: Path) -> ModelEntry:
    return ModelEntry(
        role=role,
        id=f"fake-{role}",
        kind="onnx" if role == "embedding" else "ct2",
        precision="float16",
        vram_mb=100,
        source_repo=f"synthetic/{role}",
        source_revision=f"rev-{role}",
        dim=1024 if role == "embedding" else None,
        path=models_dir / role,
        files=(),
    )


class Machine:
    """The libraries around `ModelLoader`: device detection, registry and both engines."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.chosen: Any = "cuda"
        self.fallback: Any = None
        self.requested: list[Any] = []
        self.registry_error: Exception | None = None
        self.engine_error: Exception | None = None
        self.whisper: list[dict[str, Any]] = []
        self.embedders: list[tuple[ModelEntry, str]] = []
        self.embedder = FakeEmbedder()
        machine = self

        def detect_device(requested: Any, **_: Any) -> DeviceReport:
            machine.requested.append(requested)
            return DeviceReport(
                requested, machine.chosen, machine.fallback, "synthetic reason", "1.00", None, None
            )

        class Registry:
            def __init__(self, models_dir: Path) -> None:
                self.models_dir = models_dir

            def model(self, role: Any) -> ModelEntry:
                if machine.registry_error is not None:
                    raise machine.registry_error
                return _entry(role, self.models_dir)

        class Whisper:
            def __init__(self, model_dir: Path, **options: Any) -> None:
                if machine.engine_error is not None:
                    raise machine.engine_error
                machine.whisper.append({"model_dir": model_dir, **options})

        class Embedder:
            @classmethod
            def from_entry(cls, entry: ModelEntry, device: Any) -> FakeEmbedder:
                if machine.engine_error is not None:
                    raise machine.engine_error
                machine.embedders.append((entry, device))
                return machine.embedder

        for module, name, fake in (
            (device_module, "detect_device", detect_device),
            (registry, "ModelRegistry", Registry),
            (asr, "WhisperEngine", Whisper),
            (onnx, "OnnxEmbedder", Embedder),
        ):
            monkeypatch.setattr(module, name, fake)
            # The worker may import the name at the top or inside the method.
            monkeypatch.setattr(worker, name, fake, raising=False)


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> Machine:
    return Machine(monkeypatch)


def test_model_loader_is_picklable() -> None:
    copy = pickle.loads(pickle.dumps(worker.ModelLoader()))  # noqa: S301 (own object)
    assert type(copy) is worker.ModelLoader


@pytest.mark.parametrize(
    ("chosen", "model", "role", "compute_type", "label"),
    [
        ("cuda", "large-v3", "asr", "float16", "large-v3"),
        ("cuda", "large-v3-turbo", "asr_light", "float16", "large-v3-turbo"),
        ("cpu", "large-v3", "asr_light", "int8", "large-v3-turbo"),
        ("cpu", "large-v3-turbo", "asr_light", "int8", "large-v3-turbo"),
    ],
)
def test_transcription_model_follows_device_and_configuration(
    lab: Lab, machine: Machine, chosen: str, model: Any, role: str, compute_type: str, label: str
) -> None:
    machine.chosen = chosen
    job = lab.job(device="auto", asr=AsrConfig(model=model, beam_size=3))
    worker.ModelLoader().transcription(job)
    assert machine.requested == ["auto"]
    assert machine.whisper == [
        {
            "model_dir": job.models_dir / role,
            "device": chosen,
            "compute_type": compute_type,
            "label": label,
            "beam_size": 3,
        }
    ]


@pytest.mark.parametrize("chosen", ["cuda", "cpu"])
def test_embedding_model_and_index_info_come_from_the_registry_entry(
    lab: Lab, machine: Machine, chosen: str
) -> None:
    machine.chosen = chosen
    job = lab.job()
    setup = worker.ModelLoader().embedding(job)
    assert setup.embedder is machine.embedder
    assert machine.embedders == [(_entry("embedding", job.models_dir), chosen)]
    assert setup.index == IndexInfo(
        embedding_model="fake-embedding",
        embedding_model_revision="rev-embedding",
        embedding_dim=1024,
    )


def test_embedding_stem_is_the_index_text(lab: Lab, machine: Machine) -> None:
    text = "Długie wykłady o drzewach."
    setup = worker.ModelLoader().embedding(lab.job())
    assert setup.stem(text) == index_text(text, Lemmatizer())


@pytest.mark.parametrize("stage", STAGES)
def test_model_init_failure_on_the_gpu_is_a_gpu_failure(
    lab: Lab, machine: Machine, stage: str
) -> None:
    machine.engine_error = errors.ModelInitFailed("cannot load: synthetic")
    with pytest.raises(errors.GpuFailure, match="synthetic"):
        getattr(worker.ModelLoader(), stage)(lab.job())


@pytest.mark.parametrize("stage", STAGES)
def test_model_init_failure_on_the_cpu_is_unchanged(lab: Lab, machine: Machine, stage: str) -> None:
    machine.chosen = "cpu"
    machine.engine_error = errors.ModelInitFailed("cannot load: synthetic")
    with pytest.raises(errors.ModelInitFailed, match="synthetic"):
        getattr(worker.ModelLoader(), stage)(lab.job())


@pytest.mark.parametrize("stage", STAGES)
def test_missing_model_is_unchanged_also_on_the_gpu(lab: Lab, machine: Machine, stage: str) -> None:
    machine.registry_error = errors.ModelMissing("not in the pack", role="asr")
    with pytest.raises(errors.ModelMissing) as info:
        getattr(worker.ModelLoader(), stage)(lab.job())
    assert info.value is machine.registry_error


def test_fallback_to_the_cpu_is_logged_as_a_warning(
    lab: Lab, machine: Machine, caplog: pytest.LogCaptureFixture
) -> None:
    machine.chosen, machine.fallback = "cpu", "no_gpu"
    worker.ModelLoader().transcription(lab.job(device="auto"))
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("synthetic reason" in text for text in warnings)


# --- require_gpu (ADR-0035) ----------------------------------------------------------------------


@pytest.mark.parametrize("stage", STAGES)
def test_required_gpu_that_cannot_be_used_is_a_gpu_failure_and_loads_nothing(
    lab: Lab, machine: Machine, stage: str
) -> None:
    machine.chosen, machine.fallback = "cpu", "no_gpu"
    with pytest.raises(errors.GpuFailure) as info:
        getattr(worker.ModelLoader(), stage)(lab.job(device="cuda", require_gpu=True))
    assert "synthetic reason" in info.value.detail
    assert (machine.whisper, machine.embedders) == ([], [])


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(("chosen", "required"), [("cpu", False), ("cuda", True)])
def test_model_is_loaded_when_the_gpu_is_found_or_not_required(
    lab: Lab, machine: Machine, stage: str, chosen: str, required: bool
) -> None:
    machine.chosen, machine.fallback = chosen, "no_gpu" if chosen == "cpu" else None
    getattr(worker.ModelLoader(), stage)(lab.job(device="cuda", require_gpu=required))
    devices = [options["device"] for options in machine.whisper]
    devices += [device for _, device in machine.embedders]
    assert devices == [chosen]
