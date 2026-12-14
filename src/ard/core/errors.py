"""Expected failures of the application: the ArdError hierarchy (LLD §9.1).

Every leaf class has a stable ``code`` that maps to a Polish message in
``ard.ui.strings``. ``detail`` is English and goes to the log; ``params`` fill the
placeholders of the user-facing message.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar


class ArdError(Exception):
    code: ClassVar[str]

    def __init__(self, detail: str = "", **params: Any) -> None:
        super().__init__(detail)
        self.detail = detail
        self.params: dict[str, Any] = dict(params)

    def __str__(self) -> str:
        return self.detail or getattr(self, "code", type(self).__name__)


class ConfigError(ArdError): ...


class PathError(ArdError): ...


class PlatformError(ArdError): ...


class DbError(ArdError): ...


class ModelError(ArdError): ...


class ModeError(ArdError): ...


class IngestError(ArdError): ...


# --- configuration (LLD §2.4) ------------------------------------------------


class ConfigSaveFailed(ConfigError):
    code = "config.save_failed"


# --- paths (LLD §3.1) ---------------------------------------------------------


class InvalidRelPath(PathError, ValueError):
    code = "path.invalid"


class PathOutsideRoot(PathError, ValueError):
    code = "path.outside_root"


# --- platform (LLD §3.4) ------------------------------------------------------


class CudaLibsUnavailable(PlatformError):
    code = "platform.cuda_libs"


# --- database (LLD §4.7) ------------------------------------------------------


class NotAnArdDatabase(DbError):
    code = "db.not_ard"


class SchemaTooNew(DbError):
    code = "db.schema_too_new"  # params: found, supported


class EmbeddingMismatch(DbError):
    code = "db.embedding_mismatch"  # params: local, other


class CorruptDatabase(DbError):
    code = "db.corrupt"


class DbLocked(DbError):
    code = "db.locked"  # params: path


class StalePlan(DbError):
    code = "db.stale_plan"


class DbDiskFull(DbError):
    code = "db.disk_full"


class DbBusy(DbError):
    code = "db.busy"


class DbReadOnly(DbError):
    code = "db.read_only"


class InvalidTransition(DbError):
    code = "db.invalid_transition"  # params: recording_id, status


# --- models and modes (LLD §5) ------------------------------------------------


class ModelMissing(ModelError):
    code = "model.missing"  # params: role


class PackInvalid(ModelError):
    code = "model.pack_invalid"


class ModelInitFailed(ModelError):
    code = "model.init_failed"


class WrongMode(ModeError):
    code = "mode.wrong"


class PreflightFailed(ModeError):
    code = "mode.preflight_failed"  # params: reasons (list of str)


# --- ingestion (LLD §6) -------------------------------------------------------


class InsufficientMemory(IngestError):
    code = "ingest.insufficient_memory"  # params: needed_mb, available_mb (MiB, int)


class IngestCancelled(IngestError):
    code = "ingest.cancelled"


class AudioDecodeFailed(IngestError):
    code = "ingest.audio_decode"


class OutOfMemory(IngestError):
    code = "ingest.out_of_memory"


class AsrFailed(IngestError):
    code = "ingest.asr"


class EmbeddingFailed(IngestError):
    code = "ingest.embedding"


class GpuFailure(IngestError):
    code = "ingest.gpu_failure"


class WorkerCrashed(IngestError):
    code = "ingest.worker_crashed"  # params: exit_code (None: the process did not start)


class FileChanged(IngestError):
    code = "ingest.file_changed"


class SourceFileUnavailable(IngestError):
    code = "ingest.source_file"


class SourceFolderUnavailable(IngestError):
    code = "ingest.source_folder"


class ScanCancelled(IngestError):
    code = "ingest.scan_cancelled"


def from_code(code: str | None, detail: str, params: Mapping[str, Any]) -> ArdError | None:
    """The error with this ``code``, e.g. of a stored failure; None for an unknown code."""
    kinds = ArdError.__subclasses__()
    while kinds:
        kind = kinds.pop()
        if code and getattr(kind, "code", None) == code:
            error = kind(detail)
            error.params = dict(params)
            return error
        kinds += kind.__subclasses__()
    return None
