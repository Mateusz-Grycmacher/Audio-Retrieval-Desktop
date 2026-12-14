"""ArdError hierarchy and user-facing error messages (LLD §9.1, §9.2, §4.7)."""

from __future__ import annotations

import pickle
import re
import string
from typing import ClassVar

import pytest

from ard.core import errors
from ard.core.errors import ArdError
from ard.ui import strings

CODE_RE = re.compile(r"^[a-z]+\.[a-z_]+$")

# (leaf class name, category base name, code, allowed message placeholders)
LEAF_TABLE: list[tuple[str, str, str, frozenset[str]]] = [
    ("ConfigSaveFailed", "ConfigError", "config.save_failed", frozenset({"path"})),
    ("InvalidRelPath", "PathError", "path.invalid", frozenset()),
    ("PathOutsideRoot", "PathError", "path.outside_root", frozenset()),
    ("CudaLibsUnavailable", "PlatformError", "platform.cuda_libs", frozenset()),
    ("NotAnArdDatabase", "DbError", "db.not_ard", frozenset()),
    ("SchemaTooNew", "DbError", "db.schema_too_new", frozenset({"found", "supported"})),
    ("EmbeddingMismatch", "DbError", "db.embedding_mismatch", frozenset({"local", "other"})),
    ("CorruptDatabase", "DbError", "db.corrupt", frozenset()),
    ("DbLocked", "DbError", "db.locked", frozenset({"path"})),
    ("DbDiskFull", "DbError", "db.disk_full", frozenset()),
    ("DbBusy", "DbError", "db.busy", frozenset()),
    ("DbReadOnly", "DbError", "db.read_only", frozenset()),
    ("StalePlan", "DbError", "db.stale_plan", frozenset()),
    (
        "InvalidTransition",
        "DbError",
        "db.invalid_transition",
        frozenset({"recording_id", "status"}),
    ),
    ("ModelMissing", "ModelError", "model.missing", frozenset({"role"})),
    ("PackInvalid", "ModelError", "model.pack_invalid", frozenset()),
    ("ModelInitFailed", "ModelError", "model.init_failed", frozenset()),
    ("WrongMode", "ModeError", "mode.wrong", frozenset()),
    ("PreflightFailed", "ModeError", "mode.preflight_failed", frozenset({"reasons"})),
    ("AudioDecodeFailed", "IngestError", "ingest.audio_decode", frozenset()),
    ("OutOfMemory", "IngestError", "ingest.out_of_memory", frozenset()),
    ("AsrFailed", "IngestError", "ingest.asr", frozenset()),
    ("EmbeddingFailed", "IngestError", "ingest.embedding", frozenset()),
    ("GpuFailure", "IngestError", "ingest.gpu_failure", frozenset()),
    ("FileChanged", "IngestError", "ingest.file_changed", frozenset()),
    ("SourceFileUnavailable", "IngestError", "ingest.source_file", frozenset()),
    ("SourceFolderUnavailable", "IngestError", "ingest.source_folder", frozenset()),
    ("ScanCancelled", "IngestError", "ingest.scan_cancelled", frozenset()),
    (
        "InsufficientMemory",
        "IngestError",
        "ingest.insufficient_memory",
        frozenset({"needed_mb", "available_mb"}),
    ),
    ("IngestCancelled", "IngestError", "ingest.cancelled", frozenset()),
    ("WorkerCrashed", "IngestError", "ingest.worker_crashed", frozenset({"exit_code"})),
]

CATEGORY_NAMES = [
    "ConfigError",
    "PathError",
    "PlatformError",
    "DbError",
    "ModelError",
    "ModeError",
    "IngestError",
]


def _all_subclasses(cls: type) -> list[type]:
    found: list[type] = []
    sub: type
    for sub in cls.__subclasses__():
        found.append(sub)
        found.extend(_all_subclasses(sub))
    return found


def _leaf_classes() -> list[type[ArdError]]:
    """Leaf ArdError subclasses defined in ard.core.errors (ignores test-local subclasses)."""
    return [
        cls
        for cls in _all_subclasses(ArdError)
        if cls.__module__ == errors.__name__ and not cls.__subclasses__()
    ]


# --- hierarchy and codes -----------------------------------------------------


@pytest.mark.parametrize("name", CATEGORY_NAMES)
def test_errors_category_base_is_ard_error(name: str) -> None:
    assert issubclass(getattr(errors, name), ArdError)


@pytest.mark.parametrize(("name", "base", "code", "_placeholders"), LEAF_TABLE)
def test_errors_leaf_has_category_and_code(
    name: str, base: str, code: str, _placeholders: frozenset[str]
) -> None:
    cls = getattr(errors, name)
    assert issubclass(cls, getattr(errors, base))
    assert getattr(cls, "code", None) == code


def test_errors_discovered_leaves_match_contract_table() -> None:
    assert {cls.__name__ for cls in _leaf_classes()} == {row[0] for row in LEAF_TABLE}


def test_errors_every_leaf_has_wellformed_code() -> None:
    bad = {
        cls.__name__: getattr(cls, "code", None)
        for cls in _leaf_classes()
        if not CODE_RE.match(getattr(cls, "code", "") or "")
    }
    assert bad == {}


def test_errors_leaf_codes_are_unique() -> None:
    codes = [getattr(cls, "code", None) for cls in _leaf_classes()]
    assert len(codes) == len(set(codes))
    assert None not in codes


@pytest.mark.parametrize("name", ["InvalidRelPath", "PathOutsideRoot"])
def test_errors_path_errors_are_value_errors(name: str) -> None:
    cls = getattr(errors, name)
    assert issubclass(cls, ValueError)
    assert issubclass(cls, errors.PathError)


def test_errors_schema_too_new_is_db_error() -> None:
    assert issubclass(errors.SchemaTooNew, errors.DbError)


def test_errors_invalid_transition_is_db_error_with_code() -> None:
    cls = errors.InvalidTransition
    assert issubclass(cls, errors.DbError)
    assert cls.code == "db.invalid_transition"


def test_errors_invalid_transition_pickles_with_params() -> None:
    err = errors.InvalidTransition("recording 7 is done", recording_id=7, status="done")
    back = pickle.loads(pickle.dumps(err))  # noqa: S301 (own object, round trip)
    assert type(back) is errors.InvalidTransition
    assert back.detail == "recording 7 is done"
    assert back.params == {"recording_id": 7, "status": "done"}


# --- instance attributes and str() -------------------------------------------


def test_ard_error_stores_detail_and_params() -> None:
    err = errors.SchemaTooNew("db schema 7 > 5", found=7, supported=5)
    assert err.detail == "db schema 7 > 5"
    assert err.params == {"found": 7, "supported": 5}


def test_ard_error_defaults_to_empty_detail_and_params() -> None:
    err = errors.StalePlan()
    assert err.detail == ""
    assert err.params == {}


def test_ard_error_str_returns_detail() -> None:
    assert str(errors.CorruptDatabase("page 12 checksum mismatch")) == "page 12 checksum mismatch"


def test_ard_error_str_returns_code_when_detail_empty() -> None:
    assert str(errors.WrongMode()) == "mode.wrong"


def test_ard_error_is_catchable_as_exception() -> None:
    with pytest.raises(errors.DbError):
        raise errors.DbLocked("locked by another instance", path="x.db")


# --- user-facing messages (ard.ui.strings) -----------------------------------


@pytest.mark.parametrize("code", [row[2] for row in LEAF_TABLE])
def test_strings_has_message_for_every_contract_code(code: str) -> None:
    assert strings.ERROR_MESSAGES.get(code, "").strip() != ""


def test_strings_has_message_for_every_discovered_leaf_code() -> None:
    missing = [
        cls.__name__
        for cls in _leaf_classes()
        if not strings.ERROR_MESSAGES.get(getattr(cls, "code", ""), "").strip()
    ]
    assert missing == []


@pytest.mark.parametrize(("_name", "_base", "code", "allowed"), LEAF_TABLE)
def test_strings_message_placeholders_are_declared_params(
    _name: str, _base: str, code: str, allowed: frozenset[str]
) -> None:
    assert code in strings.ERROR_MESSAGES
    template = strings.ERROR_MESSAGES[code]
    used = {field for _, field, _, _ in string.Formatter().parse(template) if field is not None}
    assert used <= allowed


def test_strings_generic_message_is_non_empty() -> None:
    assert strings.ERROR_GENERIC.strip() != ""


def test_error_message_substitutes_params() -> None:
    msg = strings.error_message(errors.SchemaTooNew("too new", found=317, supported=291))
    assert "317" in msg
    assert "291" in msg
    assert "{" not in msg


def test_error_message_substitutes_string_params() -> None:
    msg = strings.error_message(errors.ModelMissing("no reranker", role="xq_role_marker"))
    assert "xq_role_marker" in msg


def test_error_message_without_params_returns_template() -> None:
    assert strings.error_message(errors.StalePlan()) == strings.ERROR_MESSAGES["db.stale_plan"]


def test_error_message_missing_placeholder_param_falls_back_to_template() -> None:
    msg = strings.error_message(errors.SchemaTooNew("too new"))
    assert msg == strings.ERROR_MESSAGES["db.schema_too_new"]


def test_error_message_partial_params_falls_back_to_template() -> None:
    msg = strings.error_message(errors.SchemaTooNew("too new", found=317))
    assert msg == strings.ERROR_MESSAGES["db.schema_too_new"]


def test_error_message_unknown_code_returns_generic() -> None:
    class _UnknownError(ArdError):
        code: ClassVar[str] = "test.unknown_code"

    assert "test.unknown_code" not in strings.ERROR_MESSAGES
    assert strings.error_message(_UnknownError("whatever", x=1)) == strings.ERROR_GENERIC


@pytest.mark.parametrize("cls", _leaf_classes(), ids=lambda c: c.__name__)
def test_errors_survive_pickle_across_process_boundary(cls: type[ArdError]) -> None:
    """Errors cross the spawned worker boundary (LLD §6.1), so they must unpickle intact."""
    err = cls("disk read failed", found=3, reasons=["a", "b"])
    back = pickle.loads(pickle.dumps(err))  # noqa: S301 (own object, round trip)
    assert type(back) is cls
    assert back.detail == "disk read failed"
    assert back.params == {"found": 3, "reasons": ["a", "b"]}


def test_error_message_insufficient_memory_names_both_values() -> None:
    msg = strings.error_message(
        errors.InsufficientMemory("no room", needed_mb=1767, available_mb=912)
    )
    assert "1767" in msg
    assert "912" in msg
    assert "{" not in msg


def test_from_code_gives_the_class_with_detail_and_params() -> None:
    error = errors.from_code("ingest.audio_decode", "cannot open", {"a": 1})
    assert type(error) is errors.AudioDecodeFailed
    assert (error.detail, error.params) == ("cannot open", {"a": 1})


@pytest.mark.parametrize("code", [None, "", "ingest.unknown"])
def test_from_code_unknown_gives_none(code: str | None) -> None:
    assert errors.from_code(code, "x", {}) is None
