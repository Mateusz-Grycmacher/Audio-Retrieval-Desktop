"""Model registry: manifest parsing, pack checks, per-role results (LLD §5.2, HLD §8).

Packs are synthetic: small files with known bytes in `tmp_path`, a `manifest.json` written
with `json.dumps`, and neutral model ids. No network, no GPU.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ard.core.errors import ModelMissing, PackInvalid
from ard.core.models.registry import (
    MANIFEST_FORMAT,
    MANIFEST_NAME,
    MAX_MANIFEST_BYTES,
    ROLES,
    ModelEntry,
    ModelFile,
    ModelRegistry,
    ModelRole,
    PackProblem,
    RegistryReport,
    parse_manifest,
)

Doc = dict[str, Any]
Mutator = Callable[[Doc], None]

EMBEDDING_DIM = 8
MIB = 1 << 20

# Per-role synthetic content: model path inside models_dir and its files (path -> bytes).
CONTENT: dict[str, dict[str, bytes]] = {
    "asr": {"model.bin": b"asr-weights-0123456789", "sub/config.json": b'{"a": 1}'},
    "asr_light": {"model.bin": b"asr-light-weights", "vocab.txt": b"alpha\nbeta\n"},
    "embedding": {"model.onnx": b"embedding-graph-bytes", "tokenizer.json": b"{}"},
    "reranker": {"model.onnx": b"reranker-graph-bytes", "tokenizer.json": b"{ }"},
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_path(role: str) -> str:
    return f"m-{role}"


def entry_doc(role: str, files: dict[str, bytes] | None = None) -> Doc:
    files = CONTENT[role] if files is None else files
    doc: Doc = {
        "role": role,
        "id": f"test-{role}",
        "kind": "ct2" if role.startswith("asr") else "onnx",
        "precision": "float16",
        "vram_mb": 1000,
        "source": {"repo": f"org/test-{role}", "revision": "0" * 40},
        "path": model_path(role),
        "files": [
            {"path": name, "size": len(data), "sha256": sha256(data)}
            for name, data in files.items()
        ],
    }
    if role == "embedding":
        doc["dim"] = EMBEDDING_DIM
    return doc


def manifest_doc(roles: tuple[str, ...] = ROLES) -> Doc:
    return {
        "format": MANIFEST_FORMAT,
        "pack_version": "2026.1.0",
        "models": [entry_doc(role) for role in roles],
    }


def encode(doc: Any) -> bytes:
    return json.dumps(doc).encode("utf-8")


def write_manifest(models_dir: Path, doc: Any) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / MANIFEST_NAME).write_bytes(encode(doc))


def build_pack(
    models_dir: Path,
    roles: tuple[str, ...] = ROLES,
    content: dict[str, dict[str, bytes]] | None = None,
) -> Doc:
    """Writes the model files and the manifest; returns the manifest document."""
    content = CONTENT if content is None else content
    doc: Doc = {
        "format": MANIFEST_FORMAT,
        "pack_version": "2026.1.0",
        "models": [entry_doc(role, content[role]) for role in roles],
    }
    for role in roles:
        for name, data in content[role].items():
            target = models_dir / model_path(role) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    write_manifest(models_dir, doc)
    return doc


def file_of(models_dir: Path, role: str, name: str) -> Path:
    return models_dir / model_path(role) / name


def problems_of(report: RegistryReport, role: str | None) -> list[PackProblem]:
    return [p for p in report.problems if p.role == role]


def kinds(problems: list[PackProblem]) -> list[str]:
    return [p.kind for p in problems]


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    return tmp_path / "models"


@pytest.fixture
def good_pack(models_dir: Path) -> Path:
    build_pack(models_dir)
    return models_dir


# --- constants ------------------------------------------------------------------------


def test_registry_constants_match_lld() -> None:
    assert ROLES == ("asr", "asr_light", "embedding", "reranker")
    assert MANIFEST_NAME == "manifest.json"
    assert MANIFEST_FORMAT == 1
    assert MAX_MANIFEST_BYTES == 1 << 20


# --- parse_manifest: valid ------------------------------------------------------------


def test_parse_manifest_returns_pack_version_and_entry_per_role(tmp_path: Path) -> None:
    version, entries = parse_manifest(encode(manifest_doc()), tmp_path)

    assert version == "2026.1.0"
    assert set(entries) == set(ROLES)
    assert all(entries[role].role == role for role in ROLES)


def test_parse_manifest_maps_entry_fields(tmp_path: Path) -> None:
    _, entries = parse_manifest(encode(manifest_doc()), tmp_path)

    asr = entries["asr"]
    assert asr == ModelEntry(
        role="asr",
        id="test-asr",
        kind="ct2",
        precision="float16",
        vram_mb=1000,
        source_repo="org/test-asr",
        source_revision="0" * 40,
        dim=None,
        path=tmp_path / "m-asr",
        files=(
            ModelFile(
                path="model.bin",
                size=len(CONTENT["asr"]["model.bin"]),
                sha256=sha256(CONTENT["asr"]["model.bin"]),
            ),
            ModelFile(
                path="sub/config.json",
                size=len(CONTENT["asr"]["sub/config.json"]),
                sha256=sha256(CONTENT["asr"]["sub/config.json"]),
            ),
        ),
    )


def test_parse_manifest_entry_path_is_absolute_under_models_dir(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["models"][0]["path"] = "group/asr"

    _, entries = parse_manifest(encode(doc), tmp_path)

    assert entries["asr"].path == tmp_path / "group" / "asr"
    assert entries["asr"].path.is_absolute()


def test_parse_manifest_files_is_tuple(tmp_path: Path) -> None:
    _, entries = parse_manifest(encode(manifest_doc()), tmp_path)

    assert isinstance(entries["reranker"].files, tuple)


def test_parse_manifest_embedding_has_dim(tmp_path: Path) -> None:
    _, entries = parse_manifest(encode(manifest_doc()), tmp_path)

    assert entries["embedding"].dim == EMBEDDING_DIM


@pytest.mark.parametrize("role", ["asr", "asr_light", "reranker"])
def test_parse_manifest_dim_none_when_absent(tmp_path: Path, role: ModelRole) -> None:
    _, entries = parse_manifest(encode(manifest_doc()), tmp_path)

    assert entries[role].dim is None


def test_parse_manifest_dim_kept_when_given_for_other_role(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["models"][3]["dim"] = 16  # reranker

    _, entries = parse_manifest(encode(doc), tmp_path)

    assert entries["reranker"].dim == 16


def test_parse_manifest_ignores_unknown_keys(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["extra_top"] = {"x": 1}
    doc["models"][0]["extra_entry"] = [1, 2]
    doc["models"][0]["source"]["extra_source"] = "y"
    doc["models"][0]["files"][0]["extra_file"] = None

    version, entries = parse_manifest(encode(doc), tmp_path)

    assert version == "2026.1.0"
    assert entries["asr"].id == "test-asr"


def test_parse_manifest_allows_nested_file_paths(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["models"][0]["files"][0]["path"] = "a/b/c/model.bin"

    _, entries = parse_manifest(encode(doc), tmp_path)

    assert entries["asr"].files[0].path == "a/b/c/model.bin"


def test_parse_manifest_absent_role_is_not_an_error(tmp_path: Path) -> None:
    _, entries = parse_manifest(encode(manifest_doc(("asr", "embedding"))), tmp_path)

    assert set(entries) == {"asr", "embedding"}


def test_parse_manifest_accepts_exactly_max_bytes(tmp_path: Path) -> None:
    data = encode(manifest_doc())
    data = data + b" " * (MAX_MANIFEST_BYTES - len(data))
    assert len(data) == MAX_MANIFEST_BYTES

    version, _ = parse_manifest(data, tmp_path)

    assert version == "2026.1.0"


def test_parse_manifest_accepts_zero_size_file(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["models"][0]["files"][0]["size"] = 0
    doc["models"][0]["files"][0]["sha256"] = sha256(b"")

    _, entries = parse_manifest(encode(doc), tmp_path)

    assert entries["asr"].files[0].size == 0


# --- parse_manifest: rejected -----------------------------------------------------------


def test_parse_manifest_rejects_oversized(tmp_path: Path) -> None:
    data = encode(manifest_doc())
    data = data + b" " * (MAX_MANIFEST_BYTES + 1 - len(data))

    with pytest.raises(PackInvalid):
        parse_manifest(data, tmp_path)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b'{"format": 1, "pack_version": "\xff\xfe"}', id="invalid-utf8"),
        pytest.param(b"{not json", id="invalid-json"),
        pytest.param(b"", id="empty"),
        pytest.param(b"[]", id="top-list"),
        pytest.param(b'"text"', id="top-string"),
        pytest.param(b"null", id="top-null"),
        pytest.param(b"1", id="top-number"),
    ],
)
def test_parse_manifest_rejects_bad_document(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(PackInvalid):
        parse_manifest(data, tmp_path)


def _set(*keys: str | int, value: Any) -> Mutator:
    def mutate(doc: Doc) -> None:
        target: Any = doc
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value

    return mutate


def _delete(*keys: str | int) -> Mutator:
    def mutate(doc: Doc) -> None:
        target: Any = doc
        for key in keys[:-1]:
            target = target[key]
        del target[keys[-1]]

    return mutate


def _duplicate_role(doc: Doc) -> None:
    doc["models"].append(copy.deepcopy(doc["models"][0]))
    doc["models"][-1]["path"] = "other-asr"


def _shared_model_path(doc: Doc) -> None:
    doc["models"][1]["path"] = doc["models"][0]["path"]


def _file_listed_twice(doc: Doc) -> None:
    files = doc["models"][0]["files"]
    files.append(copy.deepcopy(files[0]))


ASR = ("models", 0)
EMB = ("models", 2)

REJECTED: list[Any] = [
    pytest.param(_delete("format"), id="format-missing"),
    pytest.param(_set("format", value=2), id="format-2"),
    pytest.param(_set("format", value="1"), id="format-str"),
    pytest.param(_set("format", value=True), id="format-bool"),
    pytest.param(_set("format", value=1.0), id="format-float"),
    pytest.param(_delete("pack_version"), id="pack_version-missing"),
    pytest.param(_set("pack_version", value=""), id="pack_version-empty"),
    pytest.param(_set("pack_version", value=2026), id="pack_version-int"),
    pytest.param(_set("pack_version", value=None), id="pack_version-null"),
    pytest.param(_delete("models"), id="models-missing"),
    pytest.param(_set("models", value={"asr": {}}), id="models-object"),
    pytest.param(_set("models", value="x"), id="models-str"),
    pytest.param(_set(*ASR, value="asr"), id="entry-str"),
    pytest.param(_set(*ASR, value=None), id="entry-null"),
    pytest.param(_set(*ASR, "role", value="vision"), id="role-unknown"),
    pytest.param(_delete(*ASR, "role"), id="role-missing"),
    pytest.param(_duplicate_role, id="role-duplicate"),
    pytest.param(_set(*ASR, "kind", value="gguf"), id="kind-unknown"),
    pytest.param(_delete(*ASR, "kind"), id="kind-missing"),
    pytest.param(_set(*ASR, "id", value=""), id="id-empty"),
    pytest.param(_delete(*ASR, "id"), id="id-missing"),
    pytest.param(_set(*ASR, "precision", value=""), id="precision-empty"),
    pytest.param(_set(*ASR, "source", value="org/test-asr"), id="source-str"),
    pytest.param(_delete(*ASR, "source"), id="source-missing"),
    pytest.param(_set(*ASR, "source", "repo", value=""), id="source-repo-empty"),
    pytest.param(_set(*ASR, "source", "revision", value=""), id="source-revision-empty"),
    pytest.param(_delete(*ASR, "source", "revision"), id="source-revision-missing"),
    pytest.param(_set(*ASR, "vram_mb", value=0), id="vram-0"),
    pytest.param(_set(*ASR, "vram_mb", value=-1), id="vram-negative"),
    pytest.param(_set(*ASR, "vram_mb", value=True), id="vram-bool"),
    pytest.param(_set(*ASR, "vram_mb", value=1.5), id="vram-float"),
    pytest.param(_set(*ASR, "vram_mb", value="4600"), id="vram-str"),
    pytest.param(_delete(*ASR, "vram_mb"), id="vram-missing"),
    pytest.param(_set(*EMB, "dim", value=0), id="dim-0"),
    pytest.param(_set(*EMB, "dim", value=True), id="dim-bool"),
    pytest.param(_set(*EMB, "dim", value=-8), id="dim-negative"),
    pytest.param(_set(*EMB, "dim", value="8"), id="dim-str"),
    pytest.param(_delete(*EMB, "dim"), id="embedding-without-dim"),
    pytest.param(_set(*ASR, "dim", value=0), id="dim-0-on-asr"),
    pytest.param(_shared_model_path, id="models-share-path"),
    pytest.param(_file_listed_twice, id="file-listed-twice"),
    pytest.param(_set(*ASR, "files", value=[]), id="files-empty"),
    pytest.param(_set(*ASR, "files", value="model.bin"), id="files-str"),
    pytest.param(_set(*ASR, "files", 0, value="model.bin"), id="file-entry-str"),
    pytest.param(_set(*ASR, "files", 0, "size", value=-1), id="size-negative"),
    pytest.param(_set(*ASR, "files", 0, "size", value=True), id="size-bool"),
    pytest.param(_set(*ASR, "files", 0, "size", value="1"), id="size-str"),
    pytest.param(_set(*ASR, "files", 0, "size", value=1.5), id="size-float"),
    pytest.param(_delete(*ASR, "files", 0, "size"), id="size-missing"),
    pytest.param(_set(*ASR, "files", 0, "sha256", value="A" * 64), id="sha-uppercase"),
    pytest.param(_set(*ASR, "files", 0, "sha256", value="a" * 63), id="sha-63"),
    pytest.param(_set(*ASR, "files", 0, "sha256", value="a" * 65), id="sha-65"),
    pytest.param(_set(*ASR, "files", 0, "sha256", value="g" * 64), id="sha-non-hex"),
    pytest.param(_delete(*ASR, "files", 0, "sha256"), id="sha-missing"),
]


@pytest.mark.parametrize("mutate", REJECTED)
def test_parse_manifest_rejects_invalid_field(tmp_path: Path, mutate: Mutator) -> None:
    doc = manifest_doc()
    mutate(doc)

    with pytest.raises(PackInvalid):
        parse_manifest(encode(doc), tmp_path)


UNSAFE_PATHS = [
    "",
    "/abs",
    "../x",
    "a/../b",
    "a//b",
    "a/",
    "./a",
    "a/./b",
    "a\\b",
    "C:/x",
    "C:x",
    "//server/share",
    "a:b",
    ".",
    "..",
    "a\x00b",
    "a\nb",
    "\ud800.bin",
    "CON",
    "nul.onnx",
    "com1.txt",
    "model.bin.",
    "model.bin ",
    "a<b",
    "a|b",
    "a?b",
    "a*b",
    'a"b',
]


@pytest.mark.parametrize("path", UNSAFE_PATHS)
def test_parse_manifest_rejects_unsafe_model_path(tmp_path: Path, path: str) -> None:
    doc = manifest_doc()
    doc["models"][0]["path"] = path

    with pytest.raises(PackInvalid):
        parse_manifest(encode(doc), tmp_path)


@pytest.mark.parametrize("path", UNSAFE_PATHS)
def test_parse_manifest_rejects_unsafe_file_path(tmp_path: Path, path: str) -> None:
    doc = manifest_doc()
    doc["models"][0]["files"][0]["path"] = path

    with pytest.raises(PackInvalid):
        parse_manifest(encode(doc), tmp_path)


def test_parse_manifest_error_detail_is_set(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["format"] = 2

    with pytest.raises(PackInvalid) as excinfo:
        parse_manifest(encode(doc), tmp_path)

    assert excinfo.value.detail


# --- RegistryReport ---------------------------------------------------------------------


def test_report_ok_and_usable_without_problems() -> None:
    report = RegistryReport(pack_version="1", full=False, cancelled=False, problems=())

    assert report.ok
    assert report.manifest_ok
    assert all(report.usable(role) for role in ROLES)


def test_report_not_ok_with_role_problem() -> None:
    problem = PackProblem(kind="file_missing", role="asr", detail="m-asr/model.bin")
    report = RegistryReport(pack_version="1", full=False, cancelled=False, problems=(problem,))

    assert not report.ok
    assert report.manifest_ok
    assert not report.usable("asr")
    assert report.usable("embedding")


@pytest.mark.parametrize("kind", ["manifest_missing", "manifest_invalid"])
def test_report_manifest_problem_makes_every_role_unusable(kind: Any) -> None:
    problem = PackProblem(kind=kind, role=None, detail="x")
    report = RegistryReport(pack_version=None, full=False, cancelled=False, problems=(problem,))

    assert not report.ok
    assert not report.manifest_ok
    assert not any(report.usable(role) for role in ROLES)


# --- ModelRegistry.check: good pack -----------------------------------------------------


@pytest.mark.parametrize("full", [False, True])
def test_check_good_pack_is_ok(good_pack: Path, full: bool) -> None:
    report = ModelRegistry(good_pack).check(full=full)

    assert report.ok
    assert report.manifest_ok
    assert report.problems == ()
    assert report.pack_version == "2026.1.0"
    assert report.full is full
    assert report.cancelled is False
    assert all(report.usable(role) for role in ROLES)


def test_check_default_is_quick(good_pack: Path) -> None:
    assert ModelRegistry(good_pack).check().full is False


# --- ModelRegistry.check: manifest problems ---------------------------------------------


def test_check_missing_manifest(models_dir: Path) -> None:
    build_pack(models_dir)
    (models_dir / MANIFEST_NAME).unlink()

    report = ModelRegistry(models_dir).check()

    assert "manifest_missing" in kinds(list(report.problems))
    assert all(p.role is None for p in report.problems if p.kind == "manifest_missing")
    assert report.pack_version is None
    assert not report.manifest_ok
    assert not any(report.usable(role) for role in ROLES)


def test_check_missing_models_dir(tmp_path: Path) -> None:
    report = ModelRegistry(tmp_path / "does-not-exist").check()

    assert "manifest_missing" in kinds(list(report.problems))
    assert not any(report.usable(role) for role in ROLES)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"{broken", id="not-json"),
        pytest.param(json.dumps({"format": 2}).encode(), id="wrong-format"),
    ],
)
def test_check_invalid_manifest(models_dir: Path, data: bytes) -> None:
    build_pack(models_dir)
    (models_dir / MANIFEST_NAME).write_bytes(data)

    report = ModelRegistry(models_dir).check()

    invalid = [p for p in report.problems if p.kind == "manifest_invalid"]
    assert len(invalid) == 1
    assert invalid[0].role is None
    assert invalid[0].detail
    assert report.pack_version is None
    assert not report.manifest_ok
    assert not any(report.usable(role) for role in ROLES)


def test_check_manifest_that_is_a_directory_is_not_usable(models_dir: Path) -> None:
    models_dir.mkdir(parents=True)
    (models_dir / MANIFEST_NAME).mkdir()

    report = ModelRegistry(models_dir).check()

    assert not report.manifest_ok
    assert not any(report.usable(role) for role in ROLES)


# --- ModelRegistry.check: role and file problems ----------------------------------------


def test_check_role_missing_only_affects_that_role(models_dir: Path) -> None:
    build_pack(models_dir, roles=("asr", "embedding", "reranker"))

    report = ModelRegistry(models_dir).check()

    assert report.manifest_ok
    assert kinds(problems_of(report, "asr_light")) == ["role_missing"]
    assert len(report.problems) == 1
    assert not report.usable("asr_light")
    assert all(report.usable(role) for role in ("asr", "embedding", "reranker"))


def test_check_missing_file_affects_only_its_role(good_pack: Path) -> None:
    file_of(good_pack, "embedding", "tokenizer.json").unlink()

    report = ModelRegistry(good_pack).check()

    assert kinds(problems_of(report, "embedding")) == ["file_missing"]
    assert len(report.problems) == 1
    assert not report.usable("embedding")
    assert all(report.usable(role) for role in ("asr", "asr_light", "reranker"))


@pytest.mark.parametrize("full", [False, True])
def test_check_missing_file_reported_once(good_pack: Path, full: bool) -> None:
    file_of(good_pack, "asr", "model.bin").unlink()

    report = ModelRegistry(good_pack).check(full=full)

    assert kinds(list(report.problems)) == ["file_missing"]


def test_check_missing_model_directory(good_pack: Path) -> None:
    for name in CONTENT["reranker"]:
        file_of(good_pack, "reranker", name).unlink()
    (good_pack / model_path("reranker")).rmdir()

    report = ModelRegistry(good_pack).check()

    assert set(kinds(problems_of(report, "reranker"))) == {"file_missing"}
    assert not report.usable("reranker")
    assert report.usable("asr")


def test_check_directory_in_place_of_file(good_pack: Path) -> None:
    target = file_of(good_pack, "asr", "model.bin")
    target.unlink()
    target.mkdir()

    report = ModelRegistry(good_pack).check()

    assert kinds(problems_of(report, "asr")) == ["file_missing"]
    assert not report.usable("asr")


@pytest.mark.parametrize("full", [False, True])
def test_check_size_mismatch(good_pack: Path, full: bool) -> None:
    target = file_of(good_pack, "reranker", "model.onnx")
    target.write_bytes(target.read_bytes() + b"x")

    report = ModelRegistry(good_pack).check(full=full)

    # Only the first failing check per file: no hash_mismatch on top of size_mismatch.
    assert kinds(problems_of(report, "reranker")) == ["size_mismatch"]
    assert len(report.problems) == 1
    assert not report.usable("reranker")


def _flip_first_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.write_bytes(bytes(data))


def test_quick_check_does_not_detect_same_size_change(good_pack: Path) -> None:
    _flip_first_byte(file_of(good_pack, "asr_light", "model.bin"))

    report = ModelRegistry(good_pack).check(full=False)

    assert report.ok


def test_full_check_detects_same_size_change(good_pack: Path) -> None:
    _flip_first_byte(file_of(good_pack, "asr_light", "model.bin"))

    report = ModelRegistry(good_pack).check(full=True)

    assert kinds(problems_of(report, "asr_light")) == ["hash_mismatch"]
    assert len(report.problems) == 1
    assert not report.usable("asr_light")
    assert report.usable("asr")


def test_full_check_detects_change_in_multi_block_file(models_dir: Path) -> None:
    content = copy.deepcopy(CONTENT)
    big = bytes(range(256)) * (3 * MIB // 256 + 7)  # spans several 1 MiB blocks
    content["asr"]["model.bin"] = big
    build_pack(models_dir, content=content)
    target = file_of(models_dir, "asr", "model.bin")
    data = bytearray(big)
    data[2 * MIB + 3] ^= 0x01
    target.write_bytes(bytes(data))

    report = ModelRegistry(models_dir).check(full=True)

    assert kinds(problems_of(report, "asr")) == ["hash_mismatch"]


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


@pytest.mark.parametrize("full", [False, True])
def test_check_symlink_outside_models_dir_is_missing(
    good_pack: Path, tmp_path: Path, full: bool
) -> None:
    target = file_of(good_pack, "asr", "model.bin")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(target.read_bytes())  # same size and content
    target.unlink()
    _symlink_or_skip(target, outside)

    report = ModelRegistry(good_pack).check(full=full)

    assert kinds(problems_of(report, "asr")) == ["file_missing"]
    assert not report.usable("asr")


def test_check_problem_detail_uses_relative_paths(good_pack: Path) -> None:
    file_of(good_pack, "asr", "sub/config.json").unlink()

    report = ModelRegistry(good_pack).check()

    (problem,) = report.problems
    assert problem.detail
    assert str(good_pack) not in problem.detail


# --- progress ---------------------------------------------------------------------------


@pytest.mark.parametrize("full", [False, True])
def test_check_progress_non_decreasing_and_ends_at_one(good_pack: Path, full: bool) -> None:
    values: list[float] = []

    ModelRegistry(good_pack).check(full=full, progress=values.append)

    assert values
    assert all(0.0 <= v <= 1.0 for v in values)
    assert values == sorted(values)
    assert values[-1] == 1.0


def test_check_progress_ends_at_one_for_zero_byte_pack(models_dir: Path) -> None:
    content = {role: dict.fromkeys(files, b"") for role, files in CONTENT.items()}
    build_pack(models_dir, content=content)
    values: list[float] = []

    report = ModelRegistry(models_dir).check(full=True, progress=values.append)

    assert report.ok
    assert values
    assert values == sorted(values)
    assert values[-1] == 1.0


# --- cancel -----------------------------------------------------------------------------


def test_check_cancelled_before_start(good_pack: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    registry = ModelRegistry(good_pack)

    report = registry.check(full=True, cancel=cancel)

    assert report.cancelled is True
    assert registry.last_report is None


def test_cancelled_check_keeps_previous_report(good_pack: Path) -> None:
    registry = ModelRegistry(good_pack)
    first = registry.check()
    cancel = threading.Event()
    cancel.set()

    report = registry.check(full=True, cancel=cancel)

    assert report.cancelled is True
    assert registry.last_report is first


def test_check_cancelled_from_progress_callback(models_dir: Path) -> None:
    content = copy.deepcopy(CONTENT)
    content["asr"]["model.bin"] = b"\x00" * (3 * MIB)  # several blocks
    build_pack(models_dir, content=content)
    cancel = threading.Event()
    calls: list[float] = []

    def progress(value: float) -> None:
        calls.append(value)
        cancel.set()

    registry = ModelRegistry(models_dir)
    report = registry.check(full=True, progress=progress, cancel=cancel)

    assert report.cancelled is True
    assert registry.last_report is None


# --- last_report ------------------------------------------------------------------------


def test_last_report_none_initially(good_pack: Path) -> None:
    assert ModelRegistry(good_pack).last_report is None


def test_last_report_set_after_complete_check(good_pack: Path) -> None:
    registry = ModelRegistry(good_pack)

    report = registry.check()

    assert registry.last_report is report


def test_last_report_replaced_by_newer_check(good_pack: Path) -> None:
    registry = ModelRegistry(good_pack)
    registry.check()

    second = registry.check(full=True)

    assert registry.last_report is second


# --- model(role) ------------------------------------------------------------------------


def test_model_returns_entry(good_pack: Path) -> None:
    _, expected = parse_manifest((good_pack / MANIFEST_NAME).read_bytes(), good_pack)
    registry = ModelRegistry(good_pack)
    registry.check()

    assert registry.model("embedding") == expected["embedding"]


def test_model_runs_quick_check_when_no_report(good_pack: Path) -> None:
    registry = ModelRegistry(good_pack)

    entry = registry.model("asr")

    assert entry.id == "test-asr"
    assert registry.last_report is not None
    assert registry.last_report.full is False


def test_model_raises_model_missing_for_absent_role(models_dir: Path) -> None:
    build_pack(models_dir, roles=("asr", "embedding", "reranker"))
    registry = ModelRegistry(models_dir)

    with pytest.raises(ModelMissing) as excinfo:
        registry.model("asr_light")

    assert excinfo.value.params["role"] == "asr_light"
    assert registry.model("asr").id == "test-asr"


def test_model_raises_model_missing_for_broken_role(good_pack: Path) -> None:
    file_of(good_pack, "reranker", "model.onnx").unlink()
    registry = ModelRegistry(good_pack)

    with pytest.raises(ModelMissing) as excinfo:
        registry.model("reranker")

    assert excinfo.value.params["role"] == "reranker"
    assert excinfo.value.detail
    assert registry.model("embedding").dim == EMBEDDING_DIM


def test_model_raises_pack_invalid_when_manifest_missing(models_dir: Path) -> None:
    build_pack(models_dir)
    (models_dir / MANIFEST_NAME).unlink()

    with pytest.raises(PackInvalid):
        ModelRegistry(models_dir).model("asr")


def test_model_raises_pack_invalid_when_manifest_invalid(models_dir: Path) -> None:
    build_pack(models_dir)
    (models_dir / MANIFEST_NAME).write_bytes(b"{broken")

    with pytest.raises(PackInvalid) as excinfo:
        ModelRegistry(models_dir).model("asr")

    assert excinfo.value.detail


def test_model_uses_last_report_until_check_rerun(good_pack: Path) -> None:
    target = file_of(good_pack, "asr", "model.bin")
    data = target.read_bytes()
    target.unlink()
    registry = ModelRegistry(good_pack)
    registry.check()
    target.write_bytes(data)  # fixed on disk, but no new check yet

    with pytest.raises(ModelMissing):
        registry.model("asr")


def test_model_works_after_pack_fixed_and_check_rerun(good_pack: Path) -> None:
    target = file_of(good_pack, "asr", "model.bin")
    data = target.read_bytes()
    target.unlink()
    registry = ModelRegistry(good_pack)
    with pytest.raises(ModelMissing):
        registry.model("asr")

    target.write_bytes(data)
    registry.check()

    assert registry.model("asr").id == "test-asr"


# --- pack_version -----------------------------------------------------------------------


def test_pack_version_on_good_pack(good_pack: Path) -> None:
    assert ModelRegistry(good_pack).pack_version == "2026.1.0"


def test_pack_version_raises_pack_invalid_when_manifest_missing(models_dir: Path) -> None:
    models_dir.mkdir(parents=True)

    with pytest.raises(PackInvalid):
        _ = ModelRegistry(models_dir).pack_version


def test_pack_version_raises_pack_invalid_when_manifest_invalid(models_dir: Path) -> None:
    write_manifest(models_dir, {"format": MANIFEST_FORMAT, "pack_version": ""})

    with pytest.raises(PackInvalid):
        _ = ModelRegistry(models_dir).pack_version


# --- review fixes: untrusted manifest edge cases ---------------------------------------


def test_parse_manifest_rejects_deep_nesting(tmp_path: Path) -> None:
    data = b"[" * 200_000

    with pytest.raises(PackInvalid):
        parse_manifest(data, tmp_path)


def test_check_deep_nesting_is_manifest_invalid(models_dir: Path) -> None:
    models_dir.mkdir(parents=True)
    (models_dir / MANIFEST_NAME).write_bytes(b"[" * 200_000)

    report = ModelRegistry(models_dir).check()

    assert kinds(list(report.problems)) == ["manifest_invalid"]


@pytest.mark.parametrize("path", ["a\x00b", "\ud800.bin"])
def test_check_never_raises_on_unencodable_file_path(models_dir: Path, path: str) -> None:
    doc = build_pack(models_dir)
    doc["models"][0]["files"][0]["path"] = path
    write_manifest(models_dir, doc)

    report = ModelRegistry(models_dir).check(full=True)

    assert not report.manifest_ok


def test_parse_manifest_rejects_case_alias_files(tmp_path: Path) -> None:
    doc = manifest_doc()
    first = doc["models"][0]["files"][0]
    doc["models"][0]["files"].append(dict(first, path=first["path"].upper()))

    with pytest.raises(PackInvalid):
        parse_manifest(encode(doc), tmp_path)


def test_parse_manifest_rejects_case_alias_model_paths(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["models"][1]["path"] = doc["models"][0]["path"].upper()

    with pytest.raises(PackInvalid):
        parse_manifest(encode(doc), tmp_path)


def test_parse_manifest_rejects_nested_model_paths(tmp_path: Path) -> None:
    doc = manifest_doc()
    doc["models"][1]["path"] = doc["models"][0]["path"] + "/inner"

    with pytest.raises(PackInvalid):
        parse_manifest(encode(doc), tmp_path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_check_manifest_fifo_is_invalid_without_blocking(models_dir: Path) -> None:
    models_dir.mkdir(parents=True)
    os.mkfifo(models_dir / MANIFEST_NAME)

    report = ModelRegistry(models_dir).check()

    assert kinds(list(report.problems)) == ["manifest_invalid"]


def test_model_waits_for_running_check_instead_of_racing(models_dir: Path) -> None:
    build_pack(models_dir)
    target = file_of(models_dir, "embedding", next(iter(CONTENT["embedding"])))
    data = target.read_bytes()
    target.write_bytes(bytes([data[0] ^ 0xFF]) + data[1:])  # same size, other hash
    registry = ModelRegistry(models_dir)
    started = threading.Event()
    release = threading.Event()

    def hold(_: float) -> None:
        started.set()
        release.wait(5)

    full = threading.Thread(target=lambda: registry.check(full=True, progress=hold))
    full.start()
    assert started.wait(5)
    outcome: list[object] = []

    def ask() -> None:
        try:
            outcome.append(registry.model("embedding"))
        except ModelMissing as exc:
            outcome.append(exc)

    asker = threading.Thread(target=ask)
    asker.start()
    time.sleep(0.2)
    release.set()
    full.join(5)
    asker.join(5)

    assert len(outcome) == 1
    assert isinstance(outcome[0], ModelMissing)
