"""Relative paths: RelPath, normalize_rel, to_rel, to_abs, session_of (LLD §3.1, HLD §4.2).

Covers the "Portable paths" invariant: NFC, `/` separators, round trip
to_rel -> to_abs, no escape from the root folder.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path, PureWindowsPath

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ard.core import errors, paths
from ard.core.paths import (
    InvalidRelPath,
    PathOutsideRoot,
    RelPath,
    normalize_rel,
    session_of,
    to_abs,
    to_rel,
)

# Synthetic Polish names (pangram-style letters only, no real content).
NFC_FILE = unicodedata.normalize("NFC", "Zażółć gęślą jaźń.avi")
NFD_FILE = unicodedata.normalize("NFD", NFC_FILE)
NFC_SESSION = unicodedata.normalize("NFC", "Sesja źródłowa 1")
NFD_SESSION = unicodedata.normalize("NFD", NFC_SESSION)


def _make_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


# --- re-exported errors ---------------------------------------------------------


def test_paths_reexports_error_classes_from_errors_module() -> None:
    assert paths.InvalidRelPath is errors.InvalidRelPath
    assert paths.PathOutsideRoot is errors.PathOutsideRoot


# --- normalize_rel: valid input -------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("S/f.avi", "S/f.avi"),
        ("Sesja 1/Wykład 2.avi", "Sesja 1/Wykład 2.avi"),
        ("S/sub/deeper/f.avi", "S/sub/deeper/f.avi"),
    ],
)
def test_normalize_rel_accepts_valid_paths_unchanged(raw: str, expected: str) -> None:
    result = normalize_rel(raw)
    assert result == expected
    assert isinstance(result, str)


@pytest.mark.parametrize(
    "raw",
    [
        f"{NFD_SESSION}/{NFD_FILE}",
        f"{NFC_SESSION}/{NFD_FILE}",
        f"{NFD_SESSION}/{NFC_FILE}",
        f"{NFC_SESSION}/{NFC_FILE}",
    ],
    ids=["nfd-nfd", "nfc-nfd", "nfd-nfc", "nfc-nfc"],
)
def test_normalize_rel_nfd_and_nfc_input_give_same_nfc_relpath(raw: str) -> None:
    result = normalize_rel(raw)
    assert result == f"{NFC_SESSION}/{NFC_FILE}"
    assert unicodedata.is_normalized("NFC", result)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("S\\f.avi", "S/f.avi"),
        ("S\\sub\\f.avi", "S/sub/f.avi"),
        ("S\\sub/f.avi", "S/sub/f.avi"),
        (f"{NFD_SESSION}\\{NFD_FILE}", f"{NFC_SESSION}/{NFC_FILE}"),
    ],
)
def test_normalize_rel_converts_backslashes_to_slashes(raw: str, expected: str) -> None:
    assert normalize_rel(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "S/f.avi",
        "S\\sub\\f.avi",
        f"{NFD_SESSION}/{NFD_FILE}",
        "Sesja 1/a/b/c/Wykład.avi",
    ],
)
def test_normalize_rel_is_idempotent(raw: str) -> None:
    once = normalize_rel(raw)
    assert normalize_rel(once) == once


# --- normalize_rel: invalid input -----------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        # leading separator
        pytest.param("/S/f.avi", id="leading-slash"),
        pytest.param("\\S\\f.avi", id="leading-backslash"),
        # drive letters
        pytest.param("C:/x/y", id="drive-upper-slash"),
        pytest.param("c:\\x\\y", id="drive-lower-backslash"),
        pytest.param("D:\\Sesja\\f.avi", id="drive-backslash"),
        pytest.param("C:x/y", id="drive-relative"),
        # UNC-like
        pytest.param("//server/x/y", id="unc-slash"),
        pytest.param("\\\\server\\x\\y", id="unc-backslash"),
        # empty segments
        pytest.param("a//b", id="empty-segment"),
        pytest.param("a\\\\b", id="empty-segment-backslash"),
        pytest.param("S//sub/f.avi", id="empty-segment-nested"),
        # dot segments
        pytest.param("./S/f.avi", id="dot-first"),
        pytest.param("S/./f.avi", id="dot-middle"),
        pytest.param("S/f.avi/.", id="dot-last"),
        pytest.param("../S/f.avi", id="dotdot-first"),
        pytest.param("S/../f.avi", id="dotdot-middle"),
        pytest.param("S/sub/..", id="dotdot-last"),
        pytest.param("S\\..\\..\\f.avi", id="dotdot-backslash"),
        # trailing separator
        pytest.param("S/f.avi/", id="trailing-slash"),
        pytest.param("S\\f.avi\\", id="trailing-backslash"),
        # fewer than two segments
        pytest.param("f.avi", id="single-segment"),
        pytest.param("", id="empty"),
        pytest.param("/", id="only-slash"),
        pytest.param("S/", id="single-segment-trailing-slash"),
    ],
)
def test_normalize_rel_rejects_invalid_form(raw: str) -> None:
    with pytest.raises(InvalidRelPath):
        normalize_rel(raw)


# --- to_rel ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "parts",
    [
        ("S", "f.avi"),
        (NFC_SESSION, NFC_FILE),
        ("Sesja 2", "dzień 1", "część druga", "Wykład ąę.avi"),
    ],
    ids=["simple", "polish-spaces", "nested"],
)
def test_to_rel_then_to_abs_round_trips_on_real_files(
    tmp_path: Path, parts: tuple[str, ...]
) -> None:
    root = tmp_path / "root folder"
    file = _make_file(root.joinpath(*parts))

    rel = to_rel(file, root)

    assert rel == "/".join(parts)
    assert to_abs(rel, root) == file


def test_to_rel_returns_nfc_for_nfd_named_file(tmp_path: Path) -> None:
    root = tmp_path / "root"
    file = _make_file(root / NFD_SESSION / NFD_FILE)

    assert to_rel(file, root) == f"{NFC_SESSION}/{NFC_FILE}"


def test_to_rel_accepts_relative_paths_by_making_them_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_file(tmp_path / "root" / "S" / "f.avi")
    monkeypatch.chdir(tmp_path)

    assert to_rel(Path("root/S/f.avi"), Path("root")) == "S/f.avi"


def test_to_rel_collapses_dotdot_that_stays_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _make_file(root / "S" / "f.avi")

    assert to_rel(root / "S" / ".." / "S" / "f.avi", root) == "S/f.avi"


def test_to_rel_does_not_require_file_to_exist(tmp_path: Path) -> None:
    root = tmp_path / "root"

    assert to_rel(root / "S" / "missing.avi", root) == "S/missing.avi"


def test_to_rel_keeps_symlinked_session_folder_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    real_session = tmp_path / "elsewhere" / "real session"
    _make_file(real_session / "f.avi")
    link = root / "Linked session"
    try:
        link.symlink_to(real_session, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation not permitted: {exc}")

    assert to_rel(link / "f.avi", root) == "Linked session/f.avi"


@pytest.mark.parametrize(
    ("root_parts", "path_parts"),
    [
        pytest.param(("root",), ("other", "S", "f.avi"), id="unrelated-folder"),
        pytest.param(("lect",), ("lectures", "x", "y"), id="sibling-with-root-name-prefix"),
        pytest.param(("root", "S"), ("root", "f.avi"), id="parent-of-root"),
        pytest.param(("root",), ("root",), id="root-itself"),
        pytest.param(("root",), ("root", "..", "outside", "S", "f.avi"), id="dotdot-escape"),
    ],
)
def test_to_rel_raises_path_outside_root(
    tmp_path: Path, root_parts: tuple[str, ...], path_parts: tuple[str, ...]
) -> None:
    root = tmp_path.joinpath(*root_parts)
    root.mkdir(parents=True, exist_ok=True)

    with pytest.raises(PathOutsideRoot):
        to_rel(tmp_path.joinpath(*path_parts), root)


def test_to_rel_rejects_file_directly_in_root_as_invalid_relpath(tmp_path: Path) -> None:
    root = tmp_path / "root"
    file = _make_file(root / "f.avi")

    with pytest.raises(InvalidRelPath):
        to_rel(file, root)


# --- to_abs ---------------------------------------------------------------------


def test_to_abs_joins_segments_onto_root(tmp_path: Path) -> None:
    root = tmp_path / "root"

    assert to_abs(RelPath("S/sub/f.avi"), root) == root / "S" / "sub" / "f.avi"


def test_to_abs_does_no_disk_access_for_missing_root_and_file(tmp_path: Path) -> None:
    root = tmp_path / "does not exist" / "root"

    result = to_abs(RelPath(f"{NFC_SESSION}/{NFC_FILE}"), root)

    assert result == root / NFC_SESSION / NFC_FILE
    assert not root.exists()


def test_to_abs_does_not_resolve_symlinks_or_check_type(tmp_path: Path) -> None:
    # Root is a regular file: pure path arithmetic must still succeed.
    root = _make_file(tmp_path / "not a dir")

    assert to_abs(RelPath("S/f.avi"), root) == root / "S" / "f.avi"


# --- session_of -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ("S/f.avi", "S"),
        ("Sesja 1/sub/deeper/f.avi", "Sesja 1"),
        (f"{NFC_SESSION}/{NFC_FILE}", NFC_SESSION),
    ],
)
def test_session_of_returns_first_segment(rel: str, expected: str) -> None:
    assert session_of(RelPath(rel)) == expected


# --- review fixes: no escape from the root, no silent renames -------------------


@pytest.mark.parametrize(
    "rel",
    [
        pytest.param("S/C:evil.avi", id="drive-relative-segment"),
        pytest.param("S/D:evil.avi", id="same-drive-segment"),
        pytest.param("S/sub/c:x.avi", id="nested-drive-segment"),
    ],
)
def test_to_abs_rejects_segment_with_drive_on_windows_flavour(rel: str) -> None:
    root = PureWindowsPath("D:/Rec")
    with pytest.raises(InvalidRelPath):
        to_abs(RelPath(rel), root)  # type: ignore[arg-type]


@pytest.mark.parametrize("rel", ["S/../../x.avi", "../x.avi", "S/./x.avi", "S//x.avi", "S/x/.."])
@pytest.mark.parametrize(
    "root", [Path("root"), PureWindowsPath("D:/Rec")], ids=["native", "windows"]
)
def test_to_abs_rejects_empty_and_dot_segments(rel: str, root: Path) -> None:
    # RelPaths from an imported DB are untrusted: ".." must never leave the root.
    with pytest.raises(InvalidRelPath):
        to_abs(RelPath(rel), root)


@pytest.mark.linux_only
def test_to_abs_keeps_colon_name_inside_root_on_posix(tmp_path: Path) -> None:
    # A colon is a legal POSIX name; it is reported by name validation (§3.3), not here.
    assert to_abs(RelPath("S/C:notes.avi"), tmp_path) == tmp_path / "S" / "C:notes.avi"


@pytest.mark.parametrize("ch", ["\x00", "\x01", "\x1f", "\n", "\t"])
def test_normalize_rel_rejects_control_characters(ch: str) -> None:
    with pytest.raises(InvalidRelPath):
        normalize_rel(f"S/a{ch}b.avi")


@pytest.mark.linux_only
def test_to_rel_rejects_backslash_inside_posix_file_name(tmp_path: Path) -> None:
    root = tmp_path / "root"
    with pytest.raises(InvalidRelPath):
        to_rel(root / "S" / "a\\b.avi", root)


@pytest.mark.parametrize("root_form", ["NFC", "NFD"])
def test_to_rel_matches_root_regardless_of_normalization(tmp_path: Path, root_form: str) -> None:
    other = "NFD" if root_form == "NFC" else "NFC"
    name = "Wykłady źródłowe"
    root = tmp_path / unicodedata.normalize(root_form, name)  # type: ignore[arg-type]
    path = tmp_path / unicodedata.normalize(other, name) / "S" / "f.avi"  # type: ignore[arg-type]
    assert to_rel(path, root) == "S/f.avi"


@pytest.mark.windows_only
def test_to_rel_root_match_is_case_insensitive_on_windows(tmp_path: Path) -> None:
    root = tmp_path / "Root"
    path = Path(str(root).upper()) / "Sesja" / "Plik.avi"
    assert to_rel(path, root) == "Sesja/Plik.avi"


@pytest.mark.windows_only
def test_to_rel_accepts_mixed_separators_on_windows(tmp_path: Path) -> None:
    root = tmp_path / "root"
    path = Path(str(root).replace("\\", "/") + "\\S/sub\\f.avi")
    assert to_rel(path, root) == "S/sub/f.avi"


@pytest.mark.windows_only
def test_to_rel_raises_for_other_drive_on_windows(tmp_path: Path) -> None:
    drive = tmp_path.drive.upper()
    other = "Z:" if drive != "Z:" else "Y:"
    with pytest.raises(PathOutsideRoot):
        to_rel(Path(other + "\\Rec\\S\\f.avi"), tmp_path)


@pytest.mark.windows_only
def test_to_abs_rejects_drive_segment_on_windows(tmp_path: Path) -> None:
    with pytest.raises(InvalidRelPath):
        to_abs(RelPath("S/C:x.avi"), tmp_path)


# --- property tests ---------------------------------------------------------------

_SAFE_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0123456789 "

_WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {
    f"{d}{i}" for d in ("com", "lpt") for i in range(10)
}

_segment = st.text(alphabet=_SAFE_CHARS, min_size=1, max_size=12).filter(
    lambda s: s.strip() == s and s != "" and s.split(".")[0].lower() not in _WINDOWS_RESERVED
)
_segments = st.lists(_segment, min_size=2, max_size=4)

_PROPERTY_SETTINGS = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@_PROPERTY_SETTINGS
@given(segs=_segments)
def test_property_normalize_rel_round_trips_via_to_abs_and_to_rel(
    tmp_path: Path, segs: list[str]
) -> None:
    root = tmp_path / "root"
    rel = normalize_rel("/".join(segs))

    assert rel == "/".join(segs)
    assert to_rel(to_abs(rel, root), root) == rel


@_PROPERTY_SETTINGS
@given(segs=_segments)
def test_property_normalize_rel_is_idempotent(segs: list[str]) -> None:
    once = normalize_rel("/".join(segs))
    assert normalize_rel(once) == once


@_PROPERTY_SETTINGS
@given(segs=_segments)
def test_property_normalize_rel_maps_nfd_and_backslashes_to_same_relpath(segs: list[str]) -> None:
    nfc = "/".join(segs)
    windows_nfd = unicodedata.normalize("NFD", "\\".join(segs))
    assert normalize_rel(windows_nfd) == normalize_rel(nfc) == nfc
