"""Root folder: RootFolder, LocateResult, SampleCheck, NON_SESSION_DIRS (LLD §3.2).

Covers session listing under ADR-0022 (a session is a first-level folder holding at
least one recording; hidden and OS folders are skipped; ADR-0001 is superseded), the
"Portable paths" invariant for locating recordings whose on-disk name differs in case
or Unicode normalization (HLD §4.2), and the deterministic startup sample check
(HLD §7.4). The structure rules themselves (problems(), recordings(), extensions,
skipped names) are in test_paths_structure.py. All names are synthetic; everything
lives under tmp_path.
"""

from __future__ import annotations

import dataclasses
import os
import random
import sys
import unicodedata
from pathlib import Path

import pytest

from ard.core import paths
from ard.core.paths import (
    NON_SESSION_DIRS,
    InvalidRelPath,
    LocateResult,
    PathOutsideRoot,
    RelPath,
    RootFolder,
    SampleCheck,
)

NFC_FILE = unicodedata.normalize("NFC", "Zażółć gęślą jaźń.avi")
NFD_FILE = unicodedata.normalize("NFD", NFC_FILE)
NFC_SESSION = unicodedata.normalize("NFC", "Sesja źródłowa")
NFD_SESSION = unicodedata.normalize("NFD", NFC_SESSION)


def _make_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _snapshot(base: Path) -> list[tuple[str, bool, int]]:
    return sorted(
        (str(p.relative_to(base)), p.is_dir(), p.stat().st_mtime_ns) for p in base.rglob("*")
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "root"
    path.mkdir()
    return path


# --- exports and data classes ---------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "DEFAULT_EXTENSIONS",
        "FolderProblem",
        "FolderProblemKind",
        "NON_SESSION_DIRS",
        "RootFolder",
        "LocateResult",
        "SampleCheck",
    ],
)
def test_paths_exports_root_folder_api(name: str) -> None:
    assert name in paths.__all__
    assert hasattr(paths, name)


@pytest.mark.parametrize("name", ["System Volume Information", "lost+found"])
def test_non_session_dirs_contains_os_folders(name: str) -> None:
    assert name in NON_SESSION_DIRS


def test_locate_result_is_frozen() -> None:
    result = LocateResult(path=None, match="missing")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.match = "exact"  # type: ignore[misc]


def test_sample_check_is_frozen() -> None:
    result = SampleCheck(checked=1, found=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.found = 0  # type: ignore[misc]


# --- path / exists --------------------------------------------------------------


def test_root_folder_path_returns_given_path(root: Path) -> None:
    assert RootFolder(root).path == root


def test_root_folder_exists_true_for_directory(root: Path) -> None:
    assert RootFolder(root).exists() is True


def test_root_folder_exists_false_for_missing_path(tmp_path: Path) -> None:
    assert RootFolder(tmp_path / "missing").exists() is False


def test_root_folder_exists_false_for_file(tmp_path: Path) -> None:
    file = _make_file(tmp_path / "plik.txt")
    assert RootFolder(file).exists() is False


# --- session_dirs ---------------------------------------------------------------


def test_session_dirs_lists_every_first_level_dir_sorted_by_name(root: Path) -> None:
    for name in ("materiały", "Sesja 1", "_tmp", "Sesja 10", "Sesja 2"):
        _make_file(root / name / "x.avi")
    expected = [root / n for n in sorted(["materiały", "Sesja 1", "_tmp", "Sesja 10", "Sesja 2"])]
    assert RootFolder(root).session_dirs() == expected


@pytest.mark.parametrize(
    "name",
    [".git", ".stfolder", "$RECYCLE.BIN", "$Temp", "System Volume Information"],
)
def test_session_dirs_skips_hidden_and_os_dirs(root: Path, name: str) -> None:
    _make_file(root / name / "x.avi")
    _make_file(root / "Sesja" / "x.avi")
    assert RootFolder(root).session_dirs() == [root / "Sesja"]


def test_session_dirs_skips_non_session_dirs_case_insensitively(root: Path) -> None:
    _make_file(root / "SYSTEM VOLUME INFORMATION" / "x.avi")
    _make_file(root / "Sesja" / "x.avi")
    assert RootFolder(root).session_dirs() == [root / "Sesja"]


def test_session_dirs_ignores_files_in_root(root: Path) -> None:
    _make_file(root / "notatka.txt")
    _make_file(root / "nagranie.avi")
    _make_file(root / "Sesja" / "x.avi")
    assert RootFolder(root).session_dirs() == [root / "Sesja"]


def test_session_dirs_ignores_nested_dirs(root: Path) -> None:
    _make_file(root / "Sesja" / "x.avi")
    _make_file(root / "Sesja" / "pod" / "y.avi")
    assert RootFolder(root).session_dirs() == [root / "Sesja"]


def test_session_dirs_empty_for_missing_root(tmp_path: Path) -> None:
    assert RootFolder(tmp_path / "missing").session_dirs() == []


def test_session_dirs_empty_for_empty_root(root: Path) -> None:
    assert RootFolder(root).session_dirs() == []


@pytest.mark.linux_only
def test_session_dirs_includes_symlink_to_directory(root: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    _make_file(target / "x.avi")
    (root / "Dowiązanie").symlink_to(target, target_is_directory=True)
    assert RootFolder(root).session_dirs() == [root / "Dowiązanie"]


# --- to_rel / to_abs delegation -------------------------------------------------


def test_root_folder_to_rel_delegates_to_module_function(root: Path) -> None:
    assert RootFolder(root).to_rel(root / "Sesja" / "a.avi") == "Sesja/a.avi"


def test_root_folder_to_rel_raises_path_outside_root(root: Path, tmp_path: Path) -> None:
    with pytest.raises(PathOutsideRoot):
        RootFolder(root).to_rel(tmp_path / "inne" / "a.avi")


def test_root_folder_to_abs_delegates_to_module_function(root: Path) -> None:
    assert RootFolder(root).to_abs(RelPath("Sesja/sub/a.avi")) == root / "Sesja" / "sub" / "a.avi"


def test_root_folder_to_abs_raises_invalid_rel_path(root: Path) -> None:
    with pytest.raises(InvalidRelPath):
        RootFolder(root).to_abs(RelPath("Sesja//a.avi"))


# --- locate: exact and missing --------------------------------------------------


def test_locate_exact_hit(root: Path) -> None:
    file = _make_file(root / "Sesja" / "wykład.avi")
    assert RootFolder(root).locate(RelPath("Sesja/wykład.avi")) == LocateResult(file, "exact")


def test_locate_exact_hit_in_nested_folder(root: Path) -> None:
    file = _make_file(root / "Sesja" / "pod" / "x.avi")
    assert RootFolder(root).locate(RelPath("Sesja/pod/x.avi")) == LocateResult(file, "exact")


def test_locate_missing_file(root: Path) -> None:
    _make_file(root / "Sesja" / "inny.avi")
    assert RootFolder(root).locate(RelPath("Sesja/brak.avi")) == LocateResult(None, "missing")


def test_locate_missing_session(root: Path) -> None:
    _make_file(root / "Inna" / "a.avi")
    assert RootFolder(root).locate(RelPath("Sesja/a.avi")) == LocateResult(None, "missing")


def test_locate_missing_root(tmp_path: Path) -> None:
    result = RootFolder(tmp_path / "missing").locate(RelPath("Sesja/a.avi"))
    assert result == LocateResult(None, "missing")


def test_locate_missing_when_rel_is_not_valid_for_to_abs(root: Path) -> None:
    _make_file(root / "Sesja" / "a.avi")
    assert RootFolder(root).locate(RelPath("Sesja//a.avi")) == LocateResult(None, "missing")


def test_locate_missing_when_final_segment_is_a_directory(root: Path) -> None:
    (root / "Sesja" / "a.avi").mkdir(parents=True)
    assert RootFolder(root).locate(RelPath("Sesja/a.avi")) == LocateResult(None, "missing")


def test_locate_missing_when_intermediate_segment_is_a_file(root: Path) -> None:
    _make_file(root / "Sesja" / "pod")
    assert RootFolder(root).locate(RelPath("Sesja/pod/x.avi")) == LocateResult(None, "missing")


@pytest.mark.linux_only
@pytest.mark.skipif(
    sys.platform.startswith("linux") and os.geteuid() == 0, reason="root ignores permissions"
)
def test_locate_missing_when_intermediate_dir_is_unreadable(root: Path) -> None:
    _make_file(root / "Sesja" / "a.avi")
    session = root / "Sesja"
    session.chmod(0o300)  # enter but not list: the exact stat sees ENOENT, the listing EACCES
    try:
        # A different case forces the segment walk, which must list the unreadable dir.
        result = RootFolder(root).locate(RelPath("Sesja/A.avi"))
    finally:
        session.chmod(0o755)
    assert result == LocateResult(None, "missing")


# --- locate: case and Unicode normalization -------------------------------------


@pytest.mark.linux_only
def test_locate_file_differing_in_case_is_normalized_on_linux(root: Path) -> None:
    on_disk = _make_file(root / "Sesja" / "Wykład.AVI")
    result = RootFolder(root).locate(RelPath("Sesja/wykład.avi"))
    assert result == LocateResult(on_disk, "normalized")
    assert result.path is not None
    assert result.path.name == "Wykład.AVI"


@pytest.mark.windows_only
def test_locate_file_differing_in_case_is_exact_on_windows(root: Path) -> None:
    _make_file(root / "Sesja" / "Wykład.AVI")
    result = RootFolder(root).locate(RelPath("Sesja/wykład.avi"))
    assert result == LocateResult(root / "Sesja" / "wykład.avi", "exact")


@pytest.mark.linux_only
def test_locate_folder_differing_in_case_is_normalized(root: Path) -> None:
    on_disk = _make_file(root / "sesja" / "a.avi")
    assert RootFolder(root).locate(RelPath("Sesja/a.avi")) == LocateResult(on_disk, "normalized")


@pytest.mark.linux_only
def test_locate_nested_folders_differing_in_case_are_normalized(root: Path) -> None:
    on_disk = _make_file(root / "SESJA" / "Pod" / "X.avi")
    result = RootFolder(root).locate(RelPath("Sesja/pod/x.avi"))
    assert result == LocateResult(on_disk, "normalized")


@pytest.mark.linux_only
def test_locate_nfd_file_name_with_nfc_rel_is_normalized(root: Path) -> None:
    on_disk = _make_file(root / "Sesja" / NFD_FILE)
    result = RootFolder(root).locate(RelPath(f"Sesja/{NFC_FILE}"))
    assert result == LocateResult(on_disk, "normalized")
    assert result.path is not None
    assert result.path.name == NFD_FILE


@pytest.mark.linux_only
def test_locate_nfd_session_name_with_nfc_rel_is_normalized(root: Path) -> None:
    on_disk = _make_file(root / NFD_SESSION / "a.avi")
    result = RootFolder(root).locate(RelPath(f"{NFC_SESSION}/a.avi"))
    assert result == LocateResult(on_disk, "normalized")


def test_locate_finds_nfd_file_name_on_any_os(root: Path) -> None:
    _make_file(root / NFD_SESSION / NFD_FILE)
    result = RootFolder(root).locate(RelPath(f"{NFC_SESSION}/{NFC_FILE}"))
    assert result.match in ("exact", "normalized")
    assert result.path is not None
    assert result.path.is_file()


@pytest.mark.linux_only
def test_locate_combined_case_and_nfd_difference_is_normalized(root: Path) -> None:
    upper_nfd = unicodedata.normalize("NFD", NFC_FILE.upper())
    on_disk = _make_file(root / "Sesja" / upper_nfd)
    result = RootFolder(root).locate(RelPath(f"Sesja/{NFC_FILE}"))
    assert result == LocateResult(on_disk, "normalized")


@pytest.mark.linux_only
def test_locate_two_file_spellings_is_ambiguous(root: Path) -> None:
    _make_file(root / "Sesja" / "A.avi")
    _make_file(root / "Sesja" / "a.avi")
    assert RootFolder(root).locate(RelPath("Sesja/a.AVI")) == LocateResult(None, "ambiguous")


@pytest.mark.linux_only
def test_locate_two_folder_spellings_is_ambiguous(root: Path) -> None:
    _make_file(root / "Sesja" / "a.avi")
    _make_file(root / "SESJA" / "a.avi")
    assert RootFolder(root).locate(RelPath("sesja/a.avi")) == LocateResult(None, "ambiguous")


@pytest.mark.linux_only
def test_locate_nfc_and_nfd_spellings_on_disk_are_ambiguous(root: Path) -> None:
    _make_file(root / "Sesja" / NFD_FILE)
    _make_file(root / "Sesja" / NFC_FILE.upper())
    result = RootFolder(root).locate(RelPath(f"Sesja/{NFC_FILE.lower()}"))
    assert result == LocateResult(None, "ambiguous")


@pytest.mark.linux_only
def test_locate_final_segment_ignores_directory_with_same_caseless_name(root: Path) -> None:
    on_disk = _make_file(root / "Sesja" / "a.avi")
    (root / "Sesja" / "A.AVI").mkdir()
    assert RootFolder(root).locate(RelPath("Sesja/A.avi")) == LocateResult(on_disk, "normalized")


@pytest.mark.linux_only
def test_locate_intermediate_segment_ignores_file_with_same_caseless_name(root: Path) -> None:
    _make_file(root / "Sesja" / "pod")
    on_disk = _make_file(root / "Sesja" / "POD" / "x.avi")
    result = RootFolder(root).locate(RelPath("Sesja/Pod/x.avi"))
    assert result == LocateResult(on_disk, "normalized")


# --- locate: cache and side effects ---------------------------------------------


def test_locate_new_instance_sees_files_created_after_previous_listing(root: Path) -> None:
    (root / "Sesja").mkdir()
    _make_file(root / "Sesja" / "inny.avi")
    first = RootFolder(root)
    assert first.locate(RelPath("Sesja/a.avi")).match == "missing"
    _make_file(root / "Sesja" / "A.avi")
    result = RootFolder(root).locate(RelPath("Sesja/a.avi"))
    assert result.match != "missing"
    assert result.path is not None
    assert result.path.is_file()


def test_locate_never_writes_to_disk(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "a.avi")
    _make_file(root / "Sesja" / "pod" / "b.avi")
    before = _snapshot(tmp_path)
    folder = RootFolder(root)
    for rel in (
        "Sesja/a.avi",
        "Sesja/A.AVI",
        "Inna/a.avi",
        "Sesja/pod/brak.avi",
        "Sesja/x/y/z.avi",
    ):
        folder.locate(RelPath(rel))
    RootFolder(tmp_path / "missing").locate(RelPath("Sesja/a.avi"))
    assert _snapshot(tmp_path) == before


# --- check_sample ---------------------------------------------------------------


def _rels(count: int) -> list[RelPath]:
    return [RelPath(f"Sesja/nagranie {i:03d}.avi") for i in range(count)]


def test_check_sample_all_present(root: Path) -> None:
    rels = _rels(5)
    for rel in rels:
        _make_file(root / rel)
    assert RootFolder(root).check_sample(rels) == SampleCheck(checked=5, found=5)


def test_check_sample_counts_missing_files(root: Path) -> None:
    rels = _rels(5)
    for rel in rels[:3]:
        _make_file(root / rel)
    assert RootFolder(root).check_sample(rels) == SampleCheck(checked=5, found=3)


def test_check_sample_checks_all_when_count_equals_sample(root: Path) -> None:
    rels = _rels(20)
    for rel in rels[::2]:
        _make_file(root / rel)
    assert RootFolder(root).check_sample(rels, sample=20) == SampleCheck(checked=20, found=10)


def test_check_sample_empty_input(root: Path) -> None:
    assert RootFolder(root).check_sample([]) == SampleCheck(checked=0, found=0)


@pytest.mark.parametrize("sample", [0, -1])
def test_check_sample_rejects_sample_below_one(root: Path, sample: int) -> None:
    with pytest.raises(ValueError):
        RootFolder(root).check_sample(_rels(3), sample=sample)


# n=50, sample=20: indices i * n // sample are uneven (0, 2, 5, 7, 10, ...), which pins
# the formula; "every k-th" with a fixed step would select a different set.
_N = 50
_SAMPLE = 20
_SELECTED = {i * _N // _SAMPLE for i in range(_SAMPLE)}


def test_check_sample_large_input_checks_exactly_selected_indices(root: Path) -> None:
    rels = _rels(_N)
    for i in sorted(_SELECTED):
        _make_file(root / rels[i])
    assert RootFolder(root).check_sample(rels, sample=_SAMPLE) == SampleCheck(_SAMPLE, _SAMPLE)


def test_check_sample_large_input_skips_unselected_indices(root: Path) -> None:
    rels = _rels(_N)
    for i in range(_N):
        if i not in _SELECTED:
            _make_file(root / rels[i])
    assert RootFolder(root).check_sample(rels, sample=_SAMPLE) == SampleCheck(_SAMPLE, 0)


def test_check_sample_default_sample_is_twenty(root: Path) -> None:
    rels = _rels(100)
    for rel in rels:
        _make_file(root / rel)
    assert RootFolder(root).check_sample(rels) == SampleCheck(checked=20, found=20)


def test_check_sample_with_sample_one_checks_first_sorted_path(root: Path) -> None:
    rels = _rels(5)
    _make_file(root / rels[0])
    assert RootFolder(root).check_sample(list(reversed(rels)), sample=1) == SampleCheck(1, 1)


def test_check_sample_ignores_input_order(root: Path) -> None:
    rels = _rels(_N)
    for i in sorted(_SELECTED)[::3]:
        _make_file(root / rels[i])
    shuffled = list(rels)
    random.Random(1234).shuffle(shuffled)  # noqa: S311 (deterministic test order)
    folder = RootFolder(root)
    expected = SampleCheck(_SAMPLE, len(sorted(_SELECTED)[::3]))
    assert folder.check_sample(rels, sample=_SAMPLE) == expected
    assert folder.check_sample(shuffled, sample=_SAMPLE) == expected


def test_check_sample_counts_duplicates_once(root: Path) -> None:
    rels = _rels(2)
    _make_file(root / rels[0])
    duplicated = [rels[0], rels[0], rels[1], rels[0]]
    assert RootFolder(root).check_sample(duplicated) == SampleCheck(checked=2, found=1)


def test_check_sample_accepts_tuple(root: Path) -> None:
    rels = _rels(3)
    for rel in rels:
        _make_file(root / rel)
    assert RootFolder(root).check_sample(tuple(rels)) == SampleCheck(checked=3, found=3)


def test_check_sample_counts_normalized_match_as_found(root: Path) -> None:
    _make_file(root / NFD_SESSION / NFD_FILE)
    rel = RelPath(f"{NFC_SESSION}/{NFC_FILE}")
    assert RootFolder(root).check_sample([rel]) == SampleCheck(checked=1, found=1)


@pytest.mark.linux_only
def test_check_sample_does_not_count_ambiguous_as_found(root: Path) -> None:
    _make_file(root / "Sesja" / "A.avi")
    _make_file(root / "Sesja" / "a.avi")
    assert RootFolder(root).check_sample([RelPath("Sesja/a.AVI")]) == SampleCheck(1, 0)


@pytest.mark.linux_only
def test_locate_stays_correct_when_listing_cache_evicts(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "_LISTING_CACHE_SIZE", 1)
    a = _make_file(root / "Sesja A" / "X.avi")
    b = _make_file(root / "Sesja B" / "Y.avi")
    folder = RootFolder(root)
    for _ in range(2):
        assert folder.locate(RelPath("sesja a/x.avi")) == LocateResult(a, "normalized")
        assert folder.locate(RelPath("sesja b/y.avi")) == LocateResult(b, "normalized")


def test_locate_does_not_escape_root_with_dot_dot(root: Path) -> None:
    _make_file(root / "Sesja" / "a.avi")
    _make_file(root.parent / "secret.avi")
    folder = RootFolder(root)
    assert folder.locate(RelPath("Sesja/../../secret.avi")) == LocateResult(None, "missing")
    assert folder.check_sample([RelPath("Sesja/../../secret.avi")]) == SampleCheck(1, 0)


@pytest.mark.linux_only
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0, reason="root ignores permissions"
)
def test_session_dirs_skips_only_the_entry_that_cannot_be_checked(root: Path) -> None:
    good = root / "Sesja"
    _make_file(good / "x.avi")
    locked = root.parent / "locked"
    _make_file(locked / "inner" / "x.avi")
    (root / "Zła").symlink_to(locked / "inner")
    locked.chmod(0o600)  # no search permission: stat of the link target fails with EACCES
    try:
        dirs = RootFolder(root).session_dirs()
    finally:
        locked.chmod(0o755)
    assert dirs == [good]


def test_locate_same_instance_sees_file_created_after_listing(root: Path) -> None:
    _make_file(root / "Sesja" / "inny.avi")
    folder = RootFolder(root)
    assert folder.locate(RelPath("Sesja/NOWY.avi")).match == "missing"  # lists Sesja
    created = _make_file(root / "Sesja" / "nowy.avi")
    result = folder.locate(RelPath("Sesja/NOWY.avi"))
    assert result.match in ("exact", "normalized")
    assert result.path is not None
    assert result.path.is_file()
    assert created.is_file()


@pytest.mark.linux_only
def test_locate_same_instance_does_not_return_renamed_file(root: Path) -> None:
    old = _make_file(root / "Sesja" / "Stary.avi")
    folder = RootFolder(root)
    assert folder.locate(RelPath("Sesja/stary.avi")) == LocateResult(old, "normalized")
    old.rename(root / "Sesja" / "inny.avi")
    assert folder.locate(RelPath("Sesja/stary.avi")) == LocateResult(None, "missing")


@pytest.mark.linux_only
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0, reason="root ignores permissions"
)
def test_locate_missing_when_exact_path_cannot_be_checked(root: Path) -> None:
    _make_file(root / "Sesja" / "a.avi")
    session = root / "Sesja"
    session.chmod(0)  # no search permission: stat of the exact path fails with EACCES
    try:
        result = RootFolder(root).locate(RelPath("Sesja/a.avi"))
    finally:
        session.chmod(0o755)
    assert result == LocateResult(None, "missing")


# --- invalidate / unlisted folders (M2 S4 review) -----------------------------------------------


def test_invalidate_drops_cached_listings(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "S1").mkdir(parents=True)
    (root / "S1" / "a.avi").write_bytes(b"x")
    folder = RootFolder(root, home=tmp_path / "home", system_dirs=())
    assert [p.name for p in folder.recordings(root / "S1")] == ["a.avi"]
    (root / "S1" / "a.avi").rename(root / "S1" / "b.avi")
    folder.invalidate()
    assert [p.name for p in folder.recordings(root / "S1")] == ["b.avi"]


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions",
)
def test_unlisted_reports_folders_that_could_not_be_listed(tmp_path: Path) -> None:
    root = tmp_path / "root"
    sub = root / "S1" / "sub"
    sub.mkdir(parents=True)
    (root / "S1" / "a.avi").write_bytes(b"x")
    (sub / "b.avi").write_bytes(b"y")
    folder = RootFolder(root, home=tmp_path / "home", system_dirs=())
    sub.chmod(0)
    try:
        assert [p.name for p in folder.recordings(root / "S1")] == ["a.avi"]
        assert folder.unlisted() == [sub]
        folder.invalidate()
        assert folder.unlisted() == []
    finally:
        sub.chmod(0o755)
