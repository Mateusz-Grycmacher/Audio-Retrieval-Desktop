"""Source folder structure rules (LLD §3.2 "Structure rules", ADR-0022).

Covers what a recording and a session are (extension, case, custom extension lists,
skipped hidden/OS names at every level), ``RootFolder.recordings`` and the folder
checks of ``RootFolder.problems``: missing folder, refused locations (drive root, home
folder, OS folders; never walked), recordings directly in the root and no sessions.

New names are reached through the ``paths`` module (not imported by name), so each
test fails on its own while they do not exist yet. All names are synthetic; everything
lives under tmp_path, and ``home`` / ``system_dirs`` are injected unless a test checks
their defaults.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import typing
from collections.abc import Callable
from pathlib import Path

import pytest

from ard.core import paths
from ard.core import platform as ard_platform
from ard.core.paths import RootFolder

# The default of IngestConfig.extensions, as written in LLD §2 / §3.2.
LLD_EXTENSIONS = (".avi", ".mp4", ".mkv", ".mov", ".wmv", ".webm", ".m4v", ".mp3", ".wav", ".m4a")

SKIPPED_DIR_NAMES = [
    ".hidden",
    ".git",
    "$RECYCLE.BIN",
    "$Temp",
    "lost+found",
    "LOST+FOUND",
    "found.000",
    "FOUND.001",
    "Found.999",
    "System Volume Information",
    "system volume information",
]
NOT_SKIPPED_DIR_NAMES = ["found.0001", "found.00", "found.ab", "found", "xfound.000", "_tmp"]

POSIX_ROOT_USER = sys.platform != "win32" and os.geteuid() == 0


def _make_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _folder(path: Path, tmp_path: Path, **kwargs: typing.Any) -> RootFolder:
    """A RootFolder whose location checks cannot fire unless a test asks for it."""
    kwargs.setdefault("home", tmp_path / "home")
    kwargs.setdefault("system_dirs", ())
    return RootFolder(path, **kwargs)


def _kinds(folder: RootFolder) -> list[str]:
    return [problem.kind for problem in folder.problems()]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "root"
    path.mkdir()
    return path


class _FakePlatform:
    name = "linux"

    def __init__(self, system_dirs: tuple[Path, ...]) -> None:
        self._system_dirs = system_dirs

    def system_dirs(self) -> tuple[Path, ...]:
        return self._system_dirs


@pytest.fixture
def no_listing(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record (and fail) any directory listing: refused locations are never walked."""
    calls: list[str] = []

    def fail(name: str) -> Callable[..., typing.NoReturn]:
        def listing(*args: object, **kwargs: object) -> typing.NoReturn:
            calls.append(f"{name}{args!r}")
            raise AssertionError(f"{name} called on a refused location: {args!r}")

        return listing

    monkeypatch.setattr(os, "scandir", fail("scandir"))
    monkeypatch.setattr(os, "listdir", fail("listdir"))
    return calls


# --- public data ------------------------------------------------------------------


def test_default_extensions_match_ingest_config_default() -> None:
    assert paths.DEFAULT_EXTENSIONS == LLD_EXTENSIONS


def test_folder_problem_kind_lists_the_six_kinds() -> None:
    assert set(typing.get_args(paths.FolderProblemKind)) == {
        "missing",
        "drive_root",
        "home",
        "system_dir",
        "recordings_in_root",
        "no_sessions",
    }


def test_folder_problem_paths_default_to_empty_tuple() -> None:
    assert paths.FolderProblem("no_sessions").paths == ()


def test_folder_problem_is_frozen() -> None:
    problem = paths.FolderProblem("no_sessions")
    with pytest.raises(dataclasses.FrozenInstanceError):
        problem.kind = "missing"  # type: ignore[misc]


# --- what a recording is ------------------------------------------------------------


@pytest.mark.parametrize("ext", LLD_EXTENSIONS)
def test_session_dirs_recognizes_every_default_extension(
    root: Path, tmp_path: Path, ext: str
) -> None:
    _make_file(root / "Sesja" / f"nagranie{ext}")
    assert _folder(root, tmp_path).session_dirs() == [root / "Sesja"]


@pytest.mark.parametrize("name", ["x.AVI", "x.Mp4", "WYKŁAD.MKV"])
def test_session_dirs_matches_extension_case_insensitively(
    root: Path, tmp_path: Path, name: str
) -> None:
    _make_file(root / "Sesja" / name)
    assert _folder(root, tmp_path).session_dirs() == [root / "Sesja"]


@pytest.mark.parametrize("name", ["x.pdf", "x.txt", "x", "avi", "x.avi.part", "skrypt.docx"])
def test_session_dirs_ignores_files_that_are_not_recordings(
    root: Path, tmp_path: Path, name: str
) -> None:
    _make_file(root / "Sesja" / name)
    assert _folder(root, tmp_path).session_dirs() == []


@pytest.mark.parametrize("ext", [".MP4", "mp4", ".mp4", "MP4"])
def test_custom_extensions_are_normalized_to_lower_case_with_leading_dot(
    root: Path, tmp_path: Path, ext: str
) -> None:
    _make_file(root / "Mp4" / "a.mp4")
    _make_file(root / "Avi" / "b.avi")
    folder = _folder(root, tmp_path, extensions=(ext,))
    assert folder.session_dirs() == [root / "Mp4"]
    assert folder.recordings(root / "Mp4") == [root / "Mp4" / "a.mp4"]
    assert folder.recordings(root / "Avi") == []


def test_custom_extensions_iterable_is_usable_more_than_once(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "a.mp3")
    folder = _folder(root, tmp_path, extensions=(e for e in [".mp3"]))
    for _ in range(2):
        assert folder.session_dirs() == [root / "Sesja"]
        assert folder.recordings(root / "Sesja") == [root / "Sesja" / "a.mp3"]


def test_dot_file_with_recording_extension_is_not_a_recording(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "._x.avi")
    assert _folder(root, tmp_path).session_dirs() == []


# --- session_dirs ---------------------------------------------------------------------


def test_session_dirs_skips_first_level_folder_without_recordings(
    root: Path, tmp_path: Path
) -> None:
    (root / "Pusta").mkdir()
    _make_file(root / "Materiały" / "skrypt.pdf")
    _make_file(root / "Sesja 1" / "a.avi")
    assert _folder(root, tmp_path).session_dirs() == [root / "Sesja 1"]


def test_session_dirs_counts_recording_in_nested_subfolder(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "dzień 1" / "część A" / "a.avi")
    assert _folder(root, tmp_path).session_dirs() == [root / "Sesja"]


def test_session_dirs_sorted_by_plain_string_order(root: Path, tmp_path: Path) -> None:
    for name in ("b", "Sesja 2", "A", "Sesja 10"):
        _make_file(root / name / "x.avi")
    expected = [root / n for n in ("A", "Sesja 10", "Sesja 2", "b")]
    assert _folder(root, tmp_path).session_dirs() == expected


@pytest.mark.parametrize("name", SKIPPED_DIR_NAMES)
def test_session_dirs_skips_hidden_and_os_folders_at_first_level(
    root: Path, tmp_path: Path, name: str
) -> None:
    _make_file(root / name / "x.avi")
    _make_file(root / "Sesja" / "x.avi")
    assert _folder(root, tmp_path).session_dirs() == [root / "Sesja"]


@pytest.mark.parametrize("name", SKIPPED_DIR_NAMES)
def test_session_dirs_ignores_recordings_inside_skipped_subfolders(
    root: Path, tmp_path: Path, name: str
) -> None:
    _make_file(root / "Sesja" / name / "x.avi")
    _make_file(root / "Sesja" / "pod" / name / "y.avi")
    assert _folder(root, tmp_path).session_dirs() == []


@pytest.mark.parametrize("name", NOT_SKIPPED_DIR_NAMES)
def test_session_dirs_does_not_skip_names_close_to_skipped_ones(
    root: Path, tmp_path: Path, name: str
) -> None:
    _make_file(root / name / "x.avi")
    _make_file(root / "Sesja" / name / "y.avi")
    expected = [root / n for n in sorted([name, "Sesja"])]
    assert _folder(root, tmp_path).session_dirs() == expected


def test_session_dirs_empty_when_root_is_home(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "x.avi")
    assert _folder(root, tmp_path, home=root).session_dirs() == []


def test_session_dirs_empty_when_root_is_inside_system_dir(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    root = system / "share" / "root"
    _make_file(root / "Sesja" / "x.avi")
    assert _folder(root, tmp_path, system_dirs=[system]).session_dirs() == []


def test_session_dirs_empty_when_root_is_a_mount_point(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_file(root / "Sesja" / "x.avi")
    real_ismount = os.path.ismount
    target = os.path.abspath(root)  # noqa: PTH100
    monkeypatch.setattr(
        os.path,
        "ismount",
        lambda p: os.path.abspath(p) == target or real_ismount(p),  # noqa: PTH100
    )
    assert _folder(root, tmp_path).session_dirs() == []


@pytest.mark.linux_only
def test_session_dirs_follows_symlinked_subfolder_to_find_recording(
    root: Path, tmp_path: Path
) -> None:
    _make_file(tmp_path / "elsewhere" / "x.avi")
    (root / "Sesja").mkdir()
    (root / "Sesja" / "link").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    assert _folder(root, tmp_path).session_dirs() == [root / "Sesja"]


@pytest.mark.linux_only
def test_session_dirs_terminates_on_symlink_loop(root: Path, tmp_path: Path) -> None:
    (root / "Sesja").mkdir()
    (root / "Sesja" / "loop").symlink_to(root / "Sesja", target_is_directory=True)
    _make_file(root / "Inna" / "x.avi")
    assert _folder(root, tmp_path).session_dirs() == [root / "Inna"]


# --- recordings -------------------------------------------------------------------------


def test_recordings_lists_recordings_in_session_and_subfolders(root: Path, tmp_path: Path) -> None:
    session = root / "Sesja"
    expected = [
        _make_file(session / "a.avi"),
        _make_file(session / "dzień 1" / "b.MP4"),
        _make_file(session / "dzień 1" / "część A" / "c.wav"),
    ]
    _make_file(session / "skrypt.pdf")
    _make_file(session / "glossary.txt")
    _make_file(session / "dzień 1" / "notatki")
    assert _folder(root, tmp_path).recordings(session) == expected


def test_recordings_sorted_by_slash_joined_relative_path(root: Path, tmp_path: Path) -> None:
    session = root / "Sesja"
    # String order of the relative paths: " " < "." < "/" < "b". A walk that lists the
    # files of a folder before its subfolders would put "ab.avi" before "a/b.avi".
    for rel in ("ab.avi", "a/b.avi", "a.b.avi", "a b.avi"):
        _make_file(session / rel)
    expected = [
        session / "a b.avi",
        session / "a.b.avi",
        session / "a" / "b.avi",
        session / "ab.avi",
    ]
    assert _folder(root, tmp_path).recordings(session) == expected


@pytest.mark.parametrize("name", SKIPPED_DIR_NAMES)
def test_recordings_skips_hidden_and_os_subfolders(root: Path, tmp_path: Path, name: str) -> None:
    session = root / "Sesja"
    kept = _make_file(session / "a.avi")
    _make_file(session / name / "x.avi")
    _make_file(session / "pod" / name / "y.avi")
    assert _folder(root, tmp_path).recordings(session) == [kept]


def test_recordings_skips_dot_files(root: Path, tmp_path: Path) -> None:
    session = root / "Sesja"
    kept = _make_file(session / "x.avi")
    _make_file(session / "._x.avi")
    _make_file(session / "pod" / ".y.mp4")
    assert _folder(root, tmp_path).recordings(session) == [kept]


def test_recordings_of_missing_session_dir_is_empty(root: Path, tmp_path: Path) -> None:
    assert _folder(root, tmp_path).recordings(root / "Brak") == []


@pytest.mark.linux_only
def test_recordings_follows_symlinked_subfolder(root: Path, tmp_path: Path) -> None:
    session = root / "Sesja"
    a = _make_file(session / "a.avi")
    _make_file(tmp_path / "elsewhere" / "b.avi")
    (session / "link").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    assert _folder(root, tmp_path).recordings(session) == [a, session / "link" / "b.avi"]


@pytest.mark.linux_only
def test_recordings_terminates_on_symlink_loop(root: Path, tmp_path: Path) -> None:
    session = root / "Sesja"
    a = _make_file(session / "a.avi")
    b = _make_file(session / "pod" / "b.avi")
    (session / "pod" / "up").symlink_to(session, target_is_directory=True)
    assert _folder(root, tmp_path).recordings(session) == [a, b]


@pytest.mark.linux_only
@pytest.mark.skipif(POSIX_ROOT_USER, reason="root ignores permissions")
def test_recordings_skips_unreadable_subfolder(root: Path, tmp_path: Path) -> None:
    session = root / "Sesja"
    a = _make_file(session / "a.avi")
    c = _make_file(session / "z" / "c.avi")
    locked = session / "locked"
    _make_file(locked / "b.avi")
    locked.chmod(0)
    try:
        result = _folder(root, tmp_path).recordings(session)
    finally:
        locked.chmod(0o755)
    assert result == [a, c]


# --- problems: accepted folder and missing ---------------------------------------------


def test_problems_empty_for_well_formed_root(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja 1" / "a.avi")
    _make_file(root / "Sesja 1" / "skrypt.pdf")
    _make_file(root / "Sesja 2" / "pod" / "b.mp4")
    _make_file(root / "Pusta" / "notatki.txt")
    _make_file(root / "opis.pdf")
    assert _folder(root, tmp_path).problems() == []


def test_problems_missing_for_nonexistent_path(tmp_path: Path) -> None:
    assert _folder(tmp_path / "brak", tmp_path).problems() == [paths.FolderProblem("missing")]


def test_problems_missing_for_file(tmp_path: Path) -> None:
    file = _make_file(tmp_path / "plik.avi")
    assert _folder(file, tmp_path).problems() == [paths.FolderProblem("missing")]


def test_problems_missing_is_reported_alone(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    system.mkdir()
    folder = _folder(system / "brak", tmp_path, home=system / "brak", system_dirs=[system])
    assert folder.problems() == [paths.FolderProblem("missing")]


# --- problems: refused locations ------------------------------------------------------


def test_problems_drive_root_for_path_equal_to_its_anchor(
    tmp_path: Path, no_listing: list[str]
) -> None:
    anchor = Path(tmp_path.anchor)
    kinds = _kinds(_folder(anchor, tmp_path))
    assert "drive_root" in kinds
    assert "no_sessions" not in kinds
    assert "recordings_in_root" not in kinds
    assert no_listing == []


def test_problems_drive_root_for_mount_point(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_file(root / "Sesja" / "x.avi")
    target = os.path.abspath(root)  # noqa: PTH100
    monkeypatch.setattr(os.path, "ismount", lambda p: os.path.abspath(p) == target)  # noqa: PTH100
    assert _folder(root, tmp_path).problems() == [paths.FolderProblem("drive_root")]


def test_problems_drive_root_does_not_list_contents(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_listing: list[str]
) -> None:
    target = os.path.abspath(root)  # noqa: PTH100
    monkeypatch.setattr(os.path, "ismount", lambda p: os.path.abspath(p) == target)  # noqa: PTH100
    assert _kinds(_folder(root, tmp_path)) == ["drive_root"]
    assert no_listing == []


def test_problems_location_kinds_in_order_for_drive_root(
    tmp_path: Path, no_listing: list[str]
) -> None:
    anchor = Path(tmp_path.anchor)
    folder = _folder(anchor, tmp_path, home=tmp_path / "home", system_dirs=[anchor])
    assert _kinds(folder) == ["drive_root", "home", "system_dir"]
    assert no_listing == []


def test_problems_home_when_root_is_home(tmp_path: Path) -> None:
    home = tmp_path / "user"
    _make_file(home / "Sesja" / "x.avi")
    assert _folder(home, tmp_path, home=home).problems() == [paths.FolderProblem("home")]


def test_problems_home_when_root_contains_home(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "x.avi")
    home = root / "user"
    home.mkdir()
    assert _folder(root, tmp_path, home=home).problems() == [paths.FolderProblem("home")]


def test_problems_accepts_folder_inside_home(tmp_path: Path) -> None:
    home = tmp_path / "user"
    root = home / "src"
    _make_file(root / "Sesja" / "x.avi")
    assert _folder(root, tmp_path, home=home).problems() == []


def test_problems_system_dir_when_root_is_system_dir(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    _make_file(system / "Sesja" / "x.avi")
    folder = _folder(system, tmp_path, system_dirs=[tmp_path / "etc", system])
    assert folder.problems() == [paths.FolderProblem("system_dir")]


def test_problems_system_dir_when_root_is_inside_system_dir(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    root = system / "share" / "root"
    _make_file(root / "Sesja" / "x.avi")
    assert _folder(root, tmp_path, system_dirs=[system]).problems() == [
        paths.FolderProblem("system_dir")
    ]


def test_problems_system_dir_reported_once_for_nested_system_dirs(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    root = system / "lib" / "root"
    _make_file(root / "Sesja" / "x.avi")
    folder = _folder(root, tmp_path, system_dirs=[system, system / "lib"])
    assert folder.problems() == [paths.FolderProblem("system_dir")]


def test_problems_sibling_sharing_name_prefix_is_not_system_dir(tmp_path: Path) -> None:
    root = tmp_path / "usr2"
    _make_file(root / "Sesja" / "x.avi")
    assert _folder(root, tmp_path, system_dirs=[tmp_path / "usr"]).problems() == []


def test_problems_compares_location_after_collapsing_dot_dot(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    _make_file(system / "root" / "Sesja" / "x.avi")
    root = system / "share" / ".." / "root"
    (system / "share").mkdir()
    assert _folder(root, tmp_path, system_dirs=[system]).problems() == [
        paths.FolderProblem("system_dir")
    ]


@pytest.mark.windows_only
def test_problems_compares_location_case_insensitively_on_windows(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    root = system / "root"
    _make_file(root / "Sesja" / "x.avi")
    folder = _folder(root, tmp_path, system_dirs=[Path(str(system).upper())])
    assert folder.problems() == [paths.FolderProblem("system_dir")]


def test_problems_refused_location_suppresses_content_checks(tmp_path: Path) -> None:
    system = tmp_path / "usr"
    system.mkdir()
    _make_file(system / "a.avi")  # recordings in root, and no sessions
    assert _folder(system, tmp_path, system_dirs=[system]).problems() == [
        paths.FolderProblem("system_dir")
    ]


# --- problems: contents ---------------------------------------------------------------


def test_problems_recordings_in_root_lists_offending_files_sorted_by_name(
    root: Path, tmp_path: Path
) -> None:
    _make_file(root / "Sesja" / "x.avi")
    b = _make_file(root / "b.MP4")
    a = _make_file(root / "a.avi")
    assert _folder(root, tmp_path).problems() == [paths.FolderProblem("recordings_in_root", (a, b))]


@pytest.mark.parametrize("name", ["opis.pdf", "notatki.txt", "glossary.txt", "._x.avi", "x"])
def test_problems_other_files_in_root_are_fine(root: Path, tmp_path: Path, name: str) -> None:
    _make_file(root / "Sesja" / "x.avi")
    _make_file(root / name)
    assert _folder(root, tmp_path).problems() == []


def test_problems_recordings_in_root_respect_custom_extensions(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "x.mp4")
    _make_file(root / "a.avi")
    assert _folder(root, tmp_path, extensions=[".mp4"]).problems() == []


def test_problems_no_sessions_for_empty_root(root: Path, tmp_path: Path) -> None:
    assert _folder(root, tmp_path).problems() == [paths.FolderProblem("no_sessions")]


def test_problems_no_sessions_when_no_folder_holds_a_recording(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Materiały" / "skrypt.pdf")
    (root / "Pusta").mkdir()
    _make_file(root / ".hidden" / "x.avi")
    _make_file(root / "lost+found" / "y.avi")
    _make_file(root / "Sesja" / "._z.avi")
    assert _folder(root, tmp_path).problems() == [paths.FolderProblem("no_sessions")]


def test_problems_recordings_in_root_then_no_sessions(root: Path, tmp_path: Path) -> None:
    a = _make_file(root / "a.avi")
    (root / "Pusta").mkdir()
    assert _folder(root, tmp_path).problems() == [
        paths.FolderProblem("recordings_in_root", (a,)),
        paths.FolderProblem("no_sessions"),
    ]


@pytest.mark.linux_only
@pytest.mark.skipif(POSIX_ROOT_USER, reason="root ignores permissions")
def test_problems_unreadable_root_gives_no_sessions(root: Path, tmp_path: Path) -> None:
    _make_file(root / "Sesja" / "x.avi")
    root.chmod(0)
    try:
        result = _folder(root, tmp_path).problems()
    finally:
        root.chmod(0o755)
    assert result == [paths.FolderProblem("no_sessions")]


# --- problems: defaults of home and system_dirs ----------------------------------------


def test_problems_default_system_dirs_come_from_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system = tmp_path / "sys"
    root = system / "root"
    _make_file(root / "Sesja" / "x.avi")
    monkeypatch.setattr(ard_platform, "_instance", _FakePlatform((system,)))
    folder = RootFolder(root, home=tmp_path / "home")
    assert folder.problems() == [paths.FolderProblem("system_dir")]


def test_problems_default_home_is_path_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "user"
    _make_file(home / "Sesja" / "x.avi")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    folder = RootFolder(home, system_dirs=())
    assert folder.problems() == [paths.FolderProblem("home")]


# --- review fixes: robustness and walking limits (S5a review) ---------------------------


def test_problems_survives_home_folder_that_cannot_be_determined(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_file(root / "Sesja" / "x.avi")

    def no_home(cls: type[Path]) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(no_home))
    assert RootFolder(root, system_dirs=()).problems() == []


def test_problems_survives_mount_check_error(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_file(root / "Sesja" / "x.avi")

    def broken(path: object) -> bool:
        raise OSError("volume path cannot be determined")

    monkeypatch.setattr(os.path, "ismount", broken)
    assert _folder(root, tmp_path).problems() == []


def test_problems_accepts_home_subfolder_inside_system_dir(tmp_path: Path) -> None:
    # Fedora Silverblue keeps the home folder under /var (/var/home/<user>).
    system = tmp_path / "var"
    home = system / "home" / "u"
    root = home / "src"
    _make_file(root / "Sesja" / "x.avi")
    folder = RootFolder(root, home=home, system_dirs=(system,))
    assert folder.problems() == []
    assert folder.session_dirs() == [root / "Sesja"]


@pytest.mark.linux_only
def test_problems_refuses_symlink_to_drive_root(tmp_path: Path, no_listing: list[str]) -> None:
    link = tmp_path / "usb"
    link.symlink_to(Path(tmp_path.anchor), target_is_directory=True)
    kinds = _kinds(_folder(link, tmp_path))
    assert "drive_root" in kinds
    assert "no_sessions" not in kinds
    assert no_listing == []


@pytest.mark.linux_only
def test_problems_refuses_symlink_into_system_dir(tmp_path: Path) -> None:
    system = tmp_path / "sys"
    _make_file(system / "data" / "Sesja" / "x.avi")
    link = tmp_path / "data"
    link.symlink_to(system / "data", target_is_directory=True)
    assert _folder(link, tmp_path, system_dirs=(system,)).problems() == [
        paths.FolderProblem("system_dir")
    ]


def test_session_dirs_skips_first_level_mount_points(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Choosing e.g. /media/<user> must not turn every mounted drive into a session.
    _make_file(root / "USB" / "x.avi")
    _make_file(root / "Sesja" / "x.avi")
    mounted = os.path.abspath(root / "USB")  # noqa: PTH100
    monkeypatch.setattr(os.path, "ismount", lambda p: os.path.abspath(p) == mounted)  # noqa: PTH100
    assert _folder(root, tmp_path).session_dirs() == [root / "Sesja"]


@pytest.mark.linux_only
def test_recordings_does_not_follow_link_to_a_mount_point(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive = tmp_path / "drive"
    _make_file(drive / "x.avi")
    session = root / "Sesja"
    _make_file(session / "a.avi")
    (session / "d").symlink_to(drive, target_is_directory=True)
    mounted = os.path.realpath(drive)
    monkeypatch.setattr(os.path, "ismount", lambda p: os.path.realpath(p) == mounted)
    assert _folder(root, tmp_path).recordings(session) == [session / "a.avi"]


@pytest.mark.linux_only
def test_recordings_prefers_real_folder_over_symlink_alias(root: Path, tmp_path: Path) -> None:
    # The alias sorts first; the stored rel_path must still be the real one, on every scan.
    session = root / "Sesja"
    _make_file(session / "b_real" / "x.avi")
    (session / "a_alias").symlink_to(session / "b_real", target_is_directory=True)
    assert _folder(root, tmp_path).recordings(session) == [session / "b_real" / "x.avi"]


@pytest.mark.linux_only
def test_recordings_of_two_aliases_is_deterministic(root: Path, tmp_path: Path) -> None:
    real = tmp_path / "outside"
    _make_file(real / "x.avi")
    session = root / "Sesja"
    for name in ("c_link", "a_link", "b_link"):
        (session / name).parent.mkdir(parents=True, exist_ok=True)
        (session / name).symlink_to(real, target_is_directory=True)
    assert _folder(root, tmp_path).recordings(session) == [session / "a_link" / "x.avi"]


def test_recordings_survive_realpath_and_link_check_errors(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = root / "Sesja"
    expected = [_make_file(session / "a.avi"), _make_file(session / "sub" / "b.avi")]

    def broken(*args: object, **kwargs: object) -> typing.NoReturn:
        raise OSError("cannot resolve")

    monkeypatch.setattr(os.path, "realpath", broken)
    monkeypatch.setattr(Path, "is_symlink", broken)
    folder = _folder(root, tmp_path)
    assert folder.problems() == []
    assert folder.recordings(session) == expected
