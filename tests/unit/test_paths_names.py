"""Name validation: NameIssue, validate_rel, find_case_collisions (LLD §3.3, ADR-0002).

Covers the "Portable paths" invariant: Windows-forbidden characters and reserved
names, trailing dots/spaces, length limits and case collisions are detected on
every OS, so a database built on Linux stays playable on Windows.
"""

from __future__ import annotations

import dataclasses
import typing
import unicodedata
from pathlib import Path, PureWindowsPath

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ard.core import paths
from ard.core.paths import NameIssue, RelPath, find_case_collisions, to_abs, validate_rel


def _kinds(issues: list[NameIssue]) -> list[str]:
    return sorted(issue.kind for issue in issues)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A root folder that is never created: validation must not touch the disk."""
    return tmp_path / "root"


# --- NameIssue --------------------------------------------------------------------


def test_paths_exports_name_validation_api() -> None:
    for name in ("NameIssue", "validate_rel", "find_case_collisions"):
        assert name in paths.__all__


def test_name_issue_kind_has_no_outside_session() -> None:
    # Recordings directly in the root are a folder problem now (ADR-0022, LLD §3.2).
    hints = typing.get_type_hints(NameIssue)
    assert set(typing.get_args(hints["kind"])) == {
        "forbidden_char",
        "reserved_name",
        "trailing_dot_or_space",
        "segment_too_long",
        "path_too_long",
        "case_collision",
    }


def test_name_issue_severity_is_blocking_or_warning() -> None:
    hints = typing.get_type_hints(NameIssue)
    assert set(typing.get_args(hints["severity"])) == {"blocking", "warning"}


def test_name_issue_is_frozen() -> None:
    issue = NameIssue(RelPath("S/a.avi"), "forbidden_char", "blocking", "x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        issue.kind = "reserved_name"  # type: ignore[misc]


# --- validate_rel: clean paths ------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "S/a.avi",
        "Sesja 1/Wykład 01.avi",
        "Zażółć gęślą/jaźń ŻÓŁW.avi",
        "Sesja/Dzień 2/część A/nagranie.final.avi",
        "S/ leading space.avi",
        "S/console.avi",
        "S/com10.avi",
        "S/nullable.avi",
        "S/xcon.avi",
        "S/auxiliary",
        "S/.hidden.avi",
    ],
)
def test_validate_rel_clean_path_has_no_issues(rel: str, root: Path) -> None:
    assert validate_rel(RelPath(rel), root) == []


def test_validate_rel_does_not_touch_disk(root: Path) -> None:
    assert validate_rel(RelPath("S/a.avi"), root) == []
    assert not root.exists()


# --- validate_rel: forbidden_char -------------------------------------------------


@pytest.mark.parametrize("char", ["<", ">", ":", '"', "\\", "|", "?", "*", "\x00", "\x1f", "\t"])
def test_validate_rel_flags_forbidden_char_in_file_name(char: str, root: Path) -> None:
    rel = RelPath(f"S/a{char}b.avi")
    issues = validate_rel(rel, root)
    assert [(i.kind, i.severity) for i in issues] == [("forbidden_char", "blocking")]
    assert issues[0].rel == rel
    assert issues[0].detail


def test_validate_rel_flags_forbidden_char_in_session_folder(root: Path) -> None:
    assert _kinds(validate_rel(RelPath("Sesja?/a.avi"), root)) == ["forbidden_char"]


def test_validate_rel_reports_forbidden_char_once_per_segment(root: Path) -> None:
    issues = validate_rel(RelPath("S/a<b>c|d.avi"), root)
    assert _kinds(issues) == ["forbidden_char"]


def test_validate_rel_reports_forbidden_char_for_each_bad_segment(root: Path) -> None:
    issues = validate_rel(RelPath("S:1/a*b.avi"), root)
    assert _kinds(issues) == ["forbidden_char", "forbidden_char"]


def test_validate_rel_skips_path_length_when_segment_is_not_plain_on_root_flavour() -> None:
    # On Windows "C:x" is drive-relative, so to_abs raises; validate_rel must not.
    root = PureWindowsPath("D:/Rec")
    issues = validate_rel(RelPath("S/C:x.avi"), root)  # type: ignore[arg-type]
    assert _kinds(issues) == ["forbidden_char"]


# --- validate_rel: reserved_name --------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "S/nul.avi",
        "S/NUL.avi",
        "S/Con.tar.gz",
        "S/aux",
        "S/prn.mp4",
        "S/com1.avi",
        "S/COM9.avi",
        "S/lpt1.avi",
        "S/lpt9.x",
        "com1/a.avi",
        "S/aux.avi",
        "S/com0.avi",
        "S/LPT0.avi",
        "S/COM¹.avi",
        "S/lpt³.txt",
        "S/CONIN$.avi",
        "S/conout$",
    ],
)
def test_validate_rel_flags_reserved_name(rel: str, root: Path) -> None:
    issues = validate_rel(RelPath(rel), root)
    assert [(i.kind, i.severity) for i in issues] == [("reserved_name", "blocking")]
    assert issues[0].rel == RelPath(rel)
    assert issues[0].detail


@pytest.mark.parametrize("rel", ["S/nul .avi", "S/con .avi"])
def test_validate_rel_reserved_name_ignores_trailing_spaces_of_stem(rel: str, root: Path) -> None:
    assert _kinds(validate_rel(RelPath(rel), root)) == ["reserved_name"]


# --- validate_rel: trailing_dot_or_space ------------------------------------------


@pytest.mark.parametrize(
    "rel",
    ["S/a.avi.", "S/a.avi ", "Sesja /a.avi", "Sesja./a.avi", "S/a.avi. ", "S/a.avi.."],
)
def test_validate_rel_flags_trailing_dot_or_space(rel: str, root: Path) -> None:
    issues = validate_rel(RelPath(rel), root)
    assert [(i.kind, i.severity) for i in issues] == [("trailing_dot_or_space", "blocking")]
    assert issues[0].rel == RelPath(rel)


def test_validate_rel_reports_several_kinds_for_one_segment(root: Path) -> None:
    rel = RelPath("S/nul.")
    issues = validate_rel(rel, root)
    assert _kinds(issues) == ["reserved_name", "trailing_dot_or_space"]
    assert all(i.rel == rel and i.severity == "blocking" for i in issues)


def test_validate_rel_reports_kinds_in_different_segments(root: Path) -> None:
    issues = validate_rel(RelPath("aux /a|b.avi."), root)
    assert _kinds(issues) == [
        "forbidden_char",
        "reserved_name",
        "trailing_dot_or_space",
        "trailing_dot_or_space",
    ]


# --- validate_rel: segment_too_long -----------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "a" * 255,
        "ż" * 251 + ".avi",
        "𝄞" * 125 + "abcde",  # 250 + 5 = 255 UTF-16 code units
    ],
)
def test_validate_rel_accepts_segment_of_255_utf16_units(name: str, root: Path) -> None:
    rel = RelPath(f"S/{name}")
    assert "segment_too_long" not in _kinds(validate_rel(rel, root))


@pytest.mark.parametrize(
    "name",
    [
        "a" * 256,
        "ż" * 252 + ".avi",
        "𝄞" * 125 + "abcdef",  # 128 code points, but 256 UTF-16 code units
        "𝄞" * 128,  # 128 code points, 256 UTF-16 code units
    ],
)
def test_validate_rel_flags_segment_longer_than_255_utf16_units(name: str, root: Path) -> None:
    rel = RelPath(f"S/{name}")
    issues = [i for i in validate_rel(rel, root) if i.kind == "segment_too_long"]
    assert [(i.rel, i.severity) for i in issues] == [(rel, "blocking")]


def test_validate_rel_flags_too_long_session_folder(root: Path) -> None:
    rel = RelPath("ś" * 256 + "/a.avi")
    assert "segment_too_long" in _kinds(validate_rel(rel, root))


# --- validate_rel: path_too_long --------------------------------------------------


def _rel_with_abs_length(root: Path, total: int) -> RelPath:
    """A clean RelPath whose to_abs(rel, root) is exactly ``total`` characters long."""
    session = "Sesja"
    base = len(str(root / session)) + 1  # + separator before the file name
    suffix = ".avi"
    budget = total - base - len(suffix)
    assert budget > 0, "tmp_path is too long for this test"
    segments: list[str] = []
    while budget > 101:  # keep every segment well under 255 and leave room for the file
        segments.append("d" * 100)
        budget -= 101  # 100 characters + separator
    segments.append("f" * budget + suffix)
    rel = RelPath("/".join([session, *segments]))
    assert len(str(to_abs(rel, root))) == total
    return rel


def test_validate_rel_accepts_absolute_path_of_259_chars(root: Path) -> None:
    rel = _rel_with_abs_length(root, 259)
    assert validate_rel(rel, root) == []


def test_validate_rel_warns_when_absolute_path_exceeds_259_chars(root: Path) -> None:
    rel = _rel_with_abs_length(root, 260)
    issues = validate_rel(rel, root)
    assert [(i.kind, i.severity, i.rel) for i in issues] == [("path_too_long", "warning", rel)]
    assert issues[0].detail


def test_validate_rel_counts_path_length_in_utf16_units(root: Path) -> None:
    # 255 code points, but every "𝄞" is two UTF-16 units, so Windows sees more than 259.
    clean = _rel_with_abs_length(root, 255)
    session, rest = clean.split("/", 1)
    rel = RelPath(f"{session}/{'𝄞' * 5}{rest[5:]}")  # 255 + 5 = 260 units
    assert len(str(to_abs(rel, root))) == 255
    assert _kinds(validate_rel(rel, root)) == ["path_too_long"]


def test_validate_rel_reports_path_too_long_once(root: Path) -> None:
    rel = _rel_with_abs_length(root, 600)
    assert _kinds(validate_rel(rel, root)) == ["path_too_long"]


# --- validate_rel: kinds it never reports -----------------------------------------


@pytest.mark.parametrize("rel", ["S/a.avi", "S/A.avi", "s/a.avi", "S/nul.", "S/a|b.avi"])
def test_validate_rel_never_reports_case_collision(rel: str, root: Path) -> None:
    assert "case_collision" not in _kinds(validate_rel(RelPath(rel), root))


# --- validate_rel: properties -----------------------------------------------------

_SAFE_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ąćęłńóśźżĄĆĘŁŃÓŚŹŻ-_ ."
_SAFE_SEGMENT = st.text(alphabet=_SAFE_CHARS, min_size=0, max_size=40).map(
    # "Z" prefix: no reserved name starts with Z; "x" suffix: no trailing dot or space.
    lambda s: f"Z{s}x"
)
_FORBIDDEN = st.sampled_from(list('<>:"\\|?*') + [chr(c) for c in range(0x20)])


@settings(max_examples=100)
@given(segments=st.lists(_SAFE_SEGMENT, min_size=2, max_size=4))
def test_validate_rel_safe_segments_have_no_issues(segments: list[str]) -> None:
    rel = RelPath("/".join(segments))
    assert validate_rel(rel, Path("r")) == []


@settings(max_examples=100)
@given(
    segments=st.lists(_SAFE_SEGMENT, min_size=2, max_size=4),
    char=_FORBIDDEN,
    data=st.data(),
)
def test_validate_rel_any_forbidden_char_is_flagged(
    segments: list[str], char: str, data: st.DataObject
) -> None:
    index = data.draw(st.integers(0, len(segments) - 1))
    seg = segments[index]
    pos = data.draw(st.integers(1, len(seg) - 1))
    segments[index] = seg[:pos] + char + seg[pos:]
    rel = RelPath("/".join(segments))
    assert _kinds(validate_rel(rel, Path("r"))) == ["forbidden_char"]


# --- find_case_collisions ---------------------------------------------------------


def _rels(*items: str) -> list[RelPath]:
    return [RelPath(i) for i in items]


def test_find_case_collisions_empty_input_returns_empty() -> None:
    assert find_case_collisions([]) == []


def test_find_case_collisions_distinct_names_return_empty() -> None:
    assert find_case_collisions(_rels("S/a.avi", "S/b.avi", "T/a.avi", "S/sub/a.avi")) == []


def test_find_case_collisions_identical_duplicates_are_not_collisions() -> None:
    assert find_case_collisions(_rels("S/a.avi", "S/a.avi")) == []


def test_find_case_collisions_flags_both_paths_differing_in_file_case() -> None:
    issues = find_case_collisions(_rels("S/a.avi", "S/A.avi"))
    assert [(i.rel, i.kind, i.severity) for i in issues] == [
        (RelPath("S/A.avi"), "case_collision", "blocking"),
        (RelPath("S/a.avi"), "case_collision", "blocking"),
    ]


def test_find_case_collisions_detail_names_the_other_path() -> None:
    issues = find_case_collisions(_rels("S/a.avi", "S/A.avi"))
    by_rel = {i.rel: i for i in issues}
    assert "S/A.avi" in by_rel[RelPath("S/a.avi")].detail
    assert "S/a.avi" in by_rel[RelPath("S/A.avi")].detail


def test_find_case_collisions_flags_collision_in_folder_segment() -> None:
    issues = find_case_collisions(_rels("S/a.avi", "s/a.avi"))
    assert sorted(i.rel for i in issues) == _rels("S/a.avi", "s/a.avi")
    assert {i.kind for i in issues} == {"case_collision"}


def test_find_case_collisions_flags_polish_letters_case() -> None:
    issues = find_case_collisions(_rels("S/ŁÓDŹ.avi", "S/łódź.avi"))
    assert sorted(i.rel for i in issues) == _rels("S/ŁÓDŹ.avi", "S/łódź.avi")


def test_find_case_collisions_matches_nfd_input_against_nfc() -> None:
    nfd = unicodedata.normalize("NFD", "S/Żółw.avi")
    issues = find_case_collisions(_rels(nfd, "S/żółw.avi"))
    assert sorted(i.rel for i in issues) == sorted(_rels(nfd, "S/żółw.avi"))
    assert {i.kind for i in issues} == {"case_collision"}


def test_find_case_collisions_uses_casefold_conservatively_for_sharp_s() -> None:
    # NTFS would not collide these, but casefold does; the conservative rule blocks them.
    issues = find_case_collisions(_rels("S/Straße.avi", "S/STRASSE.avi"))
    assert sorted(i.rel for i in issues) == _rels("S/STRASSE.avi", "S/Straße.avi")


def test_find_case_collisions_reports_every_member_of_a_group() -> None:
    issues = find_case_collisions(_rels("S/a.avi", "S/A.avi", "S/a.AVI"))
    assert [i.rel for i in issues] == _rels("S/A.avi", "S/a.AVI", "S/a.avi")
    for issue in issues:
        others = {"S/a.avi", "S/A.avi", "S/a.AVI"} - {issue.rel}
        assert all(other in issue.detail for other in others)


def test_find_case_collisions_reports_each_distinct_rel_once_despite_duplicates() -> None:
    issues = find_case_collisions(_rels("S/a.avi", "S/a.avi", "S/A.avi"))
    assert [i.rel for i in issues] == _rels("S/A.avi", "S/a.avi")


def test_find_case_collisions_output_is_sorted_by_rel_across_groups() -> None:
    issues = find_case_collisions(_rels("T/x.avi", "S/b.avi", "t/X.avi", "S/B.avi", "S/c.avi"))
    rels = [i.rel for i in issues]
    assert rels == _rels("S/B.avi", "S/b.avi", "T/x.avi", "t/X.avi")


def test_find_case_collisions_flags_folders_differing_in_case() -> None:
    # On Windows both sessions would merge into one folder.
    issues = find_case_collisions(_rels("Sesja/x.avi", "SESJA/y.avi", "Inna/z.avi"))
    assert [i.rel for i in issues] == _rels("SESJA/y.avi", "Sesja/x.avi")
    assert "Sesja/x.avi" in issues[0].detail
    assert "SESJA/y.avi" in issues[1].detail


def test_find_case_collisions_flags_file_and_folder_differing_in_case() -> None:
    issues = find_case_collisions(_rels("S/a", "S/A/b.avi"))
    assert [i.rel for i in issues] == _rels("S/A/b.avi", "S/a")


def test_find_case_collisions_same_folder_spelling_is_not_a_collision() -> None:
    assert find_case_collisions(_rels("S/a/x.avi", "S/a/y.avi", "S/b")) == []


def test_find_case_collisions_uses_canonical_caseless_key() -> None:
    # casefold of "ǰ" decomposes; the key must still match its NFD-spelled twin.
    issues = find_case_collisions(_rels("S/ǰ.avi", unicodedata.normalize("NFD", "S/J̌.avi")))
    assert len(issues) == 2


def test_find_case_collisions_accepts_any_iterable() -> None:
    issues = find_case_collisions(r for r in _rels("S/a.avi", "S/A.avi"))
    assert len(issues) == 2
