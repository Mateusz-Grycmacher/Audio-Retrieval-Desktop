"""Build self-test and the ``--version`` / ``selftest`` CLI additions (LLD §11.3, §1).

The fast tests drive ``run_checks`` and ``main`` with fake checks (plain callables);
``default_checks`` is only inspected, never run. One ``slow`` test runs the real
default checks in the dev environment (Qt offscreen, no GPU required).

``ard.selftest`` is imported inside each test, so a missing module fails each test
individually instead of erroring the whole file at collection.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import multiprocessing
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

import pytest

DEFAULT_CHECK_NAMES = [
    "version",
    "qt",
    "av",
    "database",
    "onnxruntime",
    "ctranslate2",
    "lemmatizer",
    "device",
]


def _selftest() -> ModuleType:
    return importlib.import_module("ard.selftest")


def _passing(detail: str) -> Callable[[], str]:
    return lambda: detail


def _raising(exc: Exception) -> Callable[[], str]:
    def check() -> str:
        raise exc

    return check


def _use_fake_default_checks(
    monkeypatch: pytest.MonkeyPatch, checks: Sequence[tuple[str, Callable[[], str]]]
) -> list[Path]:
    """Replaces ``default_checks``; returns the list that collects the work_dir it got."""
    seen: list[Path] = []

    def fake_default_checks(work_dir: Path) -> list[tuple[str, Callable[[], str]]]:
        seen.append(work_dir)
        return list(checks)

    monkeypatch.setattr(_selftest(), "default_checks", fake_default_checks)
    return seen


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """``ard.__main__`` with its process-wide side effects contained."""
    monkeypatch.setattr(multiprocessing, "set_start_method", lambda *a, **k: None)
    monkeypatch.setattr(multiprocessing, "freeze_support", lambda: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return importlib.import_module("ard.__main__")


# --- run_checks -----------------------------------------------------------------------


def test_run_checks_all_passing_returns_results_in_given_order() -> None:
    selftest = _selftest()
    results = selftest.run_checks(
        [("first", _passing("one")), ("second", _passing("two")), ("third", _passing("three"))]
    )
    assert results == [
        selftest.CheckResult("first", True, "one"),
        selftest.CheckResult("second", True, "two"),
        selftest.CheckResult("third", True, "three"),
    ]


@pytest.mark.parametrize(
    ("exc", "detail"),
    [
        (RuntimeError("boom"), "RuntimeError: boom"),
        (ValueError("bad value"), "ValueError: bad value"),
        (OSError("no such file"), "OSError: no such file"),
    ],
)
def test_run_checks_raising_check_is_failed_with_type_and_message(
    exc: Exception, detail: str
) -> None:
    selftest = _selftest()
    [result] = selftest.run_checks([("broken", _raising(exc))])
    assert result == selftest.CheckResult("broken", False, detail)


def test_run_checks_continues_after_a_failing_check() -> None:
    selftest = _selftest()
    calls: list[str] = []

    def later() -> str:
        calls.append("later")
        return "fine"

    results = selftest.run_checks(
        [("before", _passing("a")), ("broken", _raising(RuntimeError("boom"))), ("after", later)]
    )
    assert [(r.name, r.ok) for r in results] == [
        ("before", True),
        ("broken", False),
        ("after", True),
    ]
    assert calls == ["later"]


def test_run_checks_empty_returns_empty_list() -> None:
    assert _selftest().run_checks([]) == []


def test_check_result_is_frozen_dataclass() -> None:
    selftest = _selftest()
    result = selftest.CheckResult("name", True, "detail")
    assert dataclasses.is_dataclass(result)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.ok = False  # type: ignore[misc]


# --- selftest.main ----------------------------------------------------------------------


def test_main_all_passing_prints_ok_lines_and_passed_and_returns_0(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fake_default_checks(monkeypatch, [("alpha", _passing("1.0")), ("beta", _passing("cpu"))])

    code = _selftest().main([])

    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        "ok   alpha: 1.0",
        "ok   beta: cpu",
        "selftest passed",
    ]


def test_main_with_failing_check_prints_fail_line_and_count_and_returns_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fake_default_checks(
        monkeypatch,
        [
            ("alpha", _passing("1.0")),
            ("beta", _raising(RuntimeError("boom"))),
            ("gamma", _passing("ok")),
        ],
    )

    code = _selftest().main([])

    assert code == 1
    assert capsys.readouterr().out.splitlines() == [
        "ok   alpha: 1.0",
        "FAIL beta: RuntimeError: boom",
        "ok   gamma: ok",
        "selftest failed (1 of 3)",
    ]


def test_main_counts_every_failed_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fake_default_checks(
        monkeypatch,
        [("alpha", _raising(ValueError("x"))), ("beta", _raising(ImportError("y")))],
    )

    code = _selftest().main([])

    assert code == 1
    assert capsys.readouterr().out.splitlines()[-1] == "selftest failed (2 of 2)"


def test_main_passes_existing_temp_work_dir_and_removes_it_afterwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existed_during_check: list[bool] = []

    def probe() -> str:
        existed_during_check.append(seen[0].is_dir())
        return "probed"

    seen = _use_fake_default_checks(monkeypatch, [("probe", probe)])

    assert _selftest().main([]) == 0
    assert len(seen) == 1
    assert existed_during_check == [True]
    assert not seen[0].exists()


def test_main_removes_work_dir_even_when_a_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def write_then_fail() -> str:
        (seen[0] / "leftover.db").write_bytes(b"x")
        raise RuntimeError("boom")

    seen = _use_fake_default_checks(monkeypatch, [("broken", write_then_fail)])

    assert _selftest().main([]) == 1
    assert not seen[0].exists()


# --- default_checks ---------------------------------------------------------------------


def test_default_checks_names_in_documented_order(tmp_path: Path) -> None:
    checks = _selftest().default_checks(tmp_path)
    assert [name for name, _ in checks] == DEFAULT_CHECK_NAMES
    assert all(callable(check) for _, check in checks)


def _default_check(work_dir: Path, name: str) -> Callable[[], str]:
    found: list[Callable[[], str]] = [
        check for check_name, check in _selftest().default_checks(work_dir) if check_name == name
    ]
    assert len(found) == 1, f"no default check {name!r}"
    return found[0]


def test_lemmatizer_check_passes_and_reports_dictionary_id(tmp_path: Path) -> None:
    import morfeusz2

    dictionary_id = morfeusz2.Morfeusz(generate=False, expand_tags=False).dict_id()
    [result] = _selftest().run_checks([("lemmatizer", _default_check(tmp_path, "lemmatizer"))])
    assert result.ok, result.detail
    assert dictionary_id in result.detail


@pytest.mark.parametrize(
    "analysis",
    [[("umowie",)], [], [("umowie", "umowy")]],
    ids=["surface_only", "no_words", "wrong_lemma"],
)
def test_lemmatizer_check_fails_without_expected_lemma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, analysis: list[tuple[str, ...]]
) -> None:
    from ard.core.text import lemma

    monkeypatch.setattr(lemma.Lemmatizer, "analyse", lambda self, text: analysis)
    [result] = _selftest().run_checks([("lemmatizer", _default_check(tmp_path, "lemmatizer"))])
    assert result.ok is False


# --- ard.__main__ -----------------------------------------------------------------------


def test_cli_version_prints_ard_version_and_exits_0(
    cli: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"ard {importlib.metadata.version('ard')}"


@pytest.mark.parametrize("exit_code", [0, 1])
def test_cli_selftest_delegates_to_selftest_main_and_returns_its_code(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    calls: list[object] = []

    def fake_main(argv: Sequence[str] | None = None) -> int:
        calls.append(argv)
        return exit_code

    monkeypatch.setattr(_selftest(), "main", fake_main)

    assert cli.main(["selftest"]) == exit_code
    assert len(calls) == 1


# --- real run (dev environment) ---------------------------------------------------------


@pytest.mark.slow
def test_selftest_real_run_passes_every_default_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    code = _selftest().main([])

    lines = capsys.readouterr().out.splitlines()
    assert all(line.startswith("ok   ") for line in lines[:-1]), lines
    assert [line.split(":", 1)[0][5:] for line in lines[:-1]] == DEFAULT_CHECK_NAMES
    assert lines[-1] == "selftest passed"
    assert code == 0


# --- process-wide setup of the entry point (HLD R3, §8.4) ---------------------------


def test_cli_sets_offline_mode_and_spawn_before_dispatching(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(multiprocessing, "freeze_support", lambda: calls.append(("freeze", None)))
    monkeypatch.setattr(
        multiprocessing,
        "set_start_method",
        lambda method, force=False: calls.append(("start_method", (method, force))),
    )

    def fake_selftest_main(argv: object) -> int:
        calls.append(("dispatch", os.environ.get("HF_HUB_OFFLINE")))
        return 0

    monkeypatch.setattr(_selftest(), "main", fake_selftest_main)

    assert cli.main(["selftest"]) == 0
    assert calls == [("freeze", None), ("start_method", ("spawn", True)), ("dispatch", "1")]
