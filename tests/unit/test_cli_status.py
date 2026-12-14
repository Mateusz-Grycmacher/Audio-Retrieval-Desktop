"""`ard status` (LLD §6.6; HLD R7a, ADR-0027): read-only, also during indexing.

Synthetic data only.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from ard.core.config import ChunkingConfig
from ard.core.db import repo
from ard.core.db.lock import lock_db
from ard.core.db.types import FileInfo
from ard.ingest.chunking import params_json
from clilab import CliLab, cli_lab, make_error
from dbdata import build_schema_db, fill_versions, force_status, rel
from media import sha256
from stages import Lab

DETAIL = "no audio stream was found"


@pytest.fixture
def cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> Iterator[CliLab]:
    with cli_lab(tmp_path, monkeypatch, capfd) as lab:
        yield lab


def add(lab: Lab, name: str, status: str = "pending") -> int:
    info = FileInfo(1000, 1.0, f"fp2:{name}")
    rid = repo.add_recording(lab.conn, rel(f"Sesja 1/{name}.wav"), info)
    if status == "error":
        make_error(lab, rid, DETAIL)
    else:
        force_status(lab.conn, rid, status)
    return rid


def counted(text: str, what: str, number: int) -> bool:
    """`what` and the number beside each other, in either order."""
    space = r"[ \t:=|]*"
    return bool(
        re.search(rf"\b{what}\b{space}\b{number}\b|\b{number}\b{space}\b{what}\b", text, re.I)
    )


def test_status_counts_recordings_per_status(cli: CliLab) -> None:
    numbers = {"pending": 11, "transcribed": 12, "done": 13, "error": 14}
    with cli.prepared() as lab:
        for status, number in numbers.items():
            for i in range(number):
                add(lab, f"{status}-{i}", status)
    assert cli.status() == 0
    for status, number in numbers.items():
        assert counted(cli.out, status, number), status


def test_status_shows_every_set_of_chunking_parameters(cli: CliLab) -> None:
    with cli.prepared() as lab:
        for i, target in enumerate((37.0, 37.0, 53.0)):
            params = params_json(ChunkingConfig(target_s=target))
            fill_versions(lab.conn, add(lab, f"n{i}", "done"), chunking_params=params)
        add(lab, "old", "done")  # indexed before the parameters were stored
    assert cli.status() == 0
    assert "37" in cli.out
    assert "53" in cli.out


def test_status_failed_lists_every_reason(cli: CliLab) -> None:
    with cli.prepared() as lab:
        add(lab, "dobry", "done")
        add(lab, "zly", "error")
        old = add(lab, "stary", "error")
        lab.conn.execute(
            "UPDATE recordings SET error_msg = 'plain reason' WHERE id = ?",
            (old,),
        )
    assert cli.status("--failed") == 0
    for text in (
        "Sesja 1/zly.wav",
        "transcription",
        "ingest.audio_decode",
        DETAIL,
        "Sesja 1/stary.wav",
        "plain reason",
    ):
        assert text in cli.out
    assert "dobry" not in cli.out


def test_status_without_the_option_lists_no_recording(cli: CliLab) -> None:
    with cli.prepared() as lab:
        add(lab, "zly", "error")
    assert cli.status() == 0
    assert "zly.wav" not in cli.out
    assert counted(cli.out, "error", 1)


def test_status_failed_escapes_control_characters(cli: CliLab) -> None:
    """A database of another computer is untrusted: its texts must not control the terminal."""
    with cli.prepared() as lab:
        rid = add(lab, "zly", "error")
        lab.conn.execute(
            "UPDATE recordings SET rel_path = ?, error_msg = ? WHERE id = ?",
            ("Sesja 1/z\x1b[2J\rz.wav", "reason \x1b]0;title\x07 ł", rid),
        )
    printed = cli.replace_output("cp1252")
    assert cli.status("--failed") == 0
    text = printed()
    assert "z.wav" in text
    assert "reason" in text
    assert "\\u0142" in text
    assert not set(text.replace("\r\n", "\n")) & {"\x1b", "\x07", "\r"}


def test_status_works_while_the_database_is_locked_and_open(cli: CliLab) -> None:
    with cli.prepared() as lab:
        add(lab, "nowy")
        held = lock_db(cli.db)
        try:
            assert cli.status() == 0
        finally:
            held.close()
    assert counted(cli.out, "pending", 1)


def test_status_takes_the_database_from_the_configuration(cli: CliLab) -> None:
    with cli.prepared() as lab:
        add(lab, "nowy")
    cli.configure(db_path=cli.db)
    assert cli.run("status") == 0
    assert counted(cli.out, "pending", 1)


def test_status_of_a_missing_database_is_refused_and_creates_nothing(cli: CliLab) -> None:
    missing = cli.base / "brak" / "ard.db"
    assert cli.run("status", "--db", missing) == 2
    assert "ard.db" in cli.out
    assert not missing.parent.exists()


def test_status_of_a_file_that_is_no_database_is_refused(cli: CliLab) -> None:
    cli.db.write_text("notatki " * 500, encoding="utf-8")
    assert cli.status() == 2
    assert "db.not_ard" in cli.out


def test_status_does_not_modify_the_database(cli: CliLab) -> None:
    with cli.prepared() as lab:
        add(lab, "zly", "error")
    before = sha256(cli.db), cli.files()
    assert cli.status("--failed") == 0
    assert (sha256(cli.db), cli.files()) == before  # no lock file either


def test_status_of_an_older_database_names_the_reason(cli: CliLab) -> None:
    """It is opened read-only, so it is not migrated."""
    build_schema_db(cli.db, 1)
    assert cli.status() == 2
    assert "schema" in cli.out
