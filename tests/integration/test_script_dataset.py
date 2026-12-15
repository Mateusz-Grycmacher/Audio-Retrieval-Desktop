"""Session script of the synthetic set read by `ard.ingest.script` (LLD §6.2, §13; ADR-0038).

Needs the unpacked set in ``ARD_TEST_DATASET`` (`python -m tools.dataset fetch --out DIR`); CI
downloads it. Without the variable the tests are skipped. The set's script is a generated,
invented PDF (testdata-v2) with a running header and page-number footer.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from ard.core.paths import normalize_rel
from ard.core.text.lemma import Lemmatizer
from ard.ingest.script import SessionScript, align, read_script

SCRIPT_REL = "Historia prawa/Skrypt - historia prawa.pdf"


@pytest.fixture(scope="module")
def dataset() -> Path:
    given = os.environ.get("ARD_TEST_DATASET")
    if not given:
        pytest.skip("ARD_TEST_DATASET not set")
    return Path(given)


@pytest.fixture(scope="module")
def session_script(dataset: Path) -> SessionScript:
    return read_script(dataset / "root" / SCRIPT_REL, normalize_rel(SCRIPT_REL))


def test_dataset_script_gives_passages_from_page_one(
    dataset: Path, session_script: SessionScript
) -> None:
    assert session_script.passages
    assert session_script.passages[0].page == 1
    assert session_script.warnings == ()
    data = (dataset / "root" / SCRIPT_REL).read_bytes()
    assert session_script.sha256 == hashlib.sha256(data).hexdigest()


def test_dataset_script_passages_hold_no_running_header_or_footer(
    session_script: SessionScript,
) -> None:
    for passage in session_script.passages:
        assert "materiał dla słuchaczy" not in passage.text
        assert "Strona" not in passage.text


def test_dataset_script_terms_hold_names_of_the_script(session_script: SessionScript) -> None:
    terms = {t for p in session_script.passages for t in p.terms}
    assert terms & {"Trybonian", "Gajusz", "Gajusza"}


def test_dataset_script_passages_align_with_themselves(session_script: SessionScript) -> None:
    windows = [p.text for p in session_script.passages]
    expected = list(range(len(windows)))
    assert align(windows, session_script, Lemmatizer()) == expected
