"""The synthetic lecture set against the real decoder (LLD §13; HLD §10).

Needs the unpacked set in ``ARD_TEST_DATASET`` (`python -m tools.dataset fetch --out DIR`); CI
downloads it. Without the variable the tests are skipped.
"""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.paths import RootFolder
from ard.ingest.audio import load_audio
from ard.ingest.job import plan_job


@pytest.fixture(scope="module")
def dataset() -> Path:
    given = os.environ.get("ARD_TEST_DATASET")
    if not given:
        pytest.skip("ARD_TEST_DATASET not set")
    return Path(given)


def recordings_in_manifest(dataset: Path) -> list[str]:
    """The recordings the set declares; every other expectation is checked against them."""
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    names = sorted(n.removeprefix("root/") for n in manifest if n.endswith(".avi"))
    assert len(names) >= 6  # v1 holds six, later versions add to them
    return names


def references(dataset: Path) -> list[dict[str, Any]]:
    files = sorted((dataset / "reference").glob("*/*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def test_every_lecture_is_decoded_to_its_full_length(dataset: Path) -> None:
    found = references(dataset)
    assert sorted(r["rel_path"] for r in found) == recordings_in_manifest(dataset)
    for reference in found:
        audio = load_audio(dataset / "root" / reference["rel_path"])
        # An MP3 stream is padded to whole frames by the encoder.
        assert audio.media.duration_s == pytest.approx(reference["duration_s"], abs=0.15)
        assert reference["sentences"][-1]["end_s"] < audio.media.duration_s


def test_scan_finds_the_lectures_of_the_set(dataset: Path, tmp_path: Path) -> None:
    root = RootFolder(dataset / "root", home=tmp_path / "home", system_dirs=())
    with closing(open_db(tmp_path / "ard.db", create=True)) as conn:
        plan = plan_job(conn, root)
        rows = {row.rel_path: row.fingerprint for row in repo.list_recordings(conn)}
    assert sorted(row.rel_path for row in plan.selected) == recordings_in_manifest(dataset)
    assert plan.skipped_files == ()
    queries = json.loads((dataset / "reference" / "queries.yaml").read_text(encoding="utf-8"))
    assert rows == {r["rel_path"]: r["fingerprint"] for r in queries["recordings"]}


def test_queries_point_into_their_recordings(dataset: Path) -> None:
    lengths = {r["rel_path"]: r["duration_s"] for r in references(dataset)}
    queries = json.loads((dataset / "reference" / "queries.yaml").read_text(encoding="utf-8"))
    assert {p["rel_path"] for q in queries["queries"] for p in q["relevant"]} == set(lengths)
    assert len(queries["queries"]) >= 10 * len(lengths)
    for query in queries["queries"]:
        for place in query["relevant"]:
            assert 0 <= place["start_s"] < place["end_s"] < lengths[place["rel_path"]]
