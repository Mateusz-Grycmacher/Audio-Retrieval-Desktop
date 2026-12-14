"""Stage B: chunks and vectors of every transcribed recording (LLD §6.5, §6.4; ADR-0033).

A real database and `FakeEmbedder`; the recordings have no files, because stage B never reads
them. `stages.Lab` runs the stage and checks the message protocol after every run. Synthetic
data only.
"""

from __future__ import annotations

import pickle
import shutil
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from ard.core import errors
from ard.core.config import ChunkingConfig
from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.types import FileInfo, IndexInfo
from ard.ingest import chunking, messages
from dbdata import (
    check_fts_integrity,
    chunk_count,
    force_status,
    fts_rowids,
    insert_chunks,
    snapshot,
    write_index_meta,
)
from fakes import CountingFlag, FakeASR, FakeEmbedder, StateFlag
from stages import APP_VERSION, INDEX, SCRIPT, Lab, assert_clean, simple_stem

A, B, C = "Sesja 1/a.avi", "Sesja 1/b.avi", "Sesja 2/czesc 1/c.avi"


def texts(tag: str, count: int = 30) -> list[str]:
    """Sentences with words unique to `tag`; 5 s each, so 30 of them make several chunks."""
    return [f"Zdanie {tag}{i} omawia temat numer {i} bardzo krótko." for i in range(count)]


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    made = Lab(tmp_path / "lab")
    try:
        yield made
    finally:
        made.close()


# --- happy path ------------------------------------------------------------------------------


def test_embedding_sends_the_documented_messages(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    result = lab.embed(lab.job(a, b))
    assert lab.messages == [
        messages.StageStarted(stage="embedding", total_recordings=2),
        messages.RecordingStarted(recording_id=a, rel_path=A, duration_s=150.0),
        messages.RecordingDone(recording_id=a, status="done"),
        messages.RecordingStarted(recording_id=b, rel_path=B, duration_s=150.0),
        messages.RecordingDone(recording_id=b, status="done"),
        messages.StageFinished(
            stage="embedding", outcome="completed", done=(a, b), failed=(), error=None
        ),
    ]
    assert result == lab.messages[-1]


@pytest.mark.parametrize("context_prefix", [True, False])
def test_embedding_stores_the_chunks_of_the_segments(lab: Lab, context_prefix: bool) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    params = ChunkingConfig(target_s=20.0, context_prefix=context_prefix)
    embedder = FakeEmbedder()
    lab.embed(lab.job(a, chunking=params), embedder)
    context = chunking.make_context("Sesja 1", "a.avi", embedder.count_tokens)
    expected = chunking.make_chunks(
        lab.segments(a),
        params,
        count_tokens=embedder.count_tokens,
        stem=simple_stem,
        context=context if context_prefix else "",
    )
    assert len(expected) > 2
    sql = (
        "SELECT start_s, end_s, seg_from, seg_to, text, text_stem FROM chunks "
        "WHERE recording_id = ? ORDER BY idx"
    )
    assert lab.conn.execute(sql, (a,)).fetchall() == [
        (c.start_s, c.end_s, c.seg_from, c.seg_to, c.text, c.text_stem) for c in expected
    ]


def test_embedding_stores_params_version_and_index_info(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    before = lab.row(a)
    params = ChunkingConfig(target_s=20.0)
    lab.embed(lab.job(a, chunking=params))
    row = lab.row(a)
    assert (row.status, row.chunking_params) == ("done", chunking.params_json(params))
    assert (row.index_app_version, row.asr_app_version) == (APP_VERSION, before.asr_app_version)
    assert row.processed_at is not None
    assert repo.read_index_info(lab.conn) == INDEX


@pytest.mark.parametrize(
    ("rel_path", "names"), [(A, ("Sesja 1", "a.avi")), (C, ("Sesja 2", "c.avi"))]
)
def test_embedding_embeds_exactly_the_context_and_the_chunk_text(
    lab: Lab, rel_path: str, names: tuple[str, str]
) -> None:
    rid = lab.add_transcribed(rel_path, texts("alfa"))
    embedder = FakeEmbedder()
    lab.embed(lab.job(rid), embedder)
    context = chunking.make_context(*names, embedder.count_tokens)
    embedded = [text for call in embedder.calls for text in call.texts]
    assert embedded == [context + text for text in lab.chunk_texts(rid)]
    assert len(embedded) > 1


def test_embedding_without_the_context_prefix_embeds_the_chunk_text(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    embedder = FakeEmbedder()
    lab.embed(lab.job(a, chunking=ChunkingConfig(context_prefix=False)), embedder)
    embedded = [text for call in embedder.calls for text in call.texts]
    assert embedded == lab.chunk_texts(a)


def test_embedding_makes_the_recording_searchable(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    embedder = FakeEmbedder()
    lab.embed(lab.job(a, b), embedder)
    check_fts_integrity(lab.conn)

    sql = "SELECT id, text, recording_id FROM chunks"
    chunks = {row[0]: (row[1], row[2]) for row in lab.conn.execute(sql)}
    by_word = fts_rowids(lab.conn, "beta17")
    assert by_word
    assert all(chunks[i][1] == b and "beta17" in chunks[i][0] for i in by_word)

    context = chunking.make_context("Sesja 1", "b.avi", embedder.count_tokens)
    wanted = max(by_word)
    query = embedder.embed_query(context + chunks[wanted][0]).astype("<f4").tobytes()
    (nearest,) = lab.conn.execute(
        "SELECT chunk_id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = 1", (query,)
    ).fetchall()
    assert nearest[0] == wanted
    assert nearest[1] == pytest.approx(0.0, abs=1e-3)


def test_embedding_of_a_recording_without_speech_is_done_without_chunks(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, []), lab.add_transcribed(B, texts("beta"))
    result = lab.embed(lab.job(a, b))
    assert result.done == (a, b)
    assert (lab.status(a), chunk_count(lab.conn, a)) == ("done", 0)
    assert chunk_count(lab.conn, b) > 0


def test_embedding_works_without_the_source_folder(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    shutil.rmtree(lab.root)
    result = lab.embed(lab.job(a))
    assert (result.outcome, result.done) == ("completed", (a,))


# --- queue -----------------------------------------------------------------------------------


def test_embedding_follows_the_order_of_the_job(lab: Lab) -> None:
    ids = [lab.add_transcribed(path, texts("alfa", 2)) for path in (A, B, C)]
    result = lab.embed(lab.job(ids[2], ids[0], ids[1]))
    assert lab.started() == [ids[2], ids[0], ids[1]]
    assert result.done == (ids[2], ids[0], ids[1])


@pytest.mark.parametrize("status", ["pending", "done", "error"])
def test_embedding_skips_recordings_that_are_not_transcribed(lab: Lab, status: str) -> None:
    a, b = lab.add_transcribed(A, texts("alfa", 2)), lab.add_transcribed(B, texts("beta", 2))
    force_status(lab.conn, a, status)
    before = lab.row(a)
    result = lab.embed(lab.job(a, b))
    assert lab.messages[0].total_recordings == 1
    assert (lab.started(), result.done) == ([b], (b,))
    assert lab.row(a) == before


def test_embedding_of_the_same_job_again_processes_nothing(lab: Lab) -> None:
    job = lab.job(lab.add_transcribed(A, texts("alfa")))
    lab.embed(job)
    before = snapshot(lab.conn)
    embedder = FakeEmbedder()
    result = lab.embed(job, embedder)
    assert lab.messages == [messages.StageStarted("embedding", 0), result]
    assert (result.outcome, result.done) == ("completed", ())
    assert embedder.calls == []
    assert snapshot(lab.conn) == before


def test_both_stages_take_the_same_job(lab: Lab) -> None:
    good, damaged = lab.add_audio("Sesja 1/a.wav"), lab.add_damaged("Sesja 1/b.avi")
    job = lab.job(good, damaged)
    assert lab.transcribe(job, FakeASR(script=SCRIPT)).done == (good,)
    result = lab.embed(job)
    assert (result.done, result.failed) == ((good,), ())
    assert (lab.status(good), lab.status(damaged)) == ("done", "error")
    assert lab.stored_failure(damaged).stage == "transcription"
    assert lab.chunk_texts(good) == ["Pierwsze zdanie. Drugie zdanie."]


# --- stopping and cancelling -----------------------------------------------------------------


def test_embedding_stop_after_current_still_processes_the_first(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa", 2)), lab.add_transcribed(B, texts("beta", 2))
    result = lab.embed(lab.job(a, b), stop=CountingFlag(0))
    assert (result.outcome, result.done) == ("stopped", (a,))
    assert (lab.status(a), lab.status(b)) == ("done", "transcribed")


def test_embedding_stop_with_nothing_left_is_completed(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa", 2))
    assert lab.embed(lab.job(a), stop=CountingFlag(0)).outcome == "completed"


def test_embedding_cancelled_at_any_checkpoint_keeps_recordings_whole(tmp_path: Path) -> None:
    for checks in range(200):
        lab = Lab(tmp_path / str(checks))
        with closing(lab):
            ids = [lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))]
            job = lab.job(*ids)
            before = {rid: (lab.row(rid), lab.segments(rid)) for rid in ids}
            embedder = FakeEmbedder(batch_size=1)
            result = lab.embed(job, embedder, cancel=CountingFlag(checks))
            if result.outcome == "completed":
                # Before the recording, after chunking, per batch and before the write.
                assert checks >= 2 * 3 + len(embedder.batches)
                break
            assert (result.outcome, result.failed) == ("cancelled", ())
            for rid in ids:
                if rid in result.done:
                    assert lab.status(rid) == "done"
                    assert chunk_count(lab.conn, rid) > 1
                else:
                    assert (lab.row(rid), lab.segments(rid)) == before[rid]
                    assert chunk_count(lab.conn, rid) == 0
            check_fts_integrity(lab.conn)

            again = lab.embed(job)
            assert again.outcome == "completed"
            assert result.done + again.done == tuple(ids)
            assert [lab.status(rid) for rid in ids] == ["done", "done"]
    else:
        pytest.fail("the stage never completed")


def test_embedding_cancelled_before_the_start_does_nothing(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    embedder = FakeEmbedder()
    result = lab.embed(lab.job(a), embedder, cancel=CountingFlag(0))
    assert lab.messages == [messages.StageStarted("embedding", 1), result]
    assert result.outcome == "cancelled"
    assert embedder.calls == []


def test_embedding_cancelled_during_chunking_embeds_nothing(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    embedder = FakeEmbedder()
    stemmed: list[str] = []

    def stem(text: str) -> str:
        stemmed.append(text)
        return text

    result = lab.embed(lab.job(a), embedder, stem=stem, cancel=StateFlag(lambda: bool(stemmed)))
    assert stemmed
    assert (result.outcome, embedder.batches) == ("cancelled", [])
    assert lab.status(a) == "transcribed"


def test_embedding_cancelled_after_the_last_batch_is_not_written(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    embedder = FakeEmbedder()  # all chunks in one batch
    begun = lab.count_transactions()
    result = lab.embed(lab.job(a), embedder, cancel=StateFlag(lambda: bool(embedder.batches)))
    assert len(embedder.batches) == 1
    assert (result.outcome, lab.status(a), begun) == ("cancelled", "transcribed", [])


# --- embedding model mismatch ----------------------------------------------------------------


def test_embedding_with_another_model_than_the_database_embeds_nothing(lab: Lab) -> None:
    old = lab.add_transcribed(C, ["Stare zdanie."])
    insert_chunks(lab.conn, old, "gamma")
    force_status(lab.conn, old, "done")
    write_index_meta(lab.conn, "other-model", "rev-9", 1024)
    a = lab.add_transcribed(A, texts("alfa"))
    before = snapshot(lab.conn)
    embedder = FakeEmbedder()
    result = lab.embed(lab.job(a), embedder)
    assert lab.messages == [messages.StageStarted("embedding", 1), result]
    assert (result.outcome, result.done, result.failed) == ("failed", (), ())
    assert type(result.error) is errors.EmbeddingMismatch
    assert "other-model" in result.error.params["other"]
    assert embedder.calls == []
    assert snapshot(lab.conn) == before


def test_embedding_into_a_database_without_chunks_accepts_a_new_model(lab: Lab) -> None:
    write_index_meta(lab.conn, "other-model", "rev-9", 1024)
    new = IndexInfo("fake-embedder", "rev-2", 1024)
    a = lab.add_transcribed(A, texts("alfa"))
    assert lab.embed(lab.job(a), index=new).done == (a,)
    assert repo.read_index_info(lab.conn) == new


# --- failures of the recording itself --------------------------------------------------------


def _assert_first_failed(lab: Lab, a: int, b: int, result: Any) -> None:
    """`a` is stored as failed with its transcript kept, `b` is finished."""
    assert lab.failed() == [(a, errors.EmbeddingFailed, True)]
    assert (result.outcome, result.done) == ("completed", (b,))
    assert (lab.status(a), lab.status(b)) == ("error", "done")
    assert (len(lab.segments(a)), chunk_count(lab.conn, a)) == (30, 0)
    reason = lab.stored_failure(a)
    assert (reason.stage, reason.code) == ("embedding", "ingest.embedding")
    check_fts_integrity(lab.conn)


def test_embedding_non_finite_vectors_fail_only_their_recording(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    result = lab.embed(lab.job(a, b), FakeEmbedder(nan_for="alfa17"))
    _assert_first_failed(lab, a, b, result)


def test_embedding_error_of_the_embedder_fails_only_its_recording(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))

    def fail_first(index: int, _: Sequence[str]) -> None:
        if index == 0:
            raise errors.EmbeddingFailed("the embedding model gave non-finite values")

    result = lab.embed(lab.job(a, b), FakeEmbedder(on_call=fail_first))
    _assert_first_failed(lab, a, b, result)


def test_embedding_value_error_of_chunking_fails_only_its_recording(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))

    def stem(text: str) -> str:
        if "alfa" in text:
            raise ValueError("bad text")
        return text

    result = lab.embed(lab.job(a, b), stem=stem)
    _assert_first_failed(lab, a, b, result)


def test_embedding_failed_recording_continues_with_stage_b_after_a_reset(lab: Lab) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    job = lab.job(a)
    lab.embed(job, FakeEmbedder(nan_for="alfa17"))
    assert repo.reset_failed(lab.conn, a) == "transcribed"
    assert lab.embed(job).done == (a,)
    assert (lab.status(a), lab.row(a).error_msg) == ("done", None)


# --- the recording was reset, replaced or deleted meanwhile ----------------------------------


NEW_INFO = FileInfo(file_size=5, file_mtime=5.0, fingerprint="fp2:new")


@pytest.mark.parametrize(
    "meanwhile",
    [
        lambda conn, rid: repo.reset_to_pending(conn, rid, NEW_INFO),
        lambda conn, rid: repo.reset_to_pending(conn, rid),
        lambda conn, rid: repo.refresh_file_info(conn, rid, NEW_INFO),
        repo.delete_recording,
    ],
    ids=["reset_with_a_new_file", "reset", "fingerprint_changed", "deleted"],
)
def test_embedding_of_a_recording_changed_meanwhile_is_not_written(
    lab: Lab, meanwhile: Callable[[sqlite3.Connection, int], None]
) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    after: list[Any] = []

    def change(index: int, _: Sequence[str]) -> None:
        if index == 0:
            meanwhile(lab.conn, a)
            after.append(repo.get_recording(lab.conn, a))

    result = lab.embed(lab.job(a, b), FakeEmbedder(on_call=change))
    assert lab.failed() == [(a, errors.InvalidTransition, False)]
    assert (result.outcome, result.done) == ("completed", (b,))
    assert [repo.get_recording(lab.conn, a)] == after
    assert chunk_count(lab.conn, a) == 0


def test_embedding_recording_with_another_fingerprint_than_the_job_is_refused(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    job = lab.job(a, b)
    repo.refresh_file_info(lab.conn, a, NEW_INFO)
    before = lab.row(a)
    result = lab.embed(job)
    assert lab.failed() == [(a, errors.InvalidTransition, False)]
    assert result.done == (b,)
    assert lab.row(a) == before


# --- failures that end the stage -------------------------------------------------------------


def _assert_stage_failed(
    lab: Lab, ids: list[int], result: Any, kind: type[Exception], done: int
) -> None:
    """The first `done` recordings are finished, the next one kept its status, no more tried."""
    assert (result.outcome, type(result.error)) == ("failed", kind)
    assert (result.done, result.failed) == (tuple(ids[:done]), ())
    assert lab.started() in (ids[:done], ids[: done + 1])
    expected = ["done"] * done + ["transcribed"] * (len(ids) - done)
    assert [lab.status(rid) for rid in ids] == expected
    assert [chunk_count(lab.conn, rid) > 0 for rid in ids] == [s == "done" for s in expected]


def _three(lab: Lab) -> list[int]:
    return [
        lab.add_transcribed(path, texts(tag))
        for path, tag in ((A, "alfa"), (B, "beta"), (C, "gamma"))
    ]


def test_embedding_gpu_failure_ends_the_stage(lab: Lab) -> None:
    ids = _three(lab)

    def fail_second(index: int, _: Sequence[str]) -> None:
        if index == 1:
            raise errors.GpuFailure("embedding failed on the GPU: device lost")

    result = lab.embed(lab.job(*ids), FakeEmbedder(on_call=fail_second))
    _assert_stage_failed(lab, ids, result, errors.GpuFailure, done=1)


def test_embedding_full_database_ends_the_stage(lab: Lab) -> None:
    # Long words: the chunk texts alone need new pages. (When only the vectors do, sqlite-vec
    # replaces the result code by a generic error.)
    long = [text + " " + "x" * 20_000 + "." for text in texts("delta", 3)]
    ids = [lab.add_transcribed(A, long), lab.add_transcribed(B, texts("beta"))]
    job = lab.job(*ids)
    (pages,) = lab.conn.execute("PRAGMA page_count").fetchone()
    lab.conn.execute(f"PRAGMA max_page_count = {int(pages)}")
    result = lab.embed(job)
    _assert_stage_failed(lab, ids, result, errors.DbDiskFull, done=0)
    lab.conn.execute("PRAGMA max_page_count = 1000000")
    assert lab.embed(job).done == tuple(ids)
    check_fts_integrity(lab.conn)


def test_embedding_read_only_database_ends_the_stage(lab: Lab) -> None:
    ids = _three(lab)
    lab.conn.execute("PRAGMA query_only = ON")
    result = lab.embed(lab.job(*ids))
    _assert_stage_failed(lab, ids, result, errors.DbReadOnly, done=0)


def test_embedding_locked_database_ends_the_stage(lab: Lab) -> None:
    ids = _three(lab)
    lab.conn.execute("PRAGMA busy_timeout = 0")
    with closing(open_db(lab.db_path)) as other:
        other.execute("BEGIN IMMEDIATE")
        result = lab.embed(lab.job(*ids))
        other.execute("ROLLBACK")
    _assert_stage_failed(lab, ids, result, errors.DbBusy, done=0)


@pytest.mark.parametrize("kind", ["recording", "stage"])
def test_embedding_emitted_error_is_clean_and_picklable(lab: Lab, kind: str) -> None:
    a = lab.add_transcribed(A, texts("alfa"))
    if kind == "stage":
        lab.conn.execute("PRAGMA query_only = ON")
    result = lab.embed(lab.job(a), FakeEmbedder(nan_for="alfa1" if kind == "recording" else None))
    error = result.failed[0].error if kind == "recording" else result.error
    assert_clean(error)
    back = pickle.loads(pickle.dumps(lab.messages))  # noqa: S301 (own objects, round trip)
    received = back[-1].failed[0].error if kind == "recording" else back[-1].error
    assert (type(received), received.detail) == (type(error), error.detail)


# --- bugs ------------------------------------------------------------------------------------


@pytest.mark.parametrize("where", ["embedder", "stem"])
def test_embedding_unexpected_exception_propagates_and_writes_nothing(lab: Lab, where: str) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    before = lab.row(b)

    def fail_on_beta(passages: Sequence[str]) -> None:
        if any("beta" in text for text in passages):
            raise KeyError("a bug")

    def stem(text: str) -> str:
        if where == "stem":
            fail_on_beta([text])
        return text

    embedder = FakeEmbedder()
    if where == "embedder":
        embedder.on_call = lambda _, passages: fail_on_beta(passages)
    with pytest.raises(KeyError):
        lab.embed(lab.job(a, b), embedder, stem=stem)
    assert lab.status(a) == "done"
    assert (lab.row(b), chunk_count(lab.conn, b)) == (before, 0)
    assert not lab.conn.in_transaction


# --- CUDA out of memory (ADR-0004) -----------------------------------------------------------


def test_embedding_reports_every_batch_reduction_once(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    embedder = FakeEmbedder(oom_at_batch_size=8)  # starts at 16, like the real one on CUDA
    result = lab.embed(lab.job(a, b), embedder)
    found = lab.of_type("BatchReduced")
    assert [(m.recording_id, m.old_batch_size, m.new_batch_size) for m in found] == [
        (a, 16, 8),
        (a, 8, 4),
    ]
    assert result.done == (a, b)


def test_embedding_out_of_memory_at_batch_size_one_ends_the_stage(lab: Lab) -> None:
    ids = _three(lab)
    result = lab.embed(lab.job(*ids), FakeEmbedder(oom_at_batch_size=1))
    _assert_stage_failed(lab, ids, result, errors.GpuFailure, done=0)


# --- review findings (M2 S9) --------------------------------------------------------------------


def test_embedding_with_a_model_of_another_dimension_ends_the_stage(lab: Lab) -> None:
    ids = [lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))]
    index = IndexInfo("fake-embedder", "rev-1", embedding_dim=768)
    result = lab.embed(lab.job(*ids), index=index)
    _assert_stage_failed(lab, ids, result, errors.ModelInitFailed, done=0)


def test_embedding_out_of_host_memory_is_temporary(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))

    def fail_first(index: int, _: Sequence[str]) -> None:
        if index == 0:
            raise MemoryError

    result = lab.embed(lab.job(a, b), FakeEmbedder(on_call=fail_first))
    assert lab.failed() == [(a, errors.OutOfMemory, False)]
    assert (lab.status(a), result.done, result.outcome) == ("transcribed", (b,), "completed")


def test_embedding_damaged_words_fail_only_their_recording(lab: Lab) -> None:
    a, b = lab.add_transcribed(A, texts("alfa")), lab.add_transcribed(B, texts("beta"))
    lab.conn.execute("UPDATE segments SET words_json = '[[' WHERE recording_id = ?", (a,))
    result = lab.embed(lab.job(a, b))
    assert lab.failed() == [(a, errors.EmbeddingFailed, True)]
    assert result.done == (b,)
