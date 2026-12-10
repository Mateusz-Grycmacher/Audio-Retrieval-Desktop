"""`WhisperEngine` on real speech with the real model (LLD §6.2 "ASR", §10.5).

Dev machine only (`gpu` + `models`). The model directory comes from `ARD_TEST_WHISPER_DIR`
and the speech file from `ARD_TEST_SPEECH`; both are skipped with a reason when unset.
Only structure is asserted, never transcript text (HLD §8.6).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ard.core import platform
from ard.ingest import asr
from ard.ingest.audio import load_audio

pytestmark = [pytest.mark.gpu, pytest.mark.models]


def _env_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set")
    path = Path(value)
    if not path.exists():
        pytest.fail(f"{name} points to a missing path")
    return path


def test_whisper_engine_transcribes_speech_with_valid_structure() -> None:
    model_dir = _env_path("ARD_TEST_WHISPER_DIR")
    speech = _env_path("ARD_TEST_SPEECH")
    libs = platform.current().prepare_cuda_libs()  # as detect_device does in the app (LLD §5.1)
    if libs.error or libs.missing:
        pytest.skip(f"CUDA libraries unavailable: {libs}")
    audio = load_audio(speech)
    engine = asr.WhisperEngine(model_dir, device="cuda", compute_type="float16", label="large-v3")

    transcript = asr.transcribe(engine, audio.samples, batch_size=2)

    duration = audio.media.duration_s
    assert transcript.segments, "no speech recognized"
    assert transcript.asr_model == engine.name
    assert transcript.asr_model.startswith("large-v3")
    assert "cuda" in transcript.asr_model
    previous = 0.0
    for s in transcript.segments:
        assert previous <= s.start_s <= s.end_s <= duration + 0.5
        previous = s.start_s
        assert s.text
    words = [w for s in transcript.segments for w in s.words or ()]
    assert words, "no word timestamps"
    for s in transcript.segments:
        for w in s.words or ():
            assert s.start_s <= w.start_s <= w.end_s <= s.end_s
            assert 0.0 <= w.prob <= 1.0
