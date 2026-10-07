import os

import pytest

from jftlab.asr_kotoba import chunks_to_segments
from jftlab.types import Segment


def test_chunks_to_segments_basic():
    chunks = [{"timestamp": (0.31, 3.28), "text": " すみません。"}, {"timestamp": (3.40, 4.91), "text": "はい。"}]
    assert chunks_to_segments(chunks, 10.0) == [Segment(0.31, 3.28, "すみません。"), Segment(3.40, 4.91, "はい。")]


def test_last_chunk_with_none_end_is_clamped_to_duration():
    chunks = [{"timestamp": (12.55, None), "text": "男の人は"}]
    assert chunks_to_segments(chunks, 15.0) == [Segment(12.55, 15.0, "男の人は")]


def test_empty_text_and_zero_length_chunks_are_dropped():
    chunks = [{"timestamp": (1.0, 1.0), "text": "x"}, {"timestamp": (1.0, 2.0), "text": "  "}]
    assert chunks_to_segments(chunks, 5.0) == []


@pytest.mark.integration
def test_model_transcribes_smoke_clip():
    import numpy as np
    from jftlab.asr_kotoba import KotobaAsr
    from jftlab.audio import load_wav16k
    wave, dur = load_wav16k("data/smoke/sample.wav")
    asr = KotobaAsr(device=os.environ.get("DEVICE", "cpu"))
    segs = asr.transcribe(wave, dur)
    assert segs and all(s.end > s.start for s in segs)
    texts = asr.transcribe_batch([wave[: 16000 * 3], wave[16000 * 3: 16000 * 6]])
    assert len(texts) == 2
