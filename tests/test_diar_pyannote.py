import os

import pytest

from jftlab.diar_pyannote import annotation_to_turns
from jftlab.types import Turn


class _Seg:
    def __init__(self, s, e):
        self.start, self.end = s, e


class _Ann:
    def itertracks(self, yield_label=False):
        yield _Seg(0.3, 3.2), "A", "SPEAKER_01"
        yield _Seg(4.1, 7.1), "B", "SPEAKER_00"


def test_annotation_to_turns():
    assert annotation_to_turns(_Ann()) == [Turn(0.3, 3.2, "SPEAKER_01"), Turn(4.1, 7.1, "SPEAKER_00")]


@pytest.mark.integration
def test_model_diarizes_smoke_clip():
    from jftlab.audio import load_wav16k
    from jftlab.diar_pyannote import PyannoteDiar
    wave, _ = load_wav16k("data/smoke/sample.wav")
    d = PyannoteDiar(token=os.environ["HF_TOKEN"], device=os.environ.get("DEVICE", "cpu"))
    out = d.diarize(wave, num_speakers=None, min_speakers=2, max_speakers=3)
    assert out["exclusive"] and out["full"]
    ex = sorted(out["exclusive"], key=lambda t: t.start)
    for a, b in zip(ex, ex[1:]):
        assert b.start >= a.end - 1e-3  # exclusive: không chồng nhau
