from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from jftlab.audio import load_wav16k, slice_audio
from jftlab.io import (Label, attributed_to_dict, dict_to_attributed, list_ids,
                       load_label, save_json, load_json)
from jftlab.types import Attributed, Turn

FIX = Path(__file__).parent / "fixtures" / "label_sample.json"


def test_load_label():
    lab = load_label(FIX)
    assert isinstance(lab, Label)
    assert lab.id == "jft_dev_001"
    assert lab.turns[0] == Turn(0.30, 3.20, "N")
    assert lab.sentences[2].text == "はい、行きますよ。"
    assert lab.speakers[0]["role"] == "narrator"


def test_attributed_roundtrip():
    a = Attributed(0.31, 3.28, "すみません", "S00", "direct", 1.0, 0.99)
    d = attributed_to_dict(a)
    assert d == {"speaker": "S00", "start": 0.31, "end": 3.28, "text": "すみません",
                 "via": "direct", "dominance": 1.0, "coverage": 0.99}
    assert dict_to_attributed(d) == a


def test_save_json_creates_parent_and_keeps_unicode(tmp_path):
    p = tmp_path / "a" / "b.json"
    save_json(p, {"text": "はい"})
    assert "はい" in p.read_text(encoding="utf-8")
    assert load_json(p) == {"text": "はい"}


def test_list_ids(tmp_path):
    (tmp_path / "data" / "dev" / "audio").mkdir(parents=True)
    for n in ["jft_dev_002.mp3", "jft_dev_001.wav", "notes.txt"]:
        (tmp_path / "data" / "dev" / "audio" / n).write_bytes(b"")
    assert list_ids(tmp_path, "dev") == ["jft_dev_001", "jft_dev_002"]


def test_load_wav16k_and_slice(tmp_path):
    p = tmp_path / "x.wav"
    sf.write(p, np.zeros(16000 * 2, dtype=np.float32), 16000, subtype="PCM_16")
    wave, dur = load_wav16k(p)
    assert wave.dtype == np.float32 and wave.ndim == 1
    assert dur == pytest.approx(2.0)
    assert slice_audio(wave, 0.5, 1.0).shape == (8000,)


def test_load_wav16k_rejects_wrong_rate(tmp_path):
    p = tmp_path / "x.wav"
    sf.write(p, np.zeros(44100, dtype=np.float32), 44100, subtype="PCM_16")
    with pytest.raises(ValueError):
        load_wav16k(p)
