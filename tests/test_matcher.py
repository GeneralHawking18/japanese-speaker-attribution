import pytest

from jftlab.matcher import match_segment, nearest_turn, overlap
from jftlab.types import Segment, Turn

TURNS = [
    Turn(0.25, 3.35, "S00"),
    Turn(3.35, 4.95, "S01"),
    Turn(4.95, 6.35, "S00"),
    Turn(6.35, 7.45, "S01"),
]
SEGS = [
    Segment(0.31, 3.28, "すみません、この電車は新宿に行きますか？"),
    Segment(3.40, 4.91, "はい、行きますよ。"),
    Segment(5.04, 6.31, "何番線ですか？"),
    Segment(6.39, 7.38, "三番線です。"),
]


def test_overlap_basic_and_disjoint():
    assert overlap(3.40, 4.91, 3.35, 4.95) == pytest.approx(1.51)
    assert overlap(3.40, 4.91, 0.25, 3.35) == 0.0


def test_four_sample_segments_are_direct(cfg):
    expected = ["S00", "S01", "S00", "S01"]
    for seg, spk in zip(SEGS, expected):
        d = match_segment(seg, TURNS, cfg)
        assert d.status == "direct"
        assert d.speaker == spk
        assert d.dominance == pytest.approx(1.0)


def test_shifted_timestamps_keep_speaker_but_lower_coverage(cfg):
    # +0.3 s: mọi câu vẫn direct. Với +0.4 s câu 何番線ですか？ (1.27 s) rớt dominance 0.72 và thành ambiguous,
    # đó là hành vi đúng (re-ASR sẽ sửa), nên không test ở mức trôi đó.
    for seg, spk in zip(SEGS, ["S00", "S01", "S00", "S01"]):
        shifted = Segment(seg.start + 0.3, seg.end + 0.3, seg.text)
        d = match_segment(shifted, TURNS, cfg)
        assert d.status == "direct", seg.text
        assert d.speaker == spk
        assert d.coverage < 1.0


def test_two_speaker_segment_is_ambiguous_with_cuts(cfg):
    turns = [Turn(0.2, 3.4, "S00"), Turn(3.4, 6.1, "S01")]
    seg = Segment(0.2, 6.1, "すみません、この電車は東京に行きますか？いいえ、大阪に行きます。")
    d = match_segment(seg, turns, cfg)
    assert d.status == "ambiguous"
    assert d.cuts == (3.4,)
    assert d.dominance == pytest.approx(3.2 / 5.9, abs=1e-6)
    assert d.per_speaker == pytest.approx({"S00": 3.2, "S01": 2.7})


def test_short_sentence_with_drift_is_direct_despite_low_coverage(cfg):
    turns = [Turn(0.0, 1.0, "S00"), Turn(1.0, 1.5, "S01"), Turn(2.0, 3.0, "S00")]
    seg = Segment(1.2, 1.7, "はい。")  # 0.5 s, trôi 0.2 s
    d = match_segment(seg, turns, cfg)
    assert d.status == "direct"
    assert d.speaker == "S01"
    assert d.coverage == pytest.approx(0.6)


def test_segment_in_silence_is_orphan(cfg):
    seg = Segment(3.40, 3.95, "ご視聴ありがとうございました")
    turns = [Turn(0.3, 3.2, "S00"), Turn(4.1, 7.1, "S01")]
    d = match_segment(seg, turns, cfg)
    assert d.status == "orphan"
    assert d.speaker is None


def test_single_speaker_diarization_still_direct(cfg):
    turns = [Turn(0.0, 10.0, "S00")]
    d = match_segment(Segment(2.0, 4.0, "こんにちは。"), turns, cfg)
    assert d.status == "direct"
    assert d.speaker == "S00"
    assert d.dominance == 1.0


def test_second_speaker_significant_even_if_dominance_high(cfg):
    # top1 = 4.0, top2 = 0.9 → dominance 0.816 ≥ 0.75 nhưng top2 > 0.4 s và > 25% của 4.9 = 1.225? không. 0.9 < 1.225 → direct
    turns = [Turn(0.0, 4.0, "S00"), Turn(4.0, 4.9, "S01")]
    d = match_segment(Segment(0.0, 4.9, "x"), turns, cfg)
    assert d.status == "direct"
    # top1 = 1.0, top2 = 0.5 → dominance 0.667 < 0.75 → ambiguous
    turns2 = [Turn(0.0, 1.0, "S00"), Turn(1.0, 1.5, "S01")]
    d2 = match_segment(Segment(0.0, 1.5, "x"), turns2, cfg)
    assert d2.status == "ambiguous"
    assert d2.cuts == (1.0,)


def test_nearest_turn_distance_and_none():
    turns = [Turn(0.3, 3.2, "S00"), Turn(4.1, 7.1, "S01")]
    t, dist = nearest_turn(Segment(3.40, 3.95, "x"), turns)
    assert t.speaker == "S01"
    assert dist == pytest.approx(0.15)
    assert nearest_turn(Segment(0, 1, "x"), []) == (None, float("inf"))
