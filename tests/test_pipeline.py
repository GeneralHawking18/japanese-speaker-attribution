import pytest

from jftlab.pipeline import run_hybrid
from jftlab.types import Segment, Turn

RAW_TURNS = [Turn(0.30, 3.20, "SPEAKER_01"), Turn(4.10, 7.10, "SPEAKER_00"), Turn(7.10, 8.60, "SPEAKER_02"),
             Turn(8.62, 8.72, "SPEAKER_00"), Turn(8.90, 10.10, "SPEAKER_00"), Turn(10.30, 11.20, "SPEAKER_02"),
             Turn(12.60, 14.80, "SPEAKER_01")]
ASR = [Segment(0.25, 3.30, "一番。男の人と女の人が話しています。"),
       Segment(3.40, 3.95, "ご視聴ありがとうございました"),
       Segment(4.05, 8.70, "すみません、この電車は新宿に行きますか？はい、行きますよ。"),
       Segment(8.95, 10.05, "何番線ですか？"),
       Segment(10.25, 11.30, "三番線です。"),
       Segment(12.55, 13.60, "男の人は"),
       Segment(13.65, 14.90, "何番線に行きますか。")]
REASR_ANSWERS = {(3.90, 7.25): "すみません、この電車は新宿に行きますか？", (6.95, 8.85): "はい、行きますよ。"}


def fake_reasr(ranges):
    return [REASR_ANSWERS[r] for r in ranges]


def test_full_clip_end_to_end(cfg):
    res = run_hybrid(ASR, RAW_TURNS, cfg, fake_reasr, audio_dur=15.0)
    got = [(s.start, s.end, s.speaker, s.text, s.via) for s in res.segments]
    assert got == [
        (0.25, 3.30, "S00", "一番。男の人と女の人が話しています。", "direct"),
        (4.05, 7.10, "S01", "すみません、この電車は新宿に行きますか？", "re_asr"),
        (7.10, 8.70, "S02", "はい、行きますよ。", "re_asr"),
        (8.95, 10.05, "S01", "何番線ですか？", "direct"),
        (10.25, 11.30, "S02", "三番線です。", "direct"),
        (12.55, 14.90, "S00", "男の人は何番線に行きますか。", "direct"),
    ]
    assert res.roles == {"S00": "narrator", "S01": "dialogue", "S02": "dialogue"}
    assert res.dropped == [{"start": 3.40, "end": 3.95, "text": "ご視聴ありがとうございました", "reason": "known_phrase"}]
    d = res.diagnostics
    assert (d["n_segments_asr"], d["n_direct"], d["n_ambiguous"], d["n_orphan"], d["n_dropped"]) == (7, 5, 1, 0, 1)
    assert d["n_reasr_pieces"] == 2
    assert d["warnings"] == []


def test_orphan_near_turn_gets_nearest(cfg):
    turns = [Turn(0.0, 2.0, "A"), Turn(3.0, 5.0, "B")]
    asr = [Segment(0.1, 1.9, "はい。"), Segment(2.05, 2.5, "ええ。"), Segment(3.1, 4.9, "そう。")]
    res = run_hybrid(asr, turns, cfg, lambda r: [], audio_dur=5.0)
    assert [(s.speaker, s.via) for s in res.segments] == [("S00", "direct"), ("S00", "nearest"), ("S01", "direct")]
    assert res.diagnostics["n_nearest"] == 1


def test_orphan_far_from_turns_is_dropped(cfg):
    turns = [Turn(0.0, 1.0, "A"), Turn(5.0, 6.0, "B")]
    asr = [Segment(2.5, 3.5, "こんにちは。")]
    res = run_hybrid(asr, turns, cfg, lambda r: [], audio_dur=6.0)
    assert res.segments == []
    assert res.dropped[0]["reason"] == "orphan"


def test_high_ambiguity_warning(cfg):
    turns = [Turn(0.0, 1.0, "A"), Turn(1.0, 2.0, "B")]
    asr = [Segment(0.0, 2.0, "x")]
    res = run_hybrid(asr, turns, cfg, lambda r: ["a", "b"], audio_dur=2.0)
    assert "high_ambiguity" in res.diagnostics["warnings"]


def test_reasr_piece_that_is_hallucination_is_dropped(cfg):
    turns = [Turn(0.0, 1.0, "A"), Turn(1.0, 2.0, "B")]
    asr = [Segment(0.0, 2.0, "x")]
    res = run_hybrid(asr, turns, cfg, lambda r: ["はい。", "ご視聴ありがとうございました"], audio_dur=2.0)
    assert [s.text for s in res.segments] == ["はい。"]


def test_short_ambiguous_segment_is_attributed_not_dropped(cfg):
    turns = [Turn(4.0, 5.05, "A"), Turn(5.05, 6.0, "B")]
    asr = [Segment(4.8, 5.2, "はい。")]
    res = run_hybrid(asr, turns, cfg, lambda ranges: ["はい。" for _ in ranges], audio_dur=10.0)
    assert [(s.start, s.end, s.speaker, s.via) for s in res.segments] == [(4.8, 5.2, "S00", "re_asr")]
    assert res.dropped == []
