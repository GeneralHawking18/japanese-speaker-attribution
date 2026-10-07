import pytest

from jftlab.matcher import build_pieces
from jftlab.types import Segment, Turn


def test_two_pieces_with_padding(cfg):
    turns = [Turn(0.2, 3.4, "S00"), Turn(3.4, 6.1, "S01")]
    seg = Segment(0.2, 6.1, "x")
    pieces = build_pieces(seg, (3.4,), turns, cfg, audio_dur=10.0)
    assert [(p.start, p.end, p.speaker) for p in pieces] == [(0.2, 3.4, "S00"), (3.4, 6.1, "S01")]
    assert pieces[0].asr_start == pytest.approx(0.05)
    assert pieces[0].asr_end == pytest.approx(3.55)
    assert pieces[1].asr_start == pytest.approx(3.25)
    assert pieces[1].asr_end == pytest.approx(6.25)


def test_short_tail_piece_absorbed_into_previous(cfg):
    # ví dụ clip 15 s trong artifact: seg 4.05–8.70, cuts 7.10 và 8.60 → mảnh 8.60–8.70 bị nhập
    turns = [Turn(4.10, 7.10, "S01"), Turn(7.10, 8.60, "S02"), Turn(8.90, 10.10, "S01")]
    seg = Segment(4.05, 8.70, "x")
    pieces = build_pieces(seg, (7.10, 8.60), turns, cfg, audio_dur=15.0)
    assert [(p.start, p.end, p.speaker) for p in pieces] == [(4.05, 7.10, "S01"), (7.10, 8.70, "S02")]


def test_short_head_piece_absorbed_into_next(cfg):
    turns = [Turn(0.0, 0.2, "S00"), Turn(0.2, 3.0, "S01")]
    seg = Segment(0.0, 3.0, "x")
    pieces = build_pieces(seg, (0.2,), turns, cfg, audio_dur=5.0)
    assert [(p.start, p.end, p.speaker) for p in pieces] == [(0.0, 3.0, "S01")]


def test_padding_is_clamped_to_audio_bounds(cfg):
    turns = [Turn(0.0, 1.0, "S00"), Turn(1.0, 2.0, "S01")]
    seg = Segment(0.0, 2.0, "x")
    pieces = build_pieces(seg, (1.0,), turns, cfg, audio_dur=2.0)
    assert pieces[0].asr_start == 0.0
    assert pieces[-1].asr_end == 2.0


def test_piece_without_any_turn_is_absorbed(cfg):
    turns = [Turn(0.0, 1.0, "S00"), Turn(2.0, 3.0, "S01")]
    seg = Segment(0.0, 3.0, "x")
    pieces = build_pieces(seg, (1.0, 2.0), turns, cfg, audio_dur=3.0)
    # mảnh 1.0–2.0 không có turn → nhập vào mảnh trước
    assert [(p.start, p.end, p.speaker) for p in pieces] == [(0.0, 2.0, "S00"), (2.0, 3.0, "S01")]


def test_no_speaker_at_all_returns_empty(cfg):
    assert build_pieces(Segment(0, 1, "x"), (), [], cfg, audio_dur=1.0) == []


def test_asr_bounds_never_exceed_audio_dur_with_fractional_audio_dur(cfg):
    # Regression test for rounding issue: round first, then clamp
    # audio_dur=2.006, piece ending at 2.0, with padding should not round up above 2.006
    turns = [Turn(0.0, 2.0, "S00")]
    seg = Segment(0.0, 2.0, "x")
    pieces = build_pieces(seg, (), turns, cfg, audio_dur=2.006)
    assert len(pieces) == 1
    assert pieces[0].asr_start >= 0.0
    assert pieces[0].asr_end <= 2.006


def test_all_pieces_too_short_falls_back_to_single_whole_segment_piece(cfg):
    # cắt tại 5.0 → 0.2 s / 0.2 s đều < min_piece_s; không được vứt cả segment
    turns = [Turn(4.0, 5.05, "S00"), Turn(5.05, 6.0, "S01")]
    seg = Segment(4.8, 5.2, "はい。")
    pieces = build_pieces(seg, (5.0,), turns, cfg, audio_dur=10.0)
    assert [(p.start, p.end, p.speaker) for p in pieces] == [(4.8, 5.2, "S00")]
    assert pieces[0].asr_start == pytest.approx(4.8 - cfg.cut_padding_s)
    assert pieces[0].asr_end == pytest.approx(5.2 + cfg.cut_padding_s)
