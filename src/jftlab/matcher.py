"""Ghép segment ASR với turn diarization theo chồng lấn. Spec thiết kế mục 3.4."""
from dataclasses import dataclass

from jftlab.types import MatchingConfig, Segment, Turn


@dataclass(frozen=True)
class Piece:
    start: float
    end: float
    speaker: str
    asr_start: float
    asr_end: float


@dataclass(frozen=True)
class MatchDecision:
    status: str  # direct | ambiguous | orphan
    speaker: str | None
    dominance: float
    coverage: float
    cuts: tuple[float, ...]
    per_speaker: dict[str, float]


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def match_segment(seg: Segment, turns: list[Turn], cfg: MatchingConfig) -> MatchDecision:
    dur = max(seg.end - seg.start, 1e-6)
    per: dict[str, float] = {}
    for t in turns:
        ov = overlap(seg.start, seg.end, t.start, t.end)
        if ov > 0:
            per[t.speaker] = per.get(t.speaker, 0.0) + ov
    total = sum(per.values())
    if total < cfg.orphan_speech_ratio * dur:
        return MatchDecision("orphan", None, 0.0, total / dur, (), per)

    ranked = sorted(per.items(), key=lambda kv: kv[1], reverse=True)
    top1 = ranked[0][1]
    top2 = ranked[1][1] if len(ranked) > 1 else 0.0
    dominance = top1 / (top1 + top2)
    coverage = top1 / dur
    second_significant = top2 > max(cfg.second_overlap_min_s, cfg.second_overlap_min_ratio * dur)
    if dominance >= cfg.tau_dominance and not second_significant:
        return MatchDecision("direct", ranked[0][0], dominance, coverage, (), per)

    cuts = tuple(sorted(t.end for t in turns if seg.start < t.end < seg.end))
    return MatchDecision("ambiguous", None, dominance, coverage, cuts, per)


def nearest_turn(seg: Segment, turns: list[Turn]) -> tuple[Turn | None, float]:
    best, best_d = None, float("inf")
    for t in turns:
        d = max(0.0, t.start - seg.end, seg.start - t.end)
        if d < best_d:
            best, best_d = t, d
    return best, best_d


def _dominant_speaker(s: float, e: float, turns: list[Turn]) -> str | None:
    per: dict[str, float] = {}
    for t in turns:
        ov = overlap(s, e, t.start, t.end)
        if ov > 0:
            per[t.speaker] = per.get(t.speaker, 0.0) + ov
    return max(per, key=per.get) if per else None


def build_pieces(seg: Segment, cuts: tuple[float, ...], turns: list[Turn],
                 cfg: MatchingConfig, audio_dur: float) -> list[Piece]:
    bounds = [seg.start, *cuts, seg.end]
    raw = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    pieces: list[list] = []  # [start, end, speaker]
    pending_start: float | None = None
    for s, e in raw:
        spk = _dominant_speaker(s, e, turns)
        too_short = (e - s) < cfg.min_piece_s
        if spk is None or too_short:
            if pieces:
                pieces[-1][1] = e
            elif pending_start is None:
                pending_start = s
            continue
        start = pending_start if pending_start is not None else s
        pending_start = None
        pieces.append([start, e, spk])
    if pending_start is not None and pieces:
        pieces[0][0] = pending_start
    if not pieces:
        # mọi mảnh đều ngắn: không bỏ audio có tiếng nói, gộp thành một mảnh cho cả segment
        spk = _dominant_speaker(seg.start, seg.end, turns)
        if spk is not None:
            pieces = [[seg.start, seg.end, spk]]
    out = []
    for s, e, spk in pieces:
        out.append(Piece(
            start=round(s, 2), end=round(e, 2), speaker=spk,
            asr_start=max(0.0, round(s - cfg.cut_padding_s, 2)),
            asr_end=min(audio_dur, round(e + cfg.cut_padding_s, 2)),
        ))
    return out
