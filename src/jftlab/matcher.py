"""Ghép segment ASR với turn diarization theo chồng lấn. Spec thiết kế mục 3.4."""
from dataclasses import dataclass

from jftlab.types import MatchingConfig, Segment, Turn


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
