"""Orchestrator thuần: nối các bước của spec thiết kế mục 3. Re-ASR được tiêm vào qua callable."""
from dataclasses import dataclass, field
from typing import Callable

from jftlab.hallucination import is_hallucination
from jftlab.matcher import build_pieces, match_segment, nearest_turn
from jftlab.merge import merge_sentences
from jftlab.narrator import detect_narrator
from jftlab.turns import clean_turns
from jftlab.types import Attributed, MatchingConfig, Segment, Turn

ReAsrFn = Callable[[list[tuple[float, float]]], list[str]]
HIGH_AMBIGUITY_RATIO = 0.4


@dataclass
class PipelineResult:
    segments: list[Attributed]
    roles: dict[str, str]
    turns: list[Turn]
    dropped: list[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def _drop(seg: Segment, reason: str) -> dict:
    return {"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text, "reason": reason}


def run_hybrid(asr_segs: list[Segment], raw_turns: list[Turn], cfg: MatchingConfig,
               reasr: ReAsrFn, audio_dur: float) -> PipelineResult:
    turns = clean_turns(raw_turns, cfg)
    dropped: list[dict] = []
    kept: list[Segment] = []
    for s in asr_segs:
        reason = is_hallucination(s.text)
        (dropped.append(_drop(s, reason)) if reason else kept.append(s))

    attributed: list[Attributed] = []
    counts = {"direct": 0, "ambiguous": 0, "orphan": 0, "nearest": 0}
    pending: list[tuple[Segment, list]] = []  # (segment, pieces)
    coverages: list[float] = []
    for s in kept:
        d = match_segment(s, turns, cfg)
        counts[d.status] += 1
        coverages.append(d.coverage)
        if d.status == "direct":
            attributed.append(Attributed(s.start, s.end, s.text, d.speaker, "direct", d.dominance, d.coverage))
        elif d.status == "orphan":
            t, dist = nearest_turn(s, turns)
            if t is not None and dist <= cfg.orphan_max_dist_s:
                counts["nearest"] += 1
                attributed.append(Attributed(s.start, s.end, s.text, t.speaker, "nearest", 0.0, d.coverage))
            else:
                dropped.append(_drop(s, "orphan"))
        else:
            pieces = build_pieces(s, d.cuts, turns, cfg, audio_dur)
            if not pieces:
                dropped.append(_drop(s, "orphan"))
            else:
                pending.append((s, pieces))

    all_pieces = [p for _, ps in pending for p in ps]
    texts = reasr([(p.asr_start, p.asr_end) for p in all_pieces]) if all_pieces else []
    for p, text in zip(all_pieces, texts):
        reason = is_hallucination(text)
        if reason:
            dropped.append(_drop(Segment(p.start, p.end, text), reason))
            continue
        attributed.append(Attributed(p.start, p.end, text, p.speaker, "re_asr", 1.0, 1.0))

    segments = merge_sentences(attributed, cfg)
    roles, warnings = detect_narrator(segments, turns)
    n_asr = len(asr_segs)
    ambiguous_ratio = counts["ambiguous"] / n_asr if n_asr else 0.0
    if ambiguous_ratio > HIGH_AMBIGUITY_RATIO:
        warnings.append("high_ambiguity")
    diagnostics = {
        "mode": "hybrid", "n_segments_asr": n_asr, "n_direct": counts["direct"], "n_ambiguous": counts["ambiguous"],
        "n_orphan": counts["orphan"], "n_nearest": counts["nearest"], "n_dropped": len(dropped),
        "n_reasr_pieces": len(all_pieces),
        "mean_coverage": round(sum(coverages) / len(coverages), 3) if coverages else 0.0,
        "ambiguous_ratio": round(ambiguous_ratio, 3), "warnings": warnings,
    }
    return PipelineResult(segments, roles, turns, dropped, diagnostics)


def run_turn_first(raw_turns: list[Turn], cfg: MatchingConfig, reasr: ReAsrFn, audio_dur: float) -> PipelineResult:
    turns = clean_turns(raw_turns, cfg)
    ranges = [(max(0.0, round(t.start - cfg.cut_padding_s, 2)), min(audio_dur, round(t.end + cfg.cut_padding_s, 2))) for t in turns]
    texts = reasr(ranges) if ranges else []
    attributed: list[Attributed] = []
    dropped: list[dict] = []
    for t, text in zip(turns, texts):
        reason = is_hallucination(text)
        if reason:
            dropped.append(_drop(Segment(t.start, t.end, text), reason))
            continue
        attributed.append(Attributed(t.start, t.end, text, t.speaker, "turn_first", 1.0, 1.0))
    segments = merge_sentences(attributed, cfg)
    roles, warnings = detect_narrator(segments, turns)
    diagnostics = {"mode": "turn_first", "n_turns": len(turns), "n_dropped": len(dropped),
                   "n_reasr_pieces": len(ranges), "warnings": warnings}
    return PipelineResult(segments, roles, turns, dropped, diagnostics)
