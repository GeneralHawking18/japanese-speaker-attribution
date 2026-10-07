"""Số đo cho spec thử nghiệm mục 5."""
import statistics

import jiwer
import numpy as np
from pyannote.core import Annotation, Segment as PSegment
from pyannote.metrics.diarization import DiarizationErrorRate
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

from jftlab.io import LabelSentence
from jftlab.matcher import overlap
from jftlab.normalize import normalize_text
from jftlab.types import Attributed, Turn

MATCH_THRESHOLD = 0.5


def cer(ref: str, hyp: str) -> float:
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return float(jiwer.cer(r, h))


def _speakers(turns: list[Turn]) -> list[str]:
    seen: list[str] = []
    for t in sorted(turns, key=lambda t: t.start):
        if t.speaker not in seen:
            seen.append(t.speaker)
    return seen


def map_speakers(ref_turns: list[Turn], hyp_turns: list[Turn]) -> dict[str, str]:
    refs, hyps = _speakers(ref_turns), _speakers(hyp_turns)
    if not refs or not hyps:
        return {}
    m = np.zeros((len(hyps), len(refs)))
    for i, h in enumerate(hyps):
        for j, r in enumerate(refs):
            m[i, j] = sum(overlap(a.start, a.end, b.start, b.end)
                          for a in hyp_turns if a.speaker == h for b in ref_turns if b.speaker == r)
    rows, cols = linear_sum_assignment(-m)
    return {hyps[i]: refs[j] for i, j in zip(rows, cols)}


def _best_match(sent: LabelSentence, hyp: list[Attributed]) -> Attributed | None:
    dur = max(sent.end - sent.start, 1e-6)
    best, best_score = None, 0.0
    ref_norm = normalize_text(sent.text)
    for h in hyp:
        ov = overlap(sent.start, sent.end, h.start, h.end) / dur
        sim = fuzz.ratio(ref_norm, normalize_text(h.text)) / 100.0
        score = 0.5 * ov + 0.5 * sim
        if score > best_score:
            best, best_score = h, score
    return best if best_score >= MATCH_THRESHOLD else None


def attribution_accuracy(ref: list[LabelSentence], hyp: list[Attributed], mapping: dict[str, str],
                         ref_roles: dict[str, str]) -> dict:
    by_role: dict[str, dict] = {}
    errors: list[dict] = []
    n_correct = n_missing = 0
    for s in ref:
        role = ref_roles.get(s.speaker, "dialogue")
        br = by_role.setdefault(role, {"n_total": 0, "n_correct": 0})
        br["n_total"] += 1
        h = _best_match(s, hyp)
        if h is None:
            n_missing += 1
            errors.append({"ref_text": s.text, "ref_speaker": s.speaker, "hyp_speaker": None, "hyp_via": None, "hyp_dominance": None})
            continue
        if mapping.get(h.speaker) == s.speaker:
            n_correct += 1
            br["n_correct"] += 1
        else:
            errors.append({"ref_text": s.text, "ref_speaker": s.speaker, "hyp_speaker": mapping.get(h.speaker),
                           "hyp_via": h.via, "hyp_dominance": h.dominance})
    for br in by_role.values():
        br["accuracy"] = br["n_correct"] / br["n_total"] if br["n_total"] else 0.0
    return {"n_total": len(ref), "n_correct": n_correct, "n_missing": n_missing,
            "accuracy": n_correct / len(ref) if ref else 0.0, "by_role": by_role, "errors": errors}


def cp_cer(ref: list[LabelSentence], hyp: list[Attributed]) -> float:
    ref_by: dict[str, str] = {}
    for s in sorted(ref, key=lambda x: x.start):
        ref_by[s.speaker] = ref_by.get(s.speaker, "") + normalize_text(s.text)
    hyp_by: dict[str, str] = {}
    for h in sorted(hyp, key=lambda x: x.start):
        hyp_by[h.speaker] = hyp_by.get(h.speaker, "") + normalize_text(h.text)
    refs, hyps = list(ref_by), list(hyp_by)
    total_ref = sum(len(v) for v in ref_by.values())
    if total_ref == 0:
        return 0.0
    if not hyps:
        return 1.0
    cost = np.zeros((len(refs), len(hyps)))
    for i, r in enumerate(refs):
        for j, h in enumerate(hyps):
            cost[i, j] = jiwer.cer(ref_by[r], hyp_by[h]) * len(ref_by[r]) if ref_by[r] else len(hyp_by[h])
    rows, cols = linear_sum_assignment(cost)
    errors = cost[rows, cols].sum()
    errors += sum(len(ref_by[refs[i]]) for i in range(len(refs)) if i not in set(rows))
    errors += sum(len(hyp_by[hyps[j]]) for j in range(len(hyps)) if j not in set(cols))
    return float(errors / total_ref)


def _annotation(turns: list[Turn]) -> Annotation:
    ann = Annotation()
    for i, t in enumerate(turns):
        ann[PSegment(t.start, t.end), i] = t.speaker
    return ann


def der(ref_turns: list[Turn], hyp_turns: list[Turn], collar: float = 0.25) -> dict:
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    detail = metric(_annotation(ref_turns), _annotation(hyp_turns), detailed=True)
    total = detail["total"] or 1.0
    return {"der": float(detail["diarization error rate"]), "missed": float(detail["missed detection"] / total),
            "false_alarm": float(detail["false alarm"] / total), "confusion": float(detail["confusion"] / total)}


def timestamp_drift(ref: list[LabelSentence], hyp: list[Attributed]) -> dict:
    starts, ends = [], []
    for s in ref:
        h = _best_match(s, hyp)
        if h is not None:
            starts.append(abs(h.start - s.start))
            ends.append(abs(h.end - s.end))
    if not starts:
        return {"n": 0}
    q = lambda xs, p: float(np.percentile(xs, p))
    return {"n": len(starts), "median_start": statistics.median(starts), "p90_start": q(starts, 90), "max_start": max(starts),
            "median_end": statistics.median(ends), "p90_end": q(ends, 90), "max_end": max(ends)}
