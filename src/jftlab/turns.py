"""Dọn turn diarization: bỏ rác, gộp, đánh số lại. Spec thiết kế mục 3.3."""
from jftlab.types import MatchingConfig, Turn

ADJACENT_S = 0.05


def clean_turns(raw: list[Turn], cfg: MatchingConfig) -> list[Turn]:
    turns = sorted(raw, key=lambda t: (t.start, t.end))
    kept: list[Turn] = []
    for i, t in enumerate(turns):
        if (t.end - t.start) >= cfg.turn_min_s:
            kept.append(t)
            continue
        prev_same = i > 0 and turns[i - 1].speaker == t.speaker and (t.start - turns[i - 1].end) < ADJACENT_S
        next_same = i + 1 < len(turns) and turns[i + 1].speaker == t.speaker and (turns[i + 1].start - t.end) < ADJACENT_S
        if prev_same or next_same:
            kept.append(t)
    merged: list[Turn] = []
    for t in kept:
        if merged and merged[-1].speaker == t.speaker and (t.start - merged[-1].end) < cfg.turn_merge_gap_s:
            merged[-1] = Turn(merged[-1].start, max(merged[-1].end, t.end), t.speaker)
        else:
            merged.append(t)
    mapping: dict[str, str] = {}
    out: list[Turn] = []
    for t in merged:
        if t.speaker not in mapping:
            mapping[t.speaker] = f"S{len(mapping):02d}"
        out.append(Turn(t.start, t.end, mapping[t.speaker]))
    return out
