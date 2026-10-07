"""Gộp segment liên tiếp cùng speaker thành câu. Spec thiết kế mục 3.6."""
from jftlab.normalize import normalize_punct
from jftlab.types import Attributed, MatchingConfig

_TERMINAL = ("。", "？", "！")


def merge_sentences(segs: list[Attributed], cfg: MatchingConfig) -> list[Attributed]:
    out: list[Attributed] = []
    for s in sorted(segs, key=lambda x: x.start):
        text = normalize_punct(s.text)
        cur = Attributed(round(s.start, 2), round(s.end, 2), text, s.speaker, s.via, s.dominance, s.coverage)
        prev = out[-1] if out else None
        if (prev is not None and prev.speaker == cur.speaker
                and (cur.start - prev.end) < cfg.sentence_merge_gap_s
                and not prev.text.endswith(_TERMINAL)):
            prev.end = cur.end
            prev.text += cur.text
            if cur.via != prev.via.split("+")[-1]:
                prev.via = f"{prev.via}+{cur.via}"
            prev.dominance = min(prev.dominance, cur.dominance)
            prev.coverage = min(prev.coverage, cur.coverage)
        else:
            out.append(cur)
    return out
