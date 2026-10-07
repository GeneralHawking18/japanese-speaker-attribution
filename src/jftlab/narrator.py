"""Rule phát hiện narrator đọc đề. Spec thiết kế mục 3.7."""
from jftlab.types import Attributed, Turn

NARRATOR_PATTERNS: tuple[str, ...] = ("問題", "質問", "正しいもの", "聞いてください", "話しています", "答え", "番")


def _non_interleaved(spk: str, turns: list[Turn]) -> bool:
    mine = [t for t in turns if t.speaker == spk]
    others = [t for t in turns if t.speaker != spk]
    if not mine or not others:
        return False
    lo = min(t.start for t in others)
    hi = max(t.end for t in others)
    return all(t.end <= lo or t.start >= hi for t in mine)


def detect_narrator(segs: list[Attributed], turns: list[Turn]) -> tuple[dict[str, str], list[str]]:
    speakers = sorted({t.speaker for t in turns} | {s.speaker for s in segs})
    roles = {s: "dialogue" for s in speakers}
    if len(speakers) != 3:
        return roles, []
    text_by = {s: "".join(x.text for x in segs if x.speaker == s) for s in speakers}
    positional = {s for s in speakers if _non_interleaved(s, turns)}
    textual = {s for s in speakers if any(p in text_by[s] for p in NARRATOR_PATTERNS)}
    both = positional & textual
    if len(both) == 1:
        roles[next(iter(both))] = "narrator"
        return roles, []
    if positional or textual:
        return roles, ["narrator_uncertain"]
    return roles, []
