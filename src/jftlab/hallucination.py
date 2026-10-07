"""Nhận diện chữ bịa của Whisper chỉ bằng text. Spec thiết kế mục 3.2."""
import re

KNOWN_PHRASES: tuple[str, ...] = (
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録",
    "おやすみなさい",
    "最後までご視聴",
)
_PUNCT = "。、？！?!,. 　"
_REPEAT = re.compile(r"(.{2,6}?)\1{3,}")


def is_hallucination(text: str) -> str | None:
    core = text.strip(_PUNCT)
    if not core:
        return "known_phrase"
    for p in KNOWN_PHRASES:
        if p in core and len(core) <= len(p) + 4:
            return "known_phrase"
    if _REPEAT.search(core):
        return "repeat_ngram"
    return None
