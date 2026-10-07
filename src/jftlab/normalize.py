"""Chuẩn hóa text tiếng Nhật. normalize_text cho số đo, normalize_punct cho output."""
import re
import unicodedata

import neologdn

_PUNCT_RE = re.compile(r"[。、？！?!,.\s　]")
_HALF_TO_FULL = str.maketrans({",": "、", ".": "。", "?": "？", "!": "！"})


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = neologdn.normalize(t)
    t = _PUNCT_RE.sub("", t)
    return t.lower()


def normalize_punct(text: str) -> str:
    t = re.sub(r"[\s　]+", "", text)
    return t.translate(_HALF_TO_FULL)
