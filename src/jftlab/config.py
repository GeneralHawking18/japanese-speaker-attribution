"""Đọc MatchingConfig từ YAML. Khóa lạ là lỗi, không im lặng bỏ qua."""
from dataclasses import fields, replace
from pathlib import Path

import yaml

from jftlab.types import MatchingConfig


def load_config(path: Path) -> MatchingConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = {f.name for f in fields(MatchingConfig)}
    unknown = set(raw) - known
    if unknown:
        raise KeyError(f"Khóa không hợp lệ trong {path}: {sorted(unknown)}")
    return replace(MatchingConfig(), **raw)
