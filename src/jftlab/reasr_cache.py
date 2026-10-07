"""Cache text re-ASR theo khóa (start, end) để quét tham số không chạy lại model."""
from pathlib import Path
from typing import Callable

from jftlab.io import load_json, save_json


def cache_key(start: float, end: float) -> str:
    return f"{start:.2f}:{end:.2f}"


class ReAsrCache:
    def __init__(self, path: Path, backend: Callable[[list[tuple[float, float]]], list[str]] | None) -> None:
        self.path = Path(path)
        self.backend = backend
        self.data: dict[str, str] = load_json(self.path) if self.path.exists() else {}

    def __call__(self, ranges: list[tuple[float, float]]) -> list[str]:
        keys = [cache_key(s, e) for s, e in ranges]
        missing = [(r, k) for r, k in zip(ranges, keys) if k not in self.data]
        if missing:
            if self.backend is None:
                raise RuntimeError(f"Thiếu {len(missing)} mảnh trong cache {self.path} và không có model để chạy.")
            texts = self.backend([r for r, _ in missing])
            for (_, k), t in zip(missing, texts):
                self.data[k] = t
            save_json(self.path, self.data)
        return [self.data[k] for k in keys]
