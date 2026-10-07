"""Đọc wav 16 kHz mono thành float32 và cắt theo giây."""
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def load_wav16k(path: Path) -> tuple[np.ndarray, float]:
    wave, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != SR or wave.ndim != 1:
        raise ValueError(f"{path}: cần mono {SR} Hz, nhận sr={sr} ndim={wave.ndim}. Chạy scripts/preprocess.py trước.")
    return wave, len(wave) / SR


def slice_audio(wave: np.ndarray, start: float, end: float, sr: int = SR) -> np.ndarray:
    a = max(0, int(round(start * sr)))
    b = min(len(wave), int(round(end * sr)))
    return wave[a:b]
