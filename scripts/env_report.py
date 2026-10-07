"""Ghi phiên bản môi trường ra results/env.json để mọi kết quả tham chiếu."""
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKGS = ["torch", "torchaudio", "transformers", "pyannote.audio", "stable-ts", "punctuators", "jiwer", "neologdn"]


def version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def gpu() -> str | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return None


def ffmpeg() -> str | None:
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:
        return None


report = {"python": sys.version.split()[0], "platform": platform.platform(), "gpu": gpu(), "ffmpeg": ffmpeg(),
          "packages": {p: version(p) for p in PKGS}}
out = ROOT / "results" / "env.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
