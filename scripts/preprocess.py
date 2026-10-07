"""data/<split>/audio/* → work/<split>/wav16k/<id>.wav bằng ffmpeg (mono, 16 kHz, PCM16)."""
import argparse
import subprocess
from pathlib import Path

from jftlab.io import AUDIO_EXT

ROOT = Path(__file__).resolve().parents[1]


def convert(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", "-f", "wav", str(dst)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    args = ap.parse_args()
    src_dir = ROOT / "data" / args.split / "audio"
    for src in sorted(src_dir.iterdir()):
        if src.suffix.lower() not in AUDIO_EXT:
            continue
        dst = ROOT / "work" / args.split / "wav16k" / f"{src.stem}.wav"
        convert(src, dst)
        print(f"ok {src.name} → {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
