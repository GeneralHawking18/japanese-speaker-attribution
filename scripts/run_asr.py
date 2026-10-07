"""Chạy Kotoba trên toàn bộ wav16k của một split, cache ra work/asr/<id>.json."""
import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from jftlab.asr_kotoba import KotobaAsr
from jftlab.audio import load_wav16k
from jftlab.io import list_ids, save_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    asr = KotobaAsr(device=os.environ.get("DEVICE", "cpu"))
    for cid in list_ids(ROOT, args.split):
        out = ROOT / "work" / "asr" / f"{cid}.json"
        if out.exists() and not args.force:
            continue
        wave, dur = load_wav16k(ROOT / "work" / args.split / "wav16k" / f"{cid}.wav")
        t0 = time.perf_counter()
        segs = asr.transcribe(wave, dur)
        save_json(out, {"id": cid, "duration": round(dur, 2), "elapsed_s": round(time.perf_counter() - t0, 2),
                        "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text} for s in segs]})
        print(f"{cid}: {len(segs)} segments")


if __name__ == "__main__":
    main()
