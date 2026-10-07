"""Smoke test: in chunks của một file wav 16 kHz."""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from jftlab.asr_kotoba import KotobaAsr
from jftlab.audio import load_wav16k

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
wave, dur = load_wav16k(Path(sys.argv[1]))
t0 = time.perf_counter()
segs = KotobaAsr(device=os.environ.get("DEVICE", "cpu")).transcribe(wave, dur)
for s in segs:
    print(f"{s.start:6.2f} → {s.end:6.2f}  {s.text}")
print(f"{len(segs)} segments trong {time.perf_counter() - t0:.1f}s cho audio {dur:.1f}s")
