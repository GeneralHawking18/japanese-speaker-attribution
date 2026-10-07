import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from jftlab.audio import load_wav16k
from jftlab.diar_pyannote import PyannoteDiar

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
wave, dur = load_wav16k(Path(sys.argv[1]))
t0 = time.perf_counter()
res = PyannoteDiar(token=os.environ["HF_TOKEN"], device=os.environ.get("DEVICE", "cpu")).diarize(wave, None, 2, 3)
for t in res["exclusive"]:
    print(f"{t.start:6.2f} → {t.end:6.2f}  {t.speaker}")
print(f"{len(res['exclusive'])} turns trong {time.perf_counter() - t0:.1f}s cho audio {dur:.1f}s")
