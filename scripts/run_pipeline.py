"""Chạy hybrid hoặc turn_first từ cache ASR/diar, ghi work/final/<run>/<id>.json."""
import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from jftlab.config import load_config
from jftlab.io import attributed_to_dict, dict_to_turn, list_ids, load_json, save_json, turn_to_dict
from jftlab.pipeline import run_hybrid, run_turn_first
from jftlab.reasr_cache import ReAsrCache
from jftlab.types import Segment

ROOT = Path(__file__).resolve().parents[1]


def make_backend(no_model: bool):
    if no_model:
        return None
    from jftlab.asr_kotoba import KotobaAsr
    from jftlab.audio import load_wav16k, slice_audio
    asr = KotobaAsr(device=os.environ.get("DEVICE", "cpu"))
    state = {"wave": None}

    def backend(ranges):
        return asr.transcribe_batch([slice_audio(state["wave"], s, e) for s, e in ranges])

    backend.state = state
    backend.load = load_wav16k
    return backend


def run_one(cid: str, split: str, run: str, mode: str, cfg, cfg_path: str, backend) -> dict:
    asr = load_json(ROOT / "work" / "asr" / f"{cid}.json")
    diar = load_json(ROOT / "work" / "diar" / f"{cid}.json")
    segs = [Segment(s["start"], s["end"], s["text"]) for s in asr["segments"]]
    raw_turns = [dict_to_turn(t) for t in diar["exclusive"]]
    if backend is not None:
        backend.state["wave"], _ = backend.load(ROOT / "work" / split / "wav16k" / f"{cid}.wav")
    reasr = ReAsrCache(ROOT / "work" / "reasr_cache" / f"{cid}.json", backend)
    t0 = time.perf_counter()
    res = run_hybrid(segs, raw_turns, cfg, reasr, asr["duration"]) if mode == "hybrid" \
        else run_turn_first(raw_turns, cfg, reasr, asr["duration"])
    out = {"id": cid, "duration": asr["duration"], "config": cfg_path, "mode": mode,
           "speakers": [{"id": k, "role": v} for k, v in sorted(res.roles.items())],
           "segments": [attributed_to_dict(s) for s in res.segments], "dropped": res.dropped,
           "diagnostics": {**res.diagnostics, "elapsed_match_s": round(time.perf_counter() - t0, 3),
                           "elapsed_asr_s": asr.get("elapsed_s"), "elapsed_diar_s": diar.get("elapsed_s")},
           "turns": [turn_to_dict(t) for t in res.turns]}
    save_json(ROOT / "work" / "final" / run / f"{cid}.json", out)
    return out


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["hybrid", "turn_first"], default="hybrid")
    ap.add_argument("--no-model", action="store_true", help="chỉ dùng cache re-ASR, không tải Kotoba")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)
    backend = make_backend(args.no_model)
    for cid in list_ids(ROOT, args.split):
        out = run_one(cid, args.split, args.run, args.mode, cfg, args.config, backend)
        d = out["diagnostics"]
        print(f"{cid}: {len(out['segments'])} segments, ambiguous={d.get('n_ambiguous', '-')}, dropped={d['n_dropped']}")


if __name__ == "__main__":
    main()
