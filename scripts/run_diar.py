"""Chạy Community-1 trên một split, cache ra work/diar/<id>.json."""
import argparse
import csv
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from jftlab.audio import load_wav16k
from jftlab.config import load_config
from jftlab.diar_pyannote import PyannoteDiar
from jftlab.io import list_ids, save_json, turn_to_dict

ROOT = Path(__file__).resolve().parents[1]


def read_meta(split: str) -> dict[str, dict]:
    p = ROOT / "data" / split / "meta.csv"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--num-speakers-from-meta", action="store_true")
    ap.add_argument("--out", default="work/diar")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)
    meta = read_meta(args.split) if args.num_speakers_from_meta else {}
    diar = PyannoteDiar(token=os.environ["HF_TOKEN"], device=os.environ.get("DEVICE", "cpu"))
    for cid in list_ids(ROOT, args.split):
        out = ROOT / args.out / f"{cid}.json"
        if out.exists() and not args.force:
            continue
        wave, _ = load_wav16k(ROOT / "work" / args.split / "wav16k" / f"{cid}.wav")
        n = int(meta[cid]["n_speakers"]) if cid in meta and meta[cid].get("n_speakers") else None
        params = {"num_speakers": n, "min_speakers": cfg.min_speakers, "max_speakers": cfg.max_speakers}
        t0 = time.perf_counter()
        res = diar.diarize(wave, **params)
        save_json(out, {"id": cid, "elapsed_s": round(time.perf_counter() - t0, 2), "params": params,
                        "exclusive": [turn_to_dict(t) for t in res["exclusive"]],
                        "full": [turn_to_dict(t) for t in res["full"]]})
        print(f"{cid}: {len(res['exclusive'])} exclusive turns, {len({t.speaker for t in res['exclusive']})} speakers")


if __name__ == "__main__":
    main()
