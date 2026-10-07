"""Quét tham số: chạy pipeline từ cache cho từng config, đánh giá, xếp hạng."""
import argparse
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_pipeline import make_backend, run_one  # noqa: E402

from jftlab.config import load_config  # noqa: E402
from jftlab.evaluate import aggregate, evaluate_clip  # noqa: E402
from jftlab.io import list_ids, load_label, save_json  # noqa: E402
from jftlab.sweep import expand_full, expand_one_at_a_time, pick_best  # noqa: E402


def format_metric(val):
    """Format metric value: '-' for None/missing, otherwise 3 decimals."""
    return "-" if val is None else f"{val:.3f}"


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="configs/default.yaml")
    ap.add_argument("--grid", default="configs/grid.yaml")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--full", default="", help="khóa quét lưới đầy đủ, cách nhau bằng dấu phẩy")
    ap.add_argument("--no-model", action="store_true")
    args = ap.parse_args()
    base = load_config(ROOT / args.base)
    grid = yaml.safe_load((ROOT / args.grid).read_text(encoding="utf-8"))
    rows_cfg = expand_full(base, grid, args.full.split(",")) if args.full else expand_one_at_a_time(base, grid)
    backend = make_backend(args.no_model)
    ids = [c for c in list_ids(ROOT, args.split) if (ROOT / "data" / args.split / "labels" / f"{c}.json").exists()]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    results = []
    for name, cfg in rows_cfg:
        run = f"sweep_{stamp}/{name}"
        per_clip = [evaluate_clip(load_label(ROOT / "data" / args.split / "labels" / f"{cid}.json"),
                                  run_one(cid, args.split, run, "hybrid", cfg, name, backend)) for cid in ids]
        summary = aggregate(per_clip)
        results.append({"name": name, **{k: v for k, v in summary.items() if k != "errors"}})
        print(f"{name}: dialogue={summary.get('attribution_accuracy_dialogue')} ambiguous={summary.get('mean_ambiguous_ratio')}")
    best = pick_best(results)
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    save_json(ROOT / "results" / f"sweep_{stamp}.json", {"rows": results, "best": best["name"]})
    lines = [f"# Sweep {stamp}", "", "| config | câu đúng (dialogue) | cpCER | ambiguous | DER |", "|---|---|---|---|---|"]
    for r in results:
        mark = " **(chọn)**" if r["name"] == best["name"] else ""
        lines.append(f"| {r['name']}{mark} | {format_metric(r.get('attribution_accuracy_dialogue'))} | {format_metric(r.get('mean_cp_cer'))} | "
                     f"{format_metric(r.get('mean_ambiguous_ratio'))} | {format_metric(r.get('mean_der'))} |")
    (ROOT / "results" / f"sweep_{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"chọn: {best['name']}")


if __name__ == "__main__":
    main()
