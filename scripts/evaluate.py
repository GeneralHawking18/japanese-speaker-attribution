"""Đánh giá một run: results/<run>.json, results/<run>.md, dòng tóm tắt trong results/summary.md."""
import argparse
from pathlib import Path

from jftlab.evaluate import aggregate, evaluate_asr_only, evaluate_clip, evaluate_diar_only, render_markdown
from jftlab.io import list_ids, load_json, load_label, save_json

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_COLS = ["attribution_accuracy_dialogue", "attribution_accuracy_narrator", "mean_cp_cer", "mean_cer", "mean_der",
                "mean_ambiguous_ratio", "mean_rtf_total"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--kind", choices=["final", "asr_only", "diar_only"], default="final")
    ap.add_argument("--diar-dir", default="work/diar")
    ap.add_argument("--append-summary", action="store_true")
    args = ap.parse_args()
    per_clip = []
    for cid in list_ids(ROOT, args.split):
        label_path = ROOT / "data" / args.split / "labels" / f"{cid}.json"
        if not label_path.exists():
            print(f"bỏ qua {cid}: chưa có nhãn")
            continue
        label = load_label(label_path)
        if args.kind == "final":
            per_clip.append(evaluate_clip(label, load_json(ROOT / "work" / "final" / args.run / f"{cid}.json")))
        elif args.kind == "asr_only":
            per_clip.append(evaluate_asr_only(label, load_json(ROOT / "work" / "asr" / f"{cid}.json")))
        else:
            per_clip.append(evaluate_diar_only(label, load_json(ROOT / args.diar_dir / f"{cid}.json")))
    summary = aggregate(per_clip)
    env = ROOT / "results" / "env.json"
    save_json(ROOT / "results" / f"{args.run}.json", {"run": args.run, "split": args.split, "kind": args.kind,
                                                        "env": str(env) if env.exists() else None, "summary": summary, "per_clip": per_clip})
    md = render_markdown(args.run, summary, per_clip)
    (ROOT / "results" / f"{args.run}.md").write_text(md, encoding="utf-8")
    print(md.split("## Theo clip")[0])
    if args.append_summary:
        p = ROOT / "results" / "summary.md"
        if not p.exists():
            p.write_text("| run | " + " | ".join(SUMMARY_COLS) + " |\n|" + "---|" * (len(SUMMARY_COLS) + 1) + "\n", encoding="utf-8")
        row = "| " + args.run + " | " + " | ".join(f"{summary[c]:.3f}" if isinstance(summary.get(c), float) else "-" for c in SUMMARY_COLS) + " |\n"
        p.open("a", encoding="utf-8").write(row)


if __name__ == "__main__":
    main()
