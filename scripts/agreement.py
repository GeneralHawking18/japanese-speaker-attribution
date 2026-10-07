"""Độ nhất quán giữa hai người gán nhãn. Spec thử nghiệm mục 3.6."""
import argparse
from pathlib import Path

from jftlab.io import Label, load_label
from jftlab.metrics import cer, der

ROOT = Path(__file__).resolve().parents[1]


def compare_labels(a: Label, b: Label) -> dict:
    ta = "".join(s.text for s in sorted(a.sentences, key=lambda s: s.start))
    tb = "".join(s.text for s in sorted(b.sentences, key=lambda s: s.start))
    return {"id": a.id, "der": der(a.turns, b.turns)["der"], "cer": cer(ta, tb)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    args = ap.parse_args()
    rows = []
    for pa in sorted((ROOT / args.a).glob("*.json")):
        pb = ROOT / args.b / pa.name
        if pb.exists():
            rows.append(compare_labels(load_label(pa), load_label(pb)))
    lines = ["| id | DER | CER |", "|---|---|---|"] + [f"| {r['id']} | {r['der']:.3f} | {r['cer']:.3f} |" for r in rows]
    mean_der = sum(r["der"] for r in rows) / len(rows) if rows else 0.0
    mean_cer = sum(r["cer"] for r in rows) / len(rows) if rows else 0.0
    lines += ["", f"Trung bình: DER {mean_der:.3f} (ngưỡng 0.05), CER {mean_cer:.3f} (ngưỡng 0.02)"]
    out = "\n".join(lines) + "\n"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "agreement.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
