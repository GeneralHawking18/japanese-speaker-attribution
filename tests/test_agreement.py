import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from agreement import compare_labels  # noqa: E402

from jftlab.io import load_label  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "label_sample.json"


def test_identical_labels_agree_perfectly():
    lab = load_label(FIX)
    r = compare_labels(lab, lab)
    assert r["der"] == 0.0 and r["cer"] == 0.0
