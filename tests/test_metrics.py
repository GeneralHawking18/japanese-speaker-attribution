import pytest

from jftlab.io import LabelSentence
from jftlab.metrics import attribution_accuracy, cer, cp_cer, der, map_speakers, timestamp_drift
from jftlab.types import Attributed, Turn


def A(s, e, text, spk, via="direct", dom=1.0):
    return Attributed(s, e, text, spk, via, dom, 1.0)


REF_TURNS = [Turn(0.3, 3.2, "N"), Turn(4.1, 7.05, "A"), Turn(7.2, 8.6, "B")]
HYP_TURNS = [Turn(0.3, 3.2, "S00"), Turn(4.1, 7.1, "S01"), Turn(7.1, 8.6, "S02")]
REF_SENT = [LabelSentence("N", 0.3, 3.2, "一番。男の人と女の人が話しています。"),
            LabelSentence("A", 4.1, 7.05, "すみません、この電車は新宿に行きますか？"),
            LabelSentence("B", 7.2, 8.6, "はい、行きますよ。")]
HYP_SEGS = [A(0.25, 3.3, "一番。男の人と女の人が話しています。", "S00"),
            A(4.05, 7.1, "すみません、この電車は新宿に行きますか？", "S01", "re_asr"),
            A(7.1, 8.7, "はい、行きますよ。", "S02", "re_asr")]
ROLES = {"N": "narrator", "A": "dialogue", "B": "dialogue"}


def test_cer_normalizes_and_guards_empty():
    assert cer("3番線です。", "３番線です") == 0.0
    assert cer("はい", "はい、いいえ") == pytest.approx(1.5)  # 3 ký tự chèn / 2 ký tự tham chiếu
    assert cer("。", "") == 0.0
    assert cer("。", "はい") == 1.0


def test_map_speakers_hungarian():
    assert map_speakers(REF_TURNS, HYP_TURNS) == {"S00": "N", "S01": "A", "S02": "B"}


def test_map_speakers_with_overlapping_reference_turns_does_not_crash():
    ref = [Turn(0, 2, "A"), Turn(1.5, 3, "B")]
    hyp = [Turn(0, 1.8, "X"), Turn(1.8, 3, "Y")]
    assert map_speakers(ref, hyp) == {"X": "A", "Y": "B"}


def test_attribution_accuracy_all_correct():
    r = attribution_accuracy(REF_SENT, HYP_SEGS, {"S00": "N", "S01": "A", "S02": "B"}, ROLES)
    assert (r["n_total"], r["n_correct"], r["n_missing"]) == (3, 3, 0)
    assert r["accuracy"] == 1.0
    assert r["by_role"]["dialogue"]["n_total"] == 2
    assert r["errors"] == []


def test_attribution_accuracy_records_error_with_via():
    hyp = [HYP_SEGS[0], A(4.05, 8.7, "すみません、この電車は新宿に行きますか？はい、行きますよ。", "S01", "direct", 0.67)]
    r = attribution_accuracy(REF_SENT, hyp, {"S00": "N", "S01": "A", "S02": "B"}, ROLES)
    assert r["n_correct"] == 2
    err = r["errors"][0]
    assert err["ref_speaker"] == "B" and err["hyp_speaker"] == "A" and err["hyp_via"] == "direct"


def test_attribution_missing_when_no_hyp_overlaps():
    r = attribution_accuracy(REF_SENT, [HYP_SEGS[0]], {"S00": "N"}, ROLES)
    assert r["n_missing"] == 2 and r["n_correct"] == 1


def test_cp_cer_zero_when_perfect_and_positive_when_merged_wrong():
    assert cp_cer(REF_SENT, HYP_SEGS) == 0.0
    # đổi chéo text giữa hai speaker vẫn cho 0 vì ánh xạ speaker là tối ưu; lỗi thật là gộp hai người vào một
    merged = [HYP_SEGS[0], A(4.05, 8.7, "すみません、この電車は新宿に行きますか？はい、行きますよ。", "S01")]
    assert cp_cer(REF_SENT, merged) > 0.2


def test_der_perfect_and_with_confusion():
    out = der(REF_TURNS, HYP_TURNS, collar=0.25)
    assert out["der"] < 0.05
    bad = [Turn(0.3, 3.2, "S00"), Turn(4.1, 8.6, "S01")]
    assert der(REF_TURNS, bad)["confusion"] > 0.1


def test_timestamp_drift():
    d = timestamp_drift(REF_SENT, HYP_SEGS)
    assert d["n"] == 3
    assert d["median_start"] == pytest.approx(0.05, abs=1e-6)
    assert d["max_end"] == pytest.approx(0.10, abs=1e-6)


def test_der_identical_span_turns_with_different_speakers_not_overwritten():
    ref = [Turn(0, 2, "A"), Turn(0, 2, "B"), Turn(2, 4, "A")]
    hyp = [Turn(0, 4, "S00")]
    r = der(ref, hyp, collar=0.0)
    assert r["missed"] == pytest.approx(1 / 3, abs=0.01)
    assert r["confusion"] == pytest.approx(0.0, abs=0.01)
    assert r["der"] == pytest.approx(1 / 3, abs=0.01)
