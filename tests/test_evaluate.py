from pathlib import Path

from jftlab.evaluate import aggregate, evaluate_clip, render_markdown
from jftlab.io import load_label

FIX = Path(__file__).parent / "fixtures" / "label_sample.json"
FINAL = {
    "id": "jft_dev_001", "duration": 9.0, "mode": "hybrid",
    "speakers": [{"id": "S00", "role": "narrator"}, {"id": "S01", "role": "dialogue"}, {"id": "S02", "role": "dialogue"}],
    "segments": [
        {"speaker": "S00", "start": 0.25, "end": 3.3, "text": "一番。男の人と女の人が話しています。", "via": "direct", "dominance": 1.0, "coverage": 0.95},
        {"speaker": "S01", "start": 4.05, "end": 7.1, "text": "すみません、この電車は新宿に行きますか？", "via": "re_asr", "dominance": 1.0, "coverage": 1.0},
        {"speaker": "S02", "start": 7.1, "end": 8.7, "text": "はい、行きますよ。", "via": "re_asr", "dominance": 1.0, "coverage": 1.0}],
    "dropped": [], "diagnostics": {"n_segments_asr": 3, "n_ambiguous": 1, "ambiguous_ratio": 0.333, "warnings": [],
                                   "elapsed_asr_s": 1.0, "elapsed_diar_s": 2.0, "elapsed_match_s": 0.1},
    "turns": [{"speaker": "S00", "start": 0.3, "end": 3.2}, {"speaker": "S01", "start": 4.1, "end": 7.1}, {"speaker": "S02", "start": 7.1, "end": 8.6}],
}


def test_evaluate_clip_perfect():
    r = evaluate_clip(load_label(FIX), FINAL)
    assert r["id"] == "jft_dev_001"
    assert r["attribution"]["accuracy"] == 1.0
    assert r["cer"] == 0.0
    assert r["cp_cer"] == 0.0
    assert r["der"]["der"] < 0.05
    assert r["speaker_count_ok"] is True
    assert r["narrator_ok"] is True
    assert r["rtf"]["total"] > 0


def test_aggregate_and_markdown():
    r = evaluate_clip(load_label(FIX), FINAL)
    agg = aggregate([r, r])
    assert agg["n_clips"] == 2
    assert agg["attribution_accuracy"] == 1.0
    assert agg["attribution_accuracy_dialogue"] == 1.0
    assert agg["mean_cer"] == 0.0
    assert agg["speaker_count_ok_ratio"] == 1.0
    md = render_markdown("hybrid_default", agg, [r, r])
    assert "hybrid_default" in md and "| jft_dev_001 |" in md
