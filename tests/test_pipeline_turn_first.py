from jftlab.pipeline import run_turn_first
from jftlab.types import Turn

RAW = [Turn(0.30, 3.20, "N"), Turn(4.10, 7.10, "A"), Turn(7.10, 8.60, "B"), Turn(12.60, 14.80, "N")]
ANSWERS = {(0.15, 3.35): "一番。男の人と女の人が話しています。", (3.95, 7.25): "すみません、この電車は新宿に行きますか？",
           (6.95, 8.75): "はい、行きますよ。", (12.45, 14.95): "男の人は何番線に行きますか。"}


def test_turn_first_assigns_by_construction(cfg):
    res = run_turn_first(RAW, cfg, lambda rs: [ANSWERS[r] for r in rs], audio_dur=15.0)
    assert [(s.start, s.end, s.speaker, s.via) for s in res.segments] == [
        (0.30, 3.20, "S00", "turn_first"), (4.10, 7.10, "S01", "turn_first"),
        (7.10, 8.60, "S02", "turn_first"), (12.60, 14.80, "S00", "turn_first")]
    assert res.roles["S00"] == "narrator"
    assert res.diagnostics["mode"] == "turn_first"
    assert res.diagnostics["n_turns"] == 4


def test_turn_first_drops_hallucinated_piece(cfg):
    res = run_turn_first([Turn(0, 1, "A"), Turn(2, 3, "B")], cfg, lambda rs: ["はい。", "ご視聴ありがとうございました"], audio_dur=3.0)
    assert [s.text for s in res.segments] == ["はい。"]
    assert res.diagnostics["n_dropped"] == 1


def test_turn_first_ranges_clamped_with_fractional_audio_dur(cfg):
    captured_ranges = []
    def capture_reasr(rs):
        captured_ranges.extend(rs)
        return ["text"] * len(rs)

    # Turn ending near boundary with non-2-decimal audio_dur
    # With padding, t.end + cfg.cut_padding_s could round up above audio_dur if not clamped properly
    res = run_turn_first([Turn(14.8, 14.9, "A")], cfg, capture_reasr, audio_dur=14.996)

    # All ranges must be within [0.0, audio_dur]
    for start, end in captured_ranges:
        assert start >= 0.0, f"Range start {start} is negative"
        assert end <= 14.996, f"Range end {end} exceeds audio_dur 14.996"
        assert start <= end, f"Range start {start} exceeds end {end}"
