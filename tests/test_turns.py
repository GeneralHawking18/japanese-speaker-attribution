from jftlab.turns import clean_turns
from jftlab.types import Turn

RAW = [
    Turn(0.30, 3.20, "SPEAKER_01"),
    Turn(4.10, 7.10, "SPEAKER_00"),
    Turn(7.10, 8.60, "SPEAKER_02"),
    Turn(8.62, 8.72, "SPEAKER_00"),  # rác 0.10 s
    Turn(8.90, 10.10, "SPEAKER_00"),
    Turn(10.30, 11.20, "SPEAKER_02"),
    Turn(12.60, 14.80, "SPEAKER_01"),
]


def test_drops_short_turn_and_renumbers_by_first_appearance(cfg):
    out = clean_turns(RAW, cfg)
    assert out == [
        Turn(0.30, 3.20, "S00"),
        Turn(4.10, 7.10, "S01"),
        Turn(7.10, 8.60, "S02"),
        Turn(8.90, 10.10, "S01"),
        Turn(10.30, 11.20, "S02"),
        Turn(12.60, 14.80, "S00"),
    ]


def test_merges_same_label_with_small_gap(cfg):
    out = clean_turns([Turn(0.0, 1.0, "A"), Turn(1.2, 2.0, "A"), Turn(2.5, 3.0, "B")], cfg)
    assert out == [Turn(0.0, 2.0, "S00"), Turn(2.5, 3.0, "S01")]


def test_keeps_short_turn_glued_to_same_label(cfg):
    out = clean_turns([Turn(0.0, 1.0, "A"), Turn(1.02, 1.10, "A")], cfg)
    assert out == [Turn(0.0, 1.10, "S00")]


def test_sorts_by_start(cfg):
    out = clean_turns([Turn(2.0, 3.0, "B"), Turn(0.0, 1.0, "A")], cfg)
    assert [t.speaker for t in out] == ["S00", "S01"]
    assert out[0].start == 0.0


def test_empty_input(cfg):
    assert clean_turns([], cfg) == []
