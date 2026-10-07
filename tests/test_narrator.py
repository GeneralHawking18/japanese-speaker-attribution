from jftlab.narrator import detect_narrator
from jftlab.types import Attributed, Turn


def A(s, e, text, spk):
    return Attributed(s, e, text, spk, "direct", 1.0, 1.0)


TURNS = [Turn(0.3, 3.2, "S00"), Turn(4.1, 7.1, "S01"), Turn(7.1, 8.6, "S02"),
         Turn(8.9, 10.1, "S01"), Turn(10.3, 11.2, "S02"), Turn(12.6, 14.8, "S00")]
SEGS = [A(0.25, 3.3, "一番。男の人と女の人が話しています。", "S00"),
        A(4.05, 7.1, "すみません、この電車は新宿に行きますか？", "S01"),
        A(7.1, 8.7, "はい、行きますよ。", "S02"),
        A(8.95, 10.05, "何番線ですか？", "S01"),
        A(10.25, 11.3, "三番線です。", "S02"),
        A(12.55, 14.9, "男の人は何番線に行きますか。", "S00")]


def test_detects_narrator_at_both_ends_with_pattern():
    roles, warnings = detect_narrator(SEGS, TURNS)
    assert roles == {"S00": "narrator", "S01": "dialogue", "S02": "dialogue"}
    assert warnings == []


def test_two_speakers_all_dialogue():
    segs = [s for s in SEGS if s.speaker != "S00"]
    turns = [t for t in TURNS if t.speaker != "S00"]
    roles, warnings = detect_narrator(segs, turns)
    assert roles == {"S01": "dialogue", "S02": "dialogue"}
    assert warnings == []


def test_single_speaker_does_not_raise():
    roles, warnings = detect_narrator([SEGS[1]], [TURNS[1]])
    assert roles == {"S01": "dialogue"}


def test_interleaved_speaker_with_pattern_only_warns():
    # S00 nói xen giữa S01 và S02 → không phải narrator dù text có 番
    turns = [Turn(0, 1, "S01"), Turn(1, 2, "S00"), Turn(2, 3, "S02"), Turn(3, 4, "S01")]
    segs = [A(0, 1, "はい。", "S01"), A(1, 2, "三番です。", "S00"), A(2, 3, "ええ。", "S02"), A(3, 4, "そう。", "S01")]
    roles, warnings = detect_narrator(segs, turns)
    assert all(r == "dialogue" for r in roles.values())
    assert warnings == ["narrator_uncertain"]


def test_positional_only_without_pattern_is_uncertain():
    turns = [Turn(0, 1, "S00"), Turn(1, 2, "S01"), Turn(2, 3, "S02")]
    segs = [A(0, 1, "こんにちは。", "S00"), A(1, 2, "はい。", "S01"), A(2, 3, "ええ。", "S02")]
    roles, warnings = detect_narrator(segs, turns)
    assert all(r == "dialogue" for r in roles.values())
    assert warnings == ["narrator_uncertain"]
