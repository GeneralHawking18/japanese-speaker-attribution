from jftlab.merge import merge_sentences
from jftlab.types import Attributed


def A(s, e, text, spk, via="direct"):
    return Attributed(s, e, text, spk, via, 1.0, 1.0)


def test_merges_split_sentence_same_speaker(cfg):
    segs = [A(12.55, 13.60, "男の人は", "S00"), A(13.65, 14.90, "何番線に行きますか。", "S00")]
    out = merge_sentences(segs, cfg)
    assert len(out) == 1
    assert out[0].text == "男の人は何番線に行きますか。"
    assert (out[0].start, out[0].end) == (12.55, 14.90)


def test_does_not_merge_when_previous_ends_with_terminal_punct(cfg):
    segs = [A(0, 1, "はい。", "S00"), A(1.1, 2, "行きます。", "S00")]
    assert len(merge_sentences(segs, cfg)) == 2


def test_does_not_merge_different_speakers_or_large_gap(cfg):
    segs = [A(0, 1, "男の人は", "S00"), A(1.1, 2, "何番線", "S01"), A(3.0, 4, "ですか", "S01")]
    out = merge_sentences(segs, cfg)
    assert [o.text for o in out] == ["男の人は", "何番線", "ですか"]


def test_merge_keeps_min_dominance_and_marks_via(cfg):
    segs = [Attributed(0, 1, "男の人は", "S00", "direct", 1.0, 1.0),
            Attributed(1.1, 2, "何番線", "S00", "re_asr", 0.8, 0.9)]
    out = merge_sentences(segs, cfg)
    assert out[0].via == "direct+re_asr"
    assert out[0].dominance == 0.8


def test_output_is_punct_normalized_and_rounded(cfg):
    segs = [A(0.123, 1.456, "はい, 行きますよ.", "S00")]
    out = merge_sentences(segs, cfg)
    assert out[0].text == "はい、行きますよ。"
    assert (out[0].start, out[0].end) == (0.12, 1.46)
