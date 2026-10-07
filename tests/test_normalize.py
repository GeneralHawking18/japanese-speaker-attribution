from jftlab.normalize import normalize_punct, normalize_text


def test_normalize_text_strips_punct_and_space_and_width():
    assert normalize_text("すみません、 この電車は 新宿に行きますか？") == "すみませんこの電車は新宿に行きますか"
    assert normalize_text("３番線です。") == "3番線です"
    assert normalize_text("ABC abc") == "abcabc"


def test_normalize_text_only_punct_is_empty():
    assert normalize_text("。？！") == ""


def test_normalize_punct_to_fullwidth_and_no_space():
    assert normalize_punct("はい, 行きますよ.") == "はい、行きますよ。"
    assert normalize_punct("何番線ですか?") == "何番線ですか？"
    assert normalize_punct(" 三番線です！ ") == "三番線です！"
