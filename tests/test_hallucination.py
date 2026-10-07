from jftlab.hallucination import is_hallucination


def test_known_phrase():
    assert is_hallucination("ご視聴ありがとうございました") == "known_phrase"
    assert is_hallucination("ご視聴ありがとうございました。") == "known_phrase"


def test_known_phrase_inside_long_real_sentence_is_kept():
    assert is_hallucination("先生はご視聴ありがとうございましたと言って、教室を出ました。") is None


def test_repeat_ngram():
    assert is_hallucination("はいはいはいはいはい") == "repeat_ngram"
    assert is_hallucination("そうですねそうですねそうですねそうですね") == "repeat_ngram"


def test_normal_sentence():
    assert is_hallucination("すみません、この電車は新宿に行きますか？") is None
    assert is_hallucination("ええ、ええ、そうですね。") is None


def test_empty():
    assert is_hallucination("") == "known_phrase"
