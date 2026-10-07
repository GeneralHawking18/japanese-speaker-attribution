import pytest

from jftlab.reasr_cache import ReAsrCache, cache_key


def test_cache_key_rounds_two_decimals():
    assert cache_key(3.9, 7.249) == "3.90:7.25"


def test_cache_calls_backend_only_for_missing(tmp_path):
    calls = []

    def backend(ranges):
        calls.append(list(ranges))
        return [f"t{r}" for r in ranges]

    c = ReAsrCache(tmp_path / "c.json", backend)
    assert c([(0, 1), (1, 2)]) == ["t(0, 1)", "t(1, 2)"]
    c2 = ReAsrCache(tmp_path / "c.json", backend)
    assert c2([(1, 2), (2, 3)]) == ["t(1, 2)", "t(2, 3)"]
    assert calls == [[(0, 1), (1, 2)], [(2, 3)]]


def test_cache_without_backend_raises_on_miss(tmp_path):
    c = ReAsrCache(tmp_path / "c.json", None)
    with pytest.raises(RuntimeError):
        c([(0, 1)])
    assert c([]) == []
