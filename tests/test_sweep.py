from jftlab.sweep import expand_full, expand_one_at_a_time, pick_best
from jftlab.types import MatchingConfig


def test_expand_one_at_a_time_skips_default_values():
    grid = {"tau_dominance": [0.6, 0.75, 0.85], "cut_padding_s": [0.15, 0.2]}
    rows = expand_one_at_a_time(MatchingConfig(), grid)
    names = [n for n, _ in rows]
    assert names == ["base", "tau_dominance=0.6", "tau_dominance=0.85", "cut_padding_s=0.2"]
    assert rows[1][1].tau_dominance == 0.6 and rows[1][1].cut_padding_s == 0.15


def test_expand_full_cartesian():
    grid = {"tau_dominance": [0.6, 0.75], "cut_padding_s": [0.1, 0.2]}
    rows = expand_full(MatchingConfig(), grid, ["tau_dominance", "cut_padding_s"])
    assert len(rows) == 4
    assert rows[0][0] == "tau_dominance=0.6,cut_padding_s=0.1"


def test_pick_best_prefers_accuracy_then_low_ambiguity_then_base():
    rows = [{"name": "base", "attribution_accuracy_dialogue": 0.98, "mean_ambiguous_ratio": 0.05},
            {"name": "tau_dominance=0.6", "attribution_accuracy_dialogue": 0.983, "mean_ambiguous_ratio": 0.02},
            {"name": "tau_dominance=0.85", "attribution_accuracy_dialogue": 0.99, "mean_ambiguous_ratio": 0.12}]
    assert pick_best(rows)["name"] == "tau_dominance=0.85"
    rows[2]["attribution_accuracy_dialogue"] = 0.984
    assert pick_best(rows)["name"] == "tau_dominance=0.6"
    rows[1]["mean_ambiguous_ratio"] = 0.05
    rows[1]["attribution_accuracy_dialogue"] = 0.98
    rows[2]["attribution_accuracy_dialogue"] = 0.98
    rows[2]["mean_ambiguous_ratio"] = 0.05
    assert pick_best(rows)["name"] == "base"


def test_pick_best_handles_none_accuracy():
    rows = [{"name": "base", "attribution_accuracy_dialogue": 0.98, "mean_ambiguous_ratio": 0.05},
            {"name": "bad_config", "attribution_accuracy_dialogue": None, "mean_ambiguous_ratio": 0.02}]
    assert pick_best(rows)["name"] == "base"


def test_pick_best_handles_missing_metrics():
    rows = [{"name": "base", "attribution_accuracy_dialogue": 0.98, "mean_ambiguous_ratio": 0.05},
            {"name": "bad_config"}]
    assert pick_best(rows)["name"] == "base"
