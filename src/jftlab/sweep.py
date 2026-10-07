"""Sinh lưới tham số và chọn bộ tốt nhất. Spec thử nghiệm E4."""
import itertools
from dataclasses import replace

from jftlab.types import MatchingConfig

TIE_EPS = 0.005


def expand_one_at_a_time(base: MatchingConfig, grid: dict[str, list]) -> list[tuple[str, MatchingConfig]]:
    rows = [("base", base)]
    for key, values in grid.items():
        for v in values:
            if v == getattr(base, key):
                continue
            rows.append((f"{key}={v}", replace(base, **{key: v})))
    return rows


def expand_full(base: MatchingConfig, grid: dict[str, list], keys: list[str]) -> list[tuple[str, MatchingConfig]]:
    rows = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        name = ",".join(f"{k}={v}" for k, v in zip(keys, combo))
        rows.append((name, replace(base, **dict(zip(keys, combo)))))
    return rows


def pick_best(rows: list[dict]) -> dict:
    def get_accuracy(r: dict) -> float:
        acc = r.get("attribution_accuracy_dialogue")
        return acc if acc is not None else float("-inf")

    def get_ambiguity(r: dict) -> float:
        amb = r.get("mean_ambiguous_ratio")
        return amb if amb is not None else float("inf")

    best = max(rows, key=get_accuracy)
    top = [r for r in rows if get_accuracy(r) >= get_accuracy(best) - TIE_EPS]
    low = min(get_ambiguity(r) for r in top)
    top = [r for r in top if get_ambiguity(r) <= low + 1e-9]
    for r in top:
        if r["name"] == "base":
            return r
    return top[0]
