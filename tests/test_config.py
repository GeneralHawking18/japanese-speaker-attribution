from pathlib import Path

import pytest

from jftlab.config import load_config
from jftlab.types import MatchingConfig


def test_default_config_matches_design_spec():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg == MatchingConfig()
    assert cfg.tau_dominance == 0.75
    assert cfg.cut_padding_s == 0.15
    assert cfg.max_audio_s == 600


def test_load_config_overrides_one_field(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("tau_dominance: 0.6\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.tau_dominance == 0.6
    assert cfg.cut_padding_s == 0.15


def test_load_config_rejects_unknown_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("tau: 0.6\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(p)
