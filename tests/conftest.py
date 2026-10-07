import pytest

from jftlab.types import MatchingConfig


@pytest.fixture
def cfg() -> MatchingConfig:
    return MatchingConfig()
