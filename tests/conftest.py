"""Synthetic markets shared by the tests."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest


class Market(NamedTuple):
    factor: pd.DataFrame
    returns: pd.DataFrame
    universe: pd.DataFrame
    sectors: pd.Series


@pytest.fixture
def market() -> Market:
    """Return panels with ties, missing values and a universe that changes."""
    random = np.random.default_rng(3)
    shape = (120, 45)
    dates = pd.bdate_range("2020-01-01", periods=shape[0], name="date")
    assets = pd.Index([f"A{number:02}" for number in range(shape[1])], name="asset")
    factor = random.standard_normal(shape)
    factor[:, ::3] = factor[:, ::3].round(1)
    factor[random.random(shape) < 0.1] = np.nan
    returns = random.normal(0, 0.02, shape)
    returns[random.random(shape) < 0.01] = np.nan
    universe = random.random(shape) < 0.85
    universe[5, 10:] = False  # Too few assets for an IC.
    return Market(
        pd.DataFrame(factor, dates, assets),
        pd.DataFrame(returns, dates, assets),
        pd.DataFrame(universe, dates, assets),
        pd.Series(random.choice(["energy", "health", "tech"], shape[1]), assets),
    )


def noise_returns(seed: int, num_dates: int = 400, num_assets: int = 60) -> pd.DataFrame:
    """Return independent normal returns."""
    random = np.random.default_rng(seed)
    return pd.DataFrame(random.normal(0, 0.02, (num_dates, num_assets)))
