"""Synthetic panels shared by the tests."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest


class Panel(NamedTuple):
    signal: pd.DataFrame
    returns: pd.DataFrame
    universe: pd.DataFrame


@pytest.fixture
def panel() -> Panel:
    """Return tables with ties, missing cells and a universe that changes."""
    random = np.random.default_rng(3)
    shape = (120, 45)
    index = pd.bdate_range("2020-01-01", periods=shape[0])
    columns = pd.Index([f"n{j}" for j in range(shape[1])])
    signal = random.standard_normal(shape)
    signal[:, ::3] = signal[:, ::3].round(1)
    signal[random.random(shape) < 0.1] = np.nan
    returns = random.normal(0, 0.02, shape)
    returns[random.random(shape) < 0.01] = np.nan
    universe = random.random(shape) < 0.85
    universe[5, 10:] = False  # Too few names for an IC.
    return Panel(
        pd.DataFrame(signal, index, columns),
        pd.DataFrame(returns, index, columns),
        pd.DataFrame(universe, index, columns),
    )
