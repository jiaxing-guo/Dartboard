"""The steps of a factor test, each usable on its own."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from dartboard import _core
from dartboard._inputs import (
    Panel,
    align_to_returns,
    read_groups,
    read_returns,
    read_universe,
    require_at_least,
    to_float_array,
)


def compute_forward_returns(
    returns: Panel, *, holding_period: int, trading_delay: int = 1
) -> pd.DataFrame:
    """Compound each asset's returns over the holding period after a trade.

    Parameters
    ----------
    returns : pandas.DataFrame or pandas.Series
        Simple return of each asset on each date: 0.01 for a gain of 1%.
    holding_period : int
        Number of dates that a position is held.
    trading_delay : int, default 1
        Number of dates between the factor and the trade.

    Returns
    -------
    pandas.DataFrame
        In row ``t``, the compound return of rows ``t + trading_delay + 1`` to
        ``t + trading_delay + holding_period``. NaN where one of those returns is missing or
        infinite, or the panel ends first. A return of -1, a total loss, gives -1 and is not
        treated as missing.

    Examples
    --------
    >>> import pandas as pd
    >>> returns = pd.DataFrame({"AAPL": [0.0, -0.1, 0.5, 1.0]})
    >>> compute_forward_returns(returns, holding_period=2)["AAPL"].round(6).tolist()
    [2.0, nan, nan, nan]
    """
    require_at_least(1, holding_period=holding_period)
    require_at_least(0, trading_delay=trading_delay)
    returns = read_returns(returns)
    forward_returns = _core.compute_forward_returns(
        to_float_array(returns), trading_delay=trading_delay, holding_period=holding_period
    )
    return pd.DataFrame(forward_returns, index=returns.index, columns=returns.columns, copy=False)


def rank_assets(
    values: pd.DataFrame, *, universe: Panel | None = None, as_percentile: bool = False
) -> pd.DataFrame:
    """Rank the assets on each date, from the lowest value to the highest.

    The result equals ``values.where(universe).rank(axis=1, pct=as_percentile)``.

    Parameters
    ----------
    values : pandas.DataFrame
        Values to rank, dates by assets. NaN takes no rank.
    universe : pandas.DataFrame or pandas.Series, optional
        Whether each asset counts on each date. Every asset counts by default.
    as_percentile : bool, default False
        Divide each rank by the number of ranked assets on its date.

    Returns
    -------
    pandas.DataFrame
        Average ranks from 1, or percentile ranks up to 1.

    Examples
    --------
    >>> import pandas as pd
    >>> rank_assets(pd.DataFrame([[0.3, 0.1, 0.3]])).iloc[0].tolist()
    [2.5, 1.0, 2.5]
    """
    ranks = _core.rank_assets(
        to_float_array(values), read_universe(universe, values), as_percentile=as_percentile
    )
    return pd.DataFrame(ranks, index=values.index, columns=values.columns, copy=False)


def compute_rank_ic(
    factor: Panel,
    forward_returns: pd.DataFrame,
    *,
    universe: Panel | None = None,
    groups: Panel | None = None,
    min_assets: int = 20,
) -> pd.Series:
    """Compute the rank information coefficient (IC) of each date.

    The rank IC is the Spearman correlation between a factor and the returns that follow it.

    Parameters
    ----------
    factor : pandas.DataFrame or pandas.Series
        Score of each asset on each date.
    forward_returns : pandas.DataFrame
        Returns after each date, from `compute_forward_returns`.
    universe : pandas.DataFrame or pandas.Series, optional
        Whether each asset counts on each date. Every asset counts by default.
    groups : pandas.Series or pandas.DataFrame, optional
        Sector or other group of each asset. Assets are then ranked only against their own
        group, and the IC pools the groups.
    min_assets : int, default 20
        Fewest assets that give a date an IC.

    Returns
    -------
    pandas.Series
        IC of each date, NaN where a date has too few assets.
    """
    # A correlation needs two points.
    require_at_least(2, min_assets=min_assets)
    group_numbers, has_group = read_groups(groups, forward_returns)
    ic = _core.compute_rank_ic(
        to_float_array(align_to_returns(factor, forward_returns, name="factor")),
        to_float_array(forward_returns),
        read_universe(universe, forward_returns) & has_group,
        group_numbers,
        min_assets=min_assets,
    )
    return pd.Series(ic, index=forward_returns.index, name="ic")


def newey_west_t_statistic(values: npt.ArrayLike, *, lags: int) -> float:
    """Return the t-statistic of a mean with a Newey-West (Bartlett) variance.

    Parameters
    ----------
    values : array_like
        One value per date, oldest first, for example ICs. NaNs are dropped.
    lags : int
        Number of autocovariances in the variance. For the ICs of overlapping forward
        returns, use at least the holding period.

    Returns
    -------
    float
        The t-statistic, or NaN with fewer than two values.

    Examples
    --------
    >>> round(newey_west_t_statistic([0.01, 0.03, 0.02, 0.04], lags=0), 3)
    4.472
    """
    require_at_least(0, lags=lags)
    series = np.asarray(values, dtype=np.float64)
    return _core.newey_west_t_statistic(series[~np.isnan(series)], lags)
