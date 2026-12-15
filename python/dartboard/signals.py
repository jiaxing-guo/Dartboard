"""Test how well a signal ranks the returns that follow it."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from dartboard import _core
from dartboard._frames import cells, require_at_least, require_same_labels, usable


@dataclass(frozen=True, slots=True, eq=False)
class SignalReport:
    """Result of `evaluate`.

    Attributes
    ----------
    ic : pandas.Series
        Rank IC of each session, NaN where a session has too few names.
    mean_ic : float
        Mean of the daily ICs.
    t_stat : float
        Newey-West t-statistic of the mean IC. Compare it with a `NullDistribution` rather
        than with a normal table, which is too generous to slow signals.
    quantile_returns : pandas.Series
        Mean forward return of each quantile, from 1 (lowest signal) up.
    turnover : float
        Mean change of the top quantile's equal weights over the horizon, from 0 (same names)
        to 2 (all new names).
    names : float
        Mean number of ranked names in a session.
    horizon : int
        Sessions in each forward return.
    lags : int
        Lags in the Newey-West variance.
    """

    ic: pd.Series
    mean_ic: float
    t_stat: float
    quantile_returns: pd.Series
    turnover: float
    names: float
    horizon: int
    lags: int

    def __str__(self) -> str:
        """Return the report as a short table."""
        spread = self.quantile_returns.iloc[-1] - self.quantile_returns.iloc[0]
        rows = (
            ("Sessions with an IC", f"{self.ic.count():,}"),
            ("Names per session", f"{self.names:,.1f}"),
            ("Mean rank IC", f"{self.mean_ic:+.4f}"),
            (f"t-statistic ({self.lags} lags)", f"{self.t_stat:+.2f}"),
            ("Top minus bottom quantile", f"{spread:+.3%}"),
            ("Top quantile turnover", f"{self.turnover:.2f}"),
        )
        title = f"Signal test, {self.horizon}-session returns"
        return "\n".join([title, *(f"  {label:<28}{value:>10}" for label, value in rows)])


def evaluate(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    horizon: int,
    delay: int = 1,
    universe: pd.DataFrame | None = None,
    quantiles: int = 5,
    min_names: int = 20,
    lags: int | None = None,
) -> SignalReport:
    """Test how well a signal ranks the returns that follow it.

    Parameters
    ----------
    signal : pandas.DataFrame
        Score of each name at the close of each session. Higher means a higher expected
        return. NaN means no opinion.
    returns : pandas.DataFrame
        Simple return of each name in each session, with the labels of ``signal``.
    horizon : int
        Sessions in each forward return.
    delay : int, default 1
        Sessions between the signal and the trade. With 1, a signal from today's close trades
        at tomorrow's close. With 0, it trades at the close that produced it.
    universe : pandas.DataFrame, optional
        Boolean table of the names that count in each session. Every name counts by default.
    quantiles : int, default 5
        Number of groups that the names are sorted into.
    min_names : int, default 20
        Fewest names that give a session an IC.
    lags : int, optional
        Lags in the Newey-West variance, ``2 * horizon`` by default.

    Returns
    -------
    SignalReport
        ICs, t-statistic, quantile returns and turnover.

    See Also
    --------
    null_distribution : What random signals earn in the same test.

    Examples
    --------
    >>> import dartboard
    >>> noise = dartboard.persistent_noise(range(500), range(50), persistence=0, seed=1)
    >>> returns = 0.01 * (noise - 0.5)
    >>> tomorrow = returns.shift(-1)  # a signal that cheats
    >>> dartboard.evaluate(tomorrow, returns, horizon=1, delay=0).mean_ic
    1.0
    """
    require_same_labels(signal=signal, returns=returns)
    require_at_least(2, quantiles=quantiles)
    lags = 2 * horizon if lags is None else lags
    scores, mask = cells(signal), usable(universe, returns)
    forward = _forward(returns, horizon=horizon, delay=delay)
    ic = _rank_ic(scores, forward, mask, min_names=min_names)
    means, names, turnover = _core.quantiles(
        scores, forward, mask, quantiles=quantiles, horizon=horizon
    )
    known = ic[~np.isnan(ic)]
    return SignalReport(
        ic=pd.Series(ic, index=signal.index, name="ic"),
        mean_ic=float(known.mean()) if len(known) else float("nan"),
        t_stat=_core.newey_west_t(known, lags),
        quantile_returns=pd.Series(
            means, index=pd.RangeIndex(1, quantiles + 1, name="quantile"), name="return"
        ),
        turnover=turnover,
        names=names,
        horizon=horizon,
        lags=lags,
    )


def forward_returns(returns: pd.DataFrame, *, horizon: int, delay: int = 1) -> pd.DataFrame:
    """Compound each name's returns over the sessions after a trade.

    Parameters
    ----------
    returns : pandas.DataFrame
        Simple return of each name in each session.
    horizon : int
        Sessions in each forward return.
    delay : int, default 1
        Sessions between the signal and the trade.

    Returns
    -------
    pandas.DataFrame
        In row ``t``, the compound return of rows ``t + delay + 1`` to ``t + delay + horizon``.
        NaN where one of those returns is missing or infinite, or the table ends first. A
        return of -1, a total loss, gives -1 and is not treated as missing.

    Examples
    --------
    >>> import pandas as pd
    >>> returns = pd.DataFrame({"A": [0.0, 0.0, 0.5, 1.0]})
    >>> forward_returns(returns, horizon=2, delay=1)["A"].round(6).tolist()
    [2.0, nan, nan, nan]
    """
    found = _forward(returns, horizon=horizon, delay=delay)
    return pd.DataFrame(found, index=returns.index, columns=returns.columns, copy=False)


def rank(
    values: pd.DataFrame, *, universe: pd.DataFrame | None = None, pct: bool = False
) -> pd.DataFrame:
    """Rank the names within each session.

    The result equals ``values.where(universe).rank(axis=1, pct=pct)``.

    Parameters
    ----------
    values : pandas.DataFrame
        Values to rank. NaN takes no rank.
    universe : pandas.DataFrame, optional
        Boolean table of the names that count in each session.
    pct : bool, default False
        Divide each rank by the number of ranked names in its session.

    Returns
    -------
    pandas.DataFrame
        Average ranks from 1, or percentile ranks up to 1.

    Examples
    --------
    >>> import pandas as pd
    >>> rank(pd.DataFrame([[0.3, 0.1, 0.3]])).iloc[0].tolist()
    [2.5, 1.0, 2.5]
    """
    found = _core.ranks(cells(values), usable(universe, values), pct=pct)
    return pd.DataFrame(found, index=values.index, columns=values.columns, copy=False)


def rank_ic(
    signal: pd.DataFrame,
    forward: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    min_names: int = 20,
) -> pd.Series:
    """Correlate the ranks of a signal and of the returns that follow, session by session.

    Parameters
    ----------
    signal : pandas.DataFrame
        Score of each name in each session.
    forward : pandas.DataFrame
        Forward returns with the labels of ``signal``, for example from `forward_returns`.
    universe : pandas.DataFrame, optional
        Boolean table of the names that count in each session.
    min_names : int, default 20
        Fewest names that give a session an IC.

    Returns
    -------
    pandas.Series
        Spearman correlation of each session, NaN where a session has too few names.
    """
    require_same_labels(signal=signal, forward=forward)
    found = _rank_ic(cells(signal), cells(forward), usable(universe, signal), min_names=min_names)
    return pd.Series(found, index=signal.index, name="ic")


def newey_west_t(values: npt.ArrayLike, *, lags: int) -> float:
    """Return the t-statistic of a mean with a Newey-West (Bartlett) variance.

    Parameters
    ----------
    values : array_like
        One value per session, oldest first. NaNs are dropped.
    lags : int
        Number of autocovariances in the variance. For the ICs of overlapping forward
        returns, use at least the horizon.

    Returns
    -------
    float
        The t-statistic, or NaN with fewer than two values.

    Examples
    --------
    >>> round(newey_west_t([0.01, 0.03, 0.02, 0.04], lags=0), 3)
    4.472
    """
    require_at_least(0, lags=lags)
    series = np.asarray(values, dtype=np.float64)
    return _core.newey_west_t(series[~np.isnan(series)], lags)


def _forward(returns: pd.DataFrame, *, horizon: int, delay: int) -> npt.NDArray[np.float64]:
    require_at_least(1, horizon=horizon)
    require_at_least(0, delay=delay)
    return _core.forward_returns(cells(returns), delay=delay, horizon=horizon)


def _rank_ic(
    signal: npt.NDArray[np.float64],
    forward: npt.NDArray[np.float64],
    mask: npt.NDArray[np.bool_],
    *,
    min_names: int,
) -> npt.NDArray[np.float64]:
    # A correlation needs two points.
    require_at_least(2, min_names=min_names)
    return _core.rank_ic(signal, forward, mask, min_names=min_names)
