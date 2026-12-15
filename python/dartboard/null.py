"""Measure what random signals earn, and judge a t-statistic against it.

The t-statistic of a mean IC does not follow the normal distribution that its name suggests.
Overlapping returns, a noisy variance estimate and slow-moving markets all widen it, most for
signals that change slowly. Instead of correcting for each cause, this module runs the same
test on signals that hold no information and counts how often they do as well.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pandas as pd

from dartboard import _core
from dartboard._frames import require_at_least, usable
from dartboard.signals import _forward

_NORMAL = NormalDist()
_HALVINGS = 12  # Steps of the persistence search: a resolution of 1 in 4,096.


@dataclass(frozen=True, slots=True, eq=False)
class NullDistribution:
    """The t-statistics of random signals, from `null_distribution`.

    Attributes
    ----------
    t_stats : numpy.ndarray
        One Newey-West t-statistic per random signal.
    persistence : float
        Probability that a random signal's name keeps its score from one session to the next.
    turnover : float
        Top quantile turnover that the random signals have at this persistence.
    horizon : int
        Sessions in each forward return.
    """

    t_stats: npt.NDArray[np.float64]
    persistence: float
    turnover: float
    horizon: int

    @property
    def spread(self) -> float:
        """Standard deviation of the t-statistics: 1 if the plain t-statistic were right."""
        return float(self.t_stats.std())

    def p_value(self, t_stat: float) -> float:
        """Return the two-sided p-value of a t-statistic.

        It is the share of random signals with a t-statistic at least as far from zero. The
        tested signal counts as one of them, so the p-value is never 0: with 999 draws it is
        at least 0.001.

        Parameters
        ----------
        t_stat : float
            Newey-West t-statistic from a test with the same settings.

        Returns
        -------
        float
            The p-value, or NaN if ``t_stat`` is NaN.
        """
        if math.isnan(t_stat):
            return math.nan
        # A random signal and its negative are equally likely, so both tails count together.
        beyond = np.count_nonzero(np.abs(self.t_stats) >= abs(t_stat))
        return float(beyond + 1) / (len(self.t_stats) + 1)

    def calibrate(self, t_stat: float) -> float:
        """Return the standard normal value that is as rare as a t-statistic is here.

        The result reads like an ordinary t-statistic: beyond 1.96 in 5% of random signals.
        More draws are needed to confirm rarer values: 1,000 draws give at most 3.29.

        Parameters
        ----------
        t_stat : float
            Newey-West t-statistic from a test with the same settings.

        Returns
        -------
        float
            The calibrated t-statistic with the sign of ``t_stat``, or NaN if it is NaN.
        """
        p_value = self.p_value(t_stat)
        if math.isnan(p_value):
            return math.nan
        return math.copysign(_NORMAL.inv_cdf(1 - p_value / 2), t_stat)


def null_distribution(
    returns: pd.DataFrame,
    *,
    horizon: int,
    turnover: float,
    delay: int = 1,
    universe: pd.DataFrame | None = None,
    quantiles: int = 5,
    min_names: int = 20,
    lags: int | None = None,
    draws: int = 1000,
    seed: int = 0,
) -> NullDistribution:
    """Test random signals that change as fast as a real one.

    Use the settings of the `evaluate` call that the result is for. One distribution serves
    every signal with the same settings, universe and a similar turnover.

    Parameters
    ----------
    returns : pandas.DataFrame
        Simple return of each name in each session.
    horizon : int
        Sessions in each forward return.
    turnover : float
        Turnover of the real signal, `SignalReport.turnover`. The random signals get the
        persistence that comes closest to it.
    delay : int, default 1
        Sessions between the signal and the trade.
    universe : pandas.DataFrame, optional
        Boolean table of the names that count in each session. If the real signal has missing
        scores, pass ``signal.notna()`` (and your universe) so that both rank the same names.
    quantiles : int, default 5
        Number of groups behind ``turnover``.
    min_names : int, default 20
        Fewest names that give a session an IC.
    lags : int, optional
        Lags in the Newey-West variance, ``2 * horizon`` by default.
    draws : int, default 1000
        Number of random signals.
    seed : int, default 0
        Seed of the random signals. The same seed always draws the same signals.

    Returns
    -------
    NullDistribution
        The random signals' t-statistics.

    Examples
    --------
    >>> import dartboard
    >>> noise = dartboard.persistent_noise(range(500), range(50), persistence=0, seed=1)
    >>> returns = 0.01 * (noise - 0.5)
    >>> null = dartboard.null_distribution(returns, horizon=5, turnover=0.4, draws=999)
    >>> null.p_value(1e9)
    0.001
    """
    require_at_least(1, draws=draws)
    require_at_least(2, min_names=min_names, quantiles=quantiles)
    if not turnover >= 0:
        raise ValueError(f"turnover must be at least 0, not {turnover}")
    lags = 2 * horizon if lags is None else lags
    mask = usable(universe, returns)
    forward = _forward(returns, horizon=horizon, delay=delay)
    persistence, matched = _match_turnover(
        turnover, mask, quantiles=quantiles, horizon=horizon, seed=seed
    )
    t_stats = _core.null_t_stats(
        forward,
        mask,
        persistence=persistence,
        min_names=min_names,
        lags=lags,
        draws=draws,
        seed=seed,
    )
    if np.isnan(t_stats).any():
        raise ValueError(
            "the returns give fewer than two sessions with an IC; "
            "use more sessions, a shorter horizon or a lower min_names"
        )
    return NullDistribution(t_stats, persistence, matched, horizon)


def persistent_noise(
    index: pd.Index | range,
    columns: pd.Index | range,
    *,
    persistence: float,
    seed: int = 0,
    draw: int = 0,
) -> pd.DataFrame:
    """Return one random signal, for example to check a research pipeline of your own.

    Parameters
    ----------
    index : pandas.Index or range
        Sessions.
    columns : pandas.Index or range
        Names.
    persistence : float
        Probability that a name keeps its score from one session to the next.
    seed : int, default 0
        Seed of the random signals.
    draw : int, default 0
        Which random signal of the seed to return. `null_distribution` tests draws 0, 1, 2, ...

    Returns
    -------
    pandas.DataFrame
        Scores from 0 to 1.

    Examples
    --------
    >>> scores = persistent_noise(range(250), ["A", "B"], persistence=1.0)
    >>> scores.nunique().tolist()
    [1, 1]
    """
    if not 0 <= persistence <= 1:
        raise ValueError(f"persistence must be from 0 to 1, not {persistence}")
    shape = (len(index), len(columns))
    scores = _core.persistent_noise(shape, persistence=persistence, seed=seed, draw=draw)
    return pd.DataFrame(scores, index=index, columns=columns, copy=False)


def _match_turnover(
    target: float, mask: npt.NDArray[np.bool_], *, quantiles: int, horizon: int, seed: int
) -> tuple[float, float]:
    """Return the persistence whose turnover is nearest to ``target``, and that turnover.

    Turnover falls as persistence rises, so halving the interval finds it. The search runs on
    the probability of keeping a score over the whole horizon, which spreads evenly, and
    measures turnover because names that enter or leave the universe add to it.
    """

    def measured(persistence: float) -> float:
        noise = _core.persistent_noise(mask.shape, persistence=persistence, seed=seed, draw=0)
        return _core.turnover(noise, mask, quantiles=quantiles, horizon=horizon)

    low, high = 0.0, 1.0
    for _ in range(_HALVINGS):
        middle = (low + high) / 2
        if measured(middle ** (1 / horizon)) > target:
            low = middle
        else:
            high = middle
    # The ends are exact answers for targets that no interior persistence reaches.
    ends = (low ** (1 / horizon), high ** (1 / horizon))
    return min(
        ((persistence, measured(persistence)) for persistence in ends),
        key=lambda found: abs(found[1] - target),
    )
