"""Measure what random factors earn, and judge a t-statistic against it.

The t-statistic of a mean IC does not follow the normal distribution that its name suggests.
Overlapping returns, a noisy variance estimate and trending markets all widen it, most for
factors that change slowly. Instead of correcting for each cause, this module runs the same
test on factors that hold no information and counts how often they do as well.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pandas as pd

from dartboard import _core

_STANDARD_NORMAL = NormalDist()

# Speeds that random factors come in: the chance that an asset draws a new score within one
# holding period. Neighbors differ by a factor of the square root of 2, so every real factor
# has a close match, and factors of similar speed share one null distribution.
_REDRAW_CHANCES = (0.0, *(2 ** (-step / 2) for step in range(14, -1, -1)))


@dataclass(frozen=True, slots=True, eq=False)
class NullDistribution:
    """The t-statistics that random factors earn in the same test as a real factor.

    Attributes
    ----------
    t_statistics : numpy.ndarray
        One Newey-West t-statistic for each random factor.
    persistence : float
        Probability that an asset keeps its random score from one date to the next.
    top_quantile_turnover : float
        Turnover of the random factors, the closest match to that of the real factor.
    """

    t_statistics: npt.NDArray[np.float64]
    persistence: float
    top_quantile_turnover: float

    @property
    def standard_deviation(self) -> float:
        """Standard deviation of the t-statistics: 1 if the usual t-test were right."""
        return float(self.t_statistics.std())

    def p_value(self, t_statistic: float) -> float:
        """Return the two-sided p-value of a t-statistic.

        It is the share of random factors with a t-statistic at least as far from zero. The
        tested factor counts as one of them, so the p-value is never 0: with 999 random
        factors it is at least 0.001.

        Parameters
        ----------
        t_statistic : float
            Newey-West t-statistic from the same test.

        Returns
        -------
        float
            The p-value, or NaN if ``t_statistic`` is NaN.
        """
        if math.isnan(t_statistic):
            return math.nan
        # A random factor and its negative are equally likely, so both tails count together.
        at_least_as_far = np.count_nonzero(np.abs(self.t_statistics) >= abs(t_statistic))
        return float(at_least_as_far + 1) / (len(self.t_statistics) + 1)

    def calibrate(self, t_statistic: float) -> float:
        """Return the standard normal value that is as rare as a t-statistic is here.

        The result reads like an ordinary t-statistic: beyond 1.96 for 5% of random factors.
        More random factors are needed to confirm rarer values: 1,000 give at most 3.29.

        Parameters
        ----------
        t_statistic : float
            Newey-West t-statistic from the same test.

        Returns
        -------
        float
            The calibrated t-statistic with the sign of ``t_statistic``, or NaN if it is NaN.
        """
        p_value = self.p_value(t_statistic)
        if math.isnan(p_value):
            return math.nan
        return math.copysign(_STANDARD_NORMAL.inv_cdf(1 - p_value / 2), t_statistic)


def generate_random_factor(
    dates: pd.Index | range,
    assets: pd.Index | range,
    *,
    persistence: float,
    random_seed: int = 0,
    factor_number: int = 0,
) -> pd.DataFrame:
    """Generate a factor that holds no information, for example to check your own backtest.

    Parameters
    ----------
    dates : pandas.Index or range
        Rows of the result.
    assets : pandas.Index or range
        Columns of the result.
    persistence : float
        Probability that an asset keeps its score from one date to the next: 0 for a new
        factor every date, 0.99 for one that lasts about 100 dates.
    random_seed : int, default 0
        Seed of the random scores.
    factor_number : int, default 0
        Which random factor of the seed to return.

    Returns
    -------
    pandas.DataFrame
        Scores from 0 to 1.

    Examples
    --------
    >>> scores = generate_random_factor(range(250), ["AAPL", "MSFT"], persistence=1.0)
    >>> scores.nunique().tolist()
    [1, 1]
    """
    if not 0 <= persistence <= 1:
        raise ValueError(f"persistence must be from 0 to 1, not {persistence}")
    scores = _core.generate_random_factor(
        (len(dates), len(assets)),
        persistence=persistence,
        random_seed=random_seed,
        factor_number=factor_number,
    )
    return pd.DataFrame(scores, index=dates, columns=assets, copy=False)


class RandomFactorTests:
    """Tests of random factors against one set of forward returns.

    Keeps each null distribution, so that factors with the same universe and a similar
    turnover share one.
    """

    def __init__(
        self,
        forward_returns: npt.NDArray[np.float64],
        groups: npt.NDArray[np.uint32] | None,
        *,
        holding_period: int,
        num_quantiles: int,
        min_assets: int,
        newey_west_lags: int,
        num_random_factors: int,
        random_seed: int,
    ) -> None:
        self._forward_returns = forward_returns
        self._groups = groups
        self._holding_period = holding_period
        self._num_quantiles = num_quantiles
        self._min_assets = min_assets
        self._newey_west_lags = newey_west_lags
        self._num_random_factors = num_random_factors
        self._random_seed = random_seed
        self._turnovers: dict[bytes, list[float]] = {}
        self._distributions: dict[tuple[bytes, int], NullDistribution] = {}

    def matching(self, universe: npt.NDArray[np.bool_], turnover: float) -> NullDistribution:
        """Return the null distribution of random factors with the closest turnover."""
        universe_key = universe.tobytes()
        if universe_key not in self._turnovers:
            self._turnovers[universe_key] = [
                self._measure_turnover(universe, chance) for chance in _REDRAW_CHANCES
            ]
        turnovers = self._turnovers[universe_key]
        speed = min(range(len(turnovers)), key=lambda speed: abs(turnovers[speed] - turnover))
        key = (universe_key, speed)
        if key not in self._distributions:
            persistence = self._persistence(_REDRAW_CHANCES[speed])
            t_statistics = _core.test_random_factors(
                self._forward_returns,
                universe,
                self._groups,
                persistence=persistence,
                min_assets=self._min_assets,
                newey_west_lags=self._newey_west_lags,
                num_random_factors=self._num_random_factors,
                random_seed=self._random_seed,
            )
            self._distributions[key] = NullDistribution(t_statistics, persistence, turnovers[speed])
        return self._distributions[key]

    def _persistence(self, redraw_chance: float) -> float:
        """Convert a chance over the holding period to a persistence from date to date."""
        return float((1 - redraw_chance) ** (1 / self._holding_period))

    def _measure_turnover(self, universe: npt.NDArray[np.bool_], redraw_chance: float) -> float:
        # Measured rather than derived, because assets that enter or leave the universe add to
        # the turnover.
        scores = _core.generate_random_factor(
            universe.shape,
            persistence=self._persistence(redraw_chance),
            random_seed=self._random_seed,
            factor_number=0,
        )
        return _core.compute_top_quantile_turnover(
            scores,
            universe,
            self._groups,
            num_quantiles=self._num_quantiles,
            holding_period=self._holding_period,
        )
