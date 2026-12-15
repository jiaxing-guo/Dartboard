"""Test whether alpha factors predict returns better than random factors do."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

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
from dartboard.random_factors import NullDistribution, RandomFactorTests


@dataclass(frozen=True, slots=True, eq=False)
class FactorReport:
    """Result of `evaluate_factor`.

    Attributes
    ----------
    mean_ic : float
        Mean rank information coefficient (IC) over the dates.
    t_statistic : float
        Newey-West t-statistic of the mean IC. It is too generous on its own, most of all for
        slow factors; judge the factor by the two values below.
    calibrated_t_statistic : float
        The t-statistic, corrected with random factors so that it reads like a standard normal
        value: beyond 1.96 for 5% of random factors.
    p_value : float
        Share of random factors with a t-statistic at least as far from zero.
    mean_return_by_quantile : pandas.Series
        Mean forward return of each factor quantile, from 1 (lowest factor) up.
    top_quantile_turnover : float
        Turnover of the top quantile over one holding period, from 0 (same assets) to 2 (all
        new assets).
    average_asset_count : float
        Mean number of ranked assets on a date.
    ic_by_date : pandas.Series
        Rank IC of each date, NaN where a date has too few assets.
    holding_period : int
        Number of dates that a position is held.
    newey_west_lags : int
        Number of lags in the Newey-West variance.
    null_distribution : NullDistribution
        The t-statistics of the random factors.
    """

    mean_ic: float
    t_statistic: float
    calibrated_t_statistic: float
    p_value: float
    mean_return_by_quantile: pd.Series
    top_quantile_turnover: float
    average_asset_count: float
    ic_by_date: pd.Series
    holding_period: int
    newey_west_lags: int
    null_distribution: NullDistribution

    @property
    def quantile_spread(self) -> float:
        """Mean forward return of the top quantile minus that of the bottom one."""
        returns = self.mean_return_by_quantile
        return float(returns.iloc[-1] - returns.iloc[0])

    def __str__(self) -> str:
        """Return the report as a short table."""
        rows = (
            ("Dates with an IC", f"{self.ic_by_date.count():,}"),
            ("Assets per date", f"{self.average_asset_count:,.1f}"),
            ("Mean rank IC", f"{self.mean_ic:+.4f}"),
            ("Newey-West t-statistic", f"{self.t_statistic:+.2f}"),
            ("Calibrated t-statistic", f"{self.calibrated_t_statistic:+.2f}"),
            ("p-value", f"{self.p_value:.3f}"),
            ("Top minus bottom quantile", f"{self.quantile_spread:+.3%}"),
            ("Top quantile turnover", f"{self.top_quantile_turnover:.2f}"),
        )
        title = f"Factor test, holding period of {self.holding_period}"
        return "\n".join([title, *(f"  {label:<27}{value:>9}" for label, value in rows)])


def evaluate_factor(
    factor: Panel,
    returns: Panel,
    *,
    holding_period: int,
    trading_delay: int = 1,
    universe: Panel | None = None,
    groups: Panel | None = None,
    num_quantiles: int = 5,
    min_assets: int = 20,
    newey_west_lags: int | None = None,
    num_random_factors: int = 1000,
    random_seed: int = 0,
) -> FactorReport:
    """Test whether a factor predicts returns better than random factors do.

    The random factors take the same test as yours: the same returns, dates, assets and
    settings, and a similar turnover.

    Parameters
    ----------
    factor : pandas.DataFrame or pandas.Series
        Score of each asset at the close of each date, as dates by assets or indexed by date
        and asset. Higher means a higher expected return. NaN means no opinion.
    returns : pandas.DataFrame or pandas.Series
        Simple return of each asset on each date: 0.01 for a gain of 1%. It must cover every
        date and asset of ``factor``.
    holding_period : int
        Number of dates that a position is held.
    trading_delay : int, default 1
        Number of dates between the factor and the trade. With 1, a factor from today's close
        trades at tomorrow's close. With 0, it trades at the close that produced it.
    universe : pandas.DataFrame or pandas.Series, optional
        Whether each asset counts on each date. Every asset counts by default.
    groups : pandas.Series or pandas.DataFrame, optional
        Sector, industry or country of each asset: one label per asset, or one per date and
        asset. Assets are then ranked only against their own group, so the test asks whether
        the factor picks the better assets of each group. Use it for factors that favor whole
        sectors. Assets without a label take no part.
    num_quantiles : int, default 5
        Number of quantiles for the mean returns and the turnover.
    min_assets : int, default 20
        Fewest assets that give a date an IC.
    newey_west_lags : int, optional
        Number of lags in the Newey-West variance, twice the holding period by default.
    num_random_factors : int, default 1000
        Number of random factors. The smallest possible p-value is about one divided by it.
    random_seed : int, default 0
        Seed of the random factors. The same seed always gives the same factors.

    Returns
    -------
    FactorReport
        IC, t-statistics, p-value, returns by quantile and turnover.

    See Also
    --------
    compare_factors : Test several factors and holding periods at once.

    Examples
    --------
    >>> import dartboard
    >>> noise = dartboard.generate_random_factor(range(500), range(50), persistence=0)
    >>> returns = 0.01 * (noise - 0.5)
    >>> perfect_foresight = returns.shift(-1)
    >>> report = dartboard.evaluate_factor(
    ...     perfect_foresight, returns, holding_period=1, trading_delay=0
    ... )
    >>> round(report.mean_ic, 6), round(report.p_value, 3)
    (1.0, 0.001)
    """
    test = _HoldingPeriodTest(
        _Market.read(returns, universe, groups),
        holding_period=holding_period,
        trading_delay=trading_delay,
        num_quantiles=num_quantiles,
        min_assets=min_assets,
        newey_west_lags=newey_west_lags,
        num_random_factors=num_random_factors,
        random_seed=random_seed,
    )
    return test.evaluate(factor, name="factor")


def compare_factors(
    factors: Mapping[str, Panel],
    returns: Panel,
    *,
    holding_periods: Sequence[int],
    trading_delay: int = 1,
    universe: Panel | None = None,
    groups: Panel | None = None,
    num_quantiles: int = 5,
    min_assets: int = 20,
    num_random_factors: int | None = None,
    random_seed: int = 0,
) -> pd.DataFrame:
    """Test several factors and holding periods, and correct for the number of tests.

    Among many useless factors, some look good by luck. The adjusted p-values account for
    that with Holm's method, which holds however the factors are related: if every factor were
    useless, the chance that any adjusted p-value falls below 0.05 would be at most 5%.

    Include every factor that you tried, not only the best ones.

    Parameters
    ----------
    factors : mapping of str to pandas.DataFrame or pandas.Series
        Factors by name, each as in `evaluate_factor`.
    returns : pandas.DataFrame or pandas.Series
        Simple return of each asset on each date.
    holding_periods : sequence of int
        Holding periods to test each factor on.
    trading_delay, universe, groups, num_quantiles, min_assets, random_seed
        As in `evaluate_factor`.
    num_random_factors : int, optional
        Number of random factors for each test. By default 100 for each test that is made, and
        at least 1,000, because more tests need rarer evidence.

    Returns
    -------
    pandas.DataFrame
        One row for each factor and holding period, with the columns ``mean_ic``,
        ``t_statistic``, ``calibrated_t_statistic``, ``p_value``, ``adjusted_p_value``,
        ``quantile_spread`` and ``top_quantile_turnover``.

    Examples
    --------
    >>> import dartboard
    >>> dates, assets = range(500), range(50)
    >>> noise = dartboard.generate_random_factor(dates, assets, persistence=0)
    >>> returns = 0.01 * (noise - 0.5)
    >>> factors = {
    ...     "foresight": returns.shift(-2),
    ...     "luck": dartboard.generate_random_factor(dates, assets, persistence=0.9, random_seed=1),
    ... }
    >>> table = dartboard.compare_factors(factors, returns, holding_periods=[1, 5])
    >>> (table["adjusted_p_value"] < 0.05).tolist()
    [True, True, False, False]
    """
    num_tests = len(factors) * len(holding_periods)
    if num_tests == 0:
        raise ValueError("compare_factors needs at least one factor and one holding period")
    if num_random_factors is None:
        num_random_factors = max(1000, 100 * num_tests)
    elif num_random_factors < 20 * num_tests:
        raise ValueError(
            f"{num_random_factors} random factors cannot show significance for {num_tests} "
            f"tests; use at least {20 * num_tests}"
        )
    market = _Market.read(returns, universe, groups)
    reports: dict[tuple[str, int], FactorReport] = {}
    for holding_period in holding_periods:
        test = _HoldingPeriodTest(
            market,
            holding_period=holding_period,
            trading_delay=trading_delay,
            num_quantiles=num_quantiles,
            min_assets=min_assets,
            newey_west_lags=None,
            num_random_factors=num_random_factors,
            random_seed=random_seed,
        )
        for name, factor in factors.items():
            reports[name, holding_period] = test.evaluate(factor, name=f"factor {name!r}")
    rows = [(name, holding_period) for name in factors for holding_period in holding_periods]
    ordered = [reports[row] for row in rows]
    p_values = np.array([report.p_value for report in ordered])
    return pd.DataFrame(
        {
            "mean_ic": [report.mean_ic for report in ordered],
            "t_statistic": [report.t_statistic for report in ordered],
            "calibrated_t_statistic": [report.calibrated_t_statistic for report in ordered],
            "p_value": p_values,
            "adjusted_p_value": _adjust_for_multiple_tests(p_values),
            "quantile_spread": [report.quantile_spread for report in ordered],
            "top_quantile_turnover": [report.top_quantile_turnover for report in ordered],
        },
        index=pd.MultiIndex.from_tuples(rows, names=["factor", "holding_period"]),
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Market:
    """Returns with the assets that count on each date, ready for the kernels."""

    returns: pd.DataFrame
    universe: npt.NDArray[np.bool_]
    groups: npt.NDArray[np.uint32] | None

    @classmethod
    def read(cls, returns: Panel, universe: Panel | None, groups: Panel | None) -> "_Market":
        """Check and convert the inputs of a test."""
        returns = read_returns(returns)
        group_numbers, has_group = read_groups(groups, returns)
        return cls(returns, read_universe(universe, returns) & has_group, group_numbers)


class _HoldingPeriodTest:
    """The test of one holding period, for any number of factors."""

    def __init__(
        self,
        market: _Market,
        *,
        holding_period: int,
        trading_delay: int,
        num_quantiles: int,
        min_assets: int,
        newey_west_lags: int | None,
        num_random_factors: int,
        random_seed: int,
    ) -> None:
        require_at_least(1, holding_period=holding_period, num_random_factors=num_random_factors)
        require_at_least(0, trading_delay=trading_delay)
        # A correlation needs two points, and a spread two quantiles.
        require_at_least(2, num_quantiles=num_quantiles, min_assets=min_assets)
        if newey_west_lags is None:
            newey_west_lags = 2 * holding_period
        require_at_least(0, newey_west_lags=newey_west_lags)
        self._market = market
        self._holding_period = holding_period
        self._num_quantiles = num_quantiles
        self._min_assets = min_assets
        self._newey_west_lags = newey_west_lags
        self._forward_returns = _core.compute_forward_returns(
            to_float_array(market.returns),
            trading_delay=trading_delay,
            holding_period=holding_period,
        )
        self._random_factor_tests = RandomFactorTests(
            self._forward_returns,
            market.groups,
            holding_period=holding_period,
            num_quantiles=num_quantiles,
            min_assets=min_assets,
            newey_west_lags=newey_west_lags,
            num_random_factors=num_random_factors,
            random_seed=random_seed,
        )

    def evaluate(self, factor: Panel, *, name: str) -> FactorReport:
        """Test one factor. ``name`` stands for it in error messages."""
        market = self._market
        scores = to_float_array(align_to_returns(factor, market.returns, name=name))
        # Random factors must rank the same assets, so those without a score leave both tests.
        universe = market.universe & ~np.isnan(scores)
        ic = _core.compute_rank_ic(
            scores, self._forward_returns, universe, market.groups, min_assets=self._min_assets
        )
        known_ic = ic[~np.isnan(ic)]
        if len(known_ic) < 2:
            assets_per_date = (universe & ~np.isnan(self._forward_returns)).sum(axis=1)
            raise ValueError(
                f"{name} has {len(known_ic)} dates with an IC, and the test needs at least 2. "
                f"A date needs {self._min_assets} assets with a score and a forward return; "
                f"the most on any date is {assets_per_date.max(initial=0)}"
            )
        mean_returns, average_asset_count, turnover = _core.summarize_quantiles(
            scores,
            self._forward_returns,
            universe,
            market.groups,
            num_quantiles=self._num_quantiles,
            holding_period=self._holding_period,
        )
        if np.isnan(turnover):
            raise ValueError(
                f"{name} has no scores on two dates one holding period apart, so its turnover "
                "is unknown. If it is updated less often, carry its scores forward: "
                "factor.reindex(returns.index).ffill()"
            )
        t_statistic = _core.newey_west_t_statistic(known_ic, self._newey_west_lags)
        null_distribution = self._random_factor_tests.matching(universe, turnover)
        return FactorReport(
            mean_ic=float(known_ic.mean()),
            t_statistic=t_statistic,
            calibrated_t_statistic=null_distribution.calibrate(t_statistic),
            p_value=null_distribution.p_value(t_statistic),
            mean_return_by_quantile=pd.Series(
                mean_returns,
                index=pd.RangeIndex(1, self._num_quantiles + 1, name="quantile"),
                name="mean_return",
            ),
            top_quantile_turnover=turnover,
            average_asset_count=average_asset_count,
            ic_by_date=pd.Series(ic, index=market.returns.index, name="ic"),
            holding_period=self._holding_period,
            newey_west_lags=self._newey_west_lags,
            null_distribution=null_distribution,
        )


def _adjust_for_multiple_tests(p_values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return p-values adjusted for the number of tests with Holm's method."""
    smallest_first = np.argsort(p_values)
    tests_left = np.arange(len(p_values), 0, -1)
    adjusted = np.empty_like(p_values)
    adjusted[smallest_first] = np.maximum.accumulate(p_values[smallest_first] * tests_left)
    return np.minimum(adjusted, 1)
