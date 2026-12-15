import numpy as np
import pandas as pd
import pytest
from conftest import Market
from scipy import stats

import dartboard


@pytest.mark.parametrize("as_percentile", [False, True])
def test_ranks_equal_pandas(market: Market, as_percentile: bool) -> None:
    ranks = dartboard.rank_assets(
        market.factor, universe=market.universe, as_percentile=as_percentile
    )
    expected = market.factor.where(market.universe).rank(axis=1, pct=as_percentile)
    pd.testing.assert_frame_equal(ranks, expected, check_exact=True)


def test_rank_ic_equals_scipy(market: Market) -> None:
    forward_returns = dartboard.compute_forward_returns(market.returns, holding_period=3)
    ic = dartboard.compute_rank_ic(market.factor, forward_returns, universe=market.universe)
    is_known = market.universe & market.factor.notna() & forward_returns.notna()
    expected: list[float] = [
        stats.spearmanr(scores[known], outcomes[known]).statistic if known.sum() >= 20 else np.nan
        for scores, outcomes, known in zip(
            market.factor.to_numpy(), forward_returns.to_numpy(), is_known.to_numpy(), strict=True
        )
    ]
    np.testing.assert_allclose(ic, expected, atol=1e-13)
    # One thin date, and the last ones without a full holding period.
    assert ic.isna().sum() == 5


def test_rank_ic_within_groups_pools_the_ranks_of_each_group(market: Market) -> None:
    forward_returns = dartboard.compute_forward_returns(market.returns, holding_period=3)
    ic = dartboard.compute_rank_ic(
        market.factor, forward_returns, universe=market.universe, groups=market.sectors
    )
    is_known = market.universe & market.factor.notna() & forward_returns.notna()

    def centered_group_ranks(panel: pd.DataFrame) -> pd.DataFrame:
        by_sector = panel.where(is_known).T.groupby(market.sectors)
        size = by_sector.transform("count")
        return ((by_sector.rank() - (size + 1) / 2) / size).T

    scores, outcomes = centered_group_ranks(market.factor), centered_group_ranks(forward_returns)
    covariance = (scores * outcomes).sum(axis=1)
    expected = covariance / ((scores**2).sum(axis=1) * (outcomes**2).sum(axis=1)) ** 0.5
    has_ic = ic.notna()
    np.testing.assert_allclose(ic[has_ic], expected[has_ic], atol=1e-13)
    assert has_ic.sum() > 100


@pytest.mark.parametrize(("holding_period", "trading_delay"), [(1, 0), (1, 1), (5, 2)])
def test_forward_returns_equal_a_pandas_product(
    market: Market, holding_period: int, trading_delay: int
) -> None:
    forward_returns = dartboard.compute_forward_returns(
        market.returns, holding_period=holding_period, trading_delay=trading_delay
    )
    growth = (1 + market.returns).rolling(holding_period).apply(np.prod, raw=True)
    expected = growth.shift(-holding_period - trading_delay) - 1
    pd.testing.assert_frame_equal(forward_returns, expected, atol=1e-13)


def test_newey_west_t_statistic_equals_its_definition() -> None:
    values = np.random.default_rng(0).normal(0.1, 1, 200)
    lags, n = 6, len(values)
    deviations = values - values.mean()
    variance = deviations @ deviations / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (deviations[lag:] @ deviations[:-lag]) / n
    expected = values.mean() / np.sqrt(variance / n)
    found = dartboard.newey_west_t_statistic([*values, np.nan], lags=lags)
    assert found == pytest.approx(expected, rel=1e-12)
