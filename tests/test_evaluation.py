import numpy as np
import pandas as pd
import pytest
from conftest import Market, noise_returns

import dartboard


def test_report_agrees_with_the_steps_of_the_test(market: Market) -> None:
    factor, returns, universe, _ = market
    report = dartboard.evaluate_factor(factor, returns, holding_period=5, universe=universe)
    forward_returns = dartboard.compute_forward_returns(returns, holding_period=5)
    ic = dartboard.compute_rank_ic(factor, forward_returns, universe=universe)
    pd.testing.assert_series_equal(report.ic_by_date, ic)
    assert report.mean_ic == pytest.approx(ic.mean())
    assert report.t_statistic == dartboard.newey_west_t_statistic(ic, lags=10)
    null = report.null_distribution
    assert report.p_value == null.p_value(report.t_statistic)
    assert report.calibrated_t_statistic == null.calibrate(report.t_statistic)
    assert len(null.t_statistics) == 1000
    ranked_assets = (universe & factor.notna()).sum(axis=1)
    assert report.average_asset_count == pytest.approx(ranked_assets.mean())


@pytest.mark.parametrize("with_sectors", [False, True])
def test_quantile_returns_and_turnover_equal_pandas(market: Market, with_sectors: bool) -> None:
    factor, returns, universe, sectors = market
    groups = sectors if with_sectors else pd.Series("all", sectors.index)
    report = dartboard.evaluate_factor(
        factor, returns, holding_period=5, universe=universe, groups=groups
    )
    by_group = factor.where(universe).T.groupby(groups)
    quantile = np.ceil(5 * (by_group.rank() - 0.5) / by_group.transform("count")).T
    forward_returns = dartboard.compute_forward_returns(returns, holding_period=5)
    for number, mean_return in report.mean_return_by_quantile.items():
        expected = forward_returns.where(quantile == number).mean(axis=1).mean()
        assert mean_return == pytest.approx(expected, rel=1e-12)
    in_top_quantile = quantile == 5
    weights = in_top_quantile.div(in_top_quantile.sum(axis=1), axis=0)
    turnover = weights.diff(5).abs().sum(axis=1).iloc[5:].mean()
    assert report.top_quantile_turnover == pytest.approx(turnover, rel=1e-12)


def test_useless_factors_pass_as_often_as_promised() -> None:
    """Random factors must pass the calibrated 5% test about 5% of the time."""
    passed_newey_west: list[bool] = []
    passed_calibrated: list[bool] = []
    for market_number in range(8):
        returns = noise_returns(market_number)
        for factor_number in range(100):
            factor = dartboard.generate_random_factor(
                returns.index,
                returns.columns,
                persistence=0.99,
                random_seed=1000 + market_number,
                factor_number=factor_number,
            )
            report = dartboard.evaluate_factor(
                factor, returns, holding_period=21, num_random_factors=400
            )
            passed_newey_west.append(abs(report.t_statistic) > 1.96)
            passed_calibrated.append(report.p_value <= 0.05)
    assert np.mean(passed_newey_west) > 0.08
    assert np.mean(passed_calibrated) == pytest.approx(0.05, abs=0.025)


def test_groups_remove_the_returns_of_whole_sectors() -> None:
    """A factor that only knows the best sector has skill without groups and none within."""
    random = np.random.default_rng(0)
    sectors = pd.Series(np.arange(60) % 6)
    sector_returns = random.normal(0, 0.02, (400, 6))
    returns = noise_returns(1) + sector_returns[:, sectors]
    tomorrow = pd.DataFrame(sector_returns[:, sectors]).shift(-1)
    # A little noise, so that assets of one sector do not tie.
    factor = tomorrow + random.normal(0, 1e-6, returns.shape)
    settings = {"holding_period": 1, "trading_delay": 0}
    across = dartboard.evaluate_factor(factor, returns, **settings)  # type: ignore[arg-type]
    within = dartboard.evaluate_factor(factor, returns, groups=sectors, **settings)  # type: ignore[arg-type]
    assert across.mean_ic > 0.4 and across.p_value < 0.01
    assert abs(within.mean_ic) < 0.02 and within.p_value > 0.05


def test_too_few_assets_are_refused(market: Market) -> None:
    factor, returns = market.factor.iloc[:, :10], market.returns.iloc[:, :10]
    with pytest.raises(ValueError, match=r"0 dates with an IC.*needs 20 assets.*any date is 10"):
        dartboard.evaluate_factor(factor, returns, holding_period=5)
    dartboard.evaluate_factor(factor, returns, holding_period=5, min_assets=5)


def test_a_factor_with_gaps_is_refused_until_it_is_filled(market: Market) -> None:
    every_seventh_date = market.factor.iloc[::7]
    with pytest.raises(ValueError, match="carry its scores forward"):
        dartboard.evaluate_factor(every_seventh_date, market.returns, holding_period=5)
    filled = every_seventh_date.reindex(market.returns.index).ffill()
    dartboard.evaluate_factor(filled, market.returns, holding_period=5, num_random_factors=10)


@pytest.mark.parametrize(
    ("setting", "value"),
    [("holding_period", 0), ("trading_delay", -1), ("num_quantiles", 1), ("min_assets", 1)],
)
def test_settings_out_of_range_are_refused(market: Market, setting: str, value: int) -> None:
    settings = {"holding_period": 5, setting: value}
    with pytest.raises(ValueError, match=f"{setting} must be at least"):
        dartboard.evaluate_factor(market.factor, market.returns, **settings)  # type: ignore[arg-type]


def test_report_prints_its_numbers(market: Market) -> None:
    report = dartboard.evaluate_factor(market.factor, market.returns, holding_period=5)
    text = str(report)
    assert "holding period of 5" in text
    assert f"{report.p_value:.3f}" in text


def test_compare_factors_agrees_with_evaluate_factor(market: Market) -> None:
    factors = {"first": market.factor, "second": -market.factor.shift(1)}
    table = dartboard.compare_factors(
        factors,
        market.returns,
        holding_periods=[1, 5],
        universe=market.universe,
        groups=market.sectors,
        num_random_factors=200,
    )
    assert table.index.tolist() == [("first", 1), ("first", 5), ("second", 1), ("second", 5)]
    for name, holding_period in table.index.tolist():
        row = table.loc[(name, holding_period)]
        report = dartboard.evaluate_factor(
            factors[name],
            market.returns,
            holding_period=holding_period,
            universe=market.universe,
            groups=market.sectors,
            num_random_factors=200,
        )
        for column in table.columns.drop("adjusted_p_value"):
            assert row[column] == getattr(report, column)


def test_adjusted_p_values_follow_holm(market: Market, monkeypatch: pytest.MonkeyPatch) -> None:
    p_values = iter([0.01, 0.04, 0.03, 0.005])
    monkeypatch.setattr(dartboard.NullDistribution, "p_value", lambda *_: next(p_values))
    monkeypatch.setattr(dartboard.NullDistribution, "calibrate", lambda *_: 0.0)
    factors = {name: market.factor for name in "abcd"}
    table = dartboard.compare_factors(factors, market.returns, holding_periods=[5])
    # Sorted: 0.005 * 4, 0.01 * 3, 0.03 * 2, and 0.04 * 1 raised to the value before it.
    assert table["adjusted_p_value"].tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_many_useless_factors_rarely_show_a_winner() -> None:
    """With ten useless factors, the best often passes 5% alone but rarely once adjusted."""
    best_alone: list[bool] = []
    best_adjusted: list[bool] = []
    for market_number in range(40):
        returns = noise_returns(market_number, num_dates=250, num_assets=40)
        factors = {
            f"factor {number}": dartboard.generate_random_factor(
                returns.index,
                returns.columns,
                persistence=0.9,
                random_seed=500 + market_number,
                factor_number=number,
            )
            for number in range(10)
        }
        table = dartboard.compare_factors(factors, returns, holding_periods=[5])
        best_alone.append(table["p_value"].min() <= 0.05)
        best_adjusted.append(table["adjusted_p_value"].min() <= 0.05)
    assert np.mean(best_alone) > 0.25
    assert np.mean(best_adjusted) <= 0.125


def test_compare_factors_needs_enough_random_factors(market: Market) -> None:
    factors = {"first": market.factor, "second": market.factor}
    with pytest.raises(ValueError, match="use at least 80"):
        dartboard.compare_factors(
            factors, market.returns, holding_periods=[1, 5], num_random_factors=50
        )
    with pytest.raises(ValueError, match="at least one factor"):
        dartboard.compare_factors({}, market.returns, holding_periods=[1])
