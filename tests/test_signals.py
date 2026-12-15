import numpy as np
import pandas as pd
import pytest
from conftest import Panel
from scipy import stats

import dartboard


@pytest.mark.parametrize("pct", [False, True])
def test_rank_equals_pandas(panel: Panel, pct: bool) -> None:
    found = dartboard.rank(panel.signal, universe=panel.universe, pct=pct)
    expected = panel.signal.where(panel.universe).rank(axis=1, pct=pct)
    pd.testing.assert_frame_equal(found, expected, check_exact=True)


def test_rank_ic_equals_scipy(panel: Panel) -> None:
    forward = dartboard.forward_returns(panel.returns, horizon=3)
    found = dartboard.rank_ic(panel.signal, forward, universe=panel.universe, min_names=20)
    known = panel.universe & panel.signal.notna() & forward.notna()
    rows = zip(panel.signal.to_numpy(), forward.to_numpy(), known.to_numpy(), strict=True)
    expected = [
        stats.spearmanr(a[names], b[names]).statistic if names.sum() >= 20 else np.nan
        for a, b, names in rows
    ]
    np.testing.assert_allclose(found, expected, atol=1e-13)
    assert found.isna().sum() == 5  # One thin session and the last delay + horizon ones.


@pytest.mark.parametrize(("horizon", "delay"), [(1, 0), (1, 1), (5, 2)])
def test_forward_returns_equal_a_pandas_product(panel: Panel, horizon: int, delay: int) -> None:
    found = dartboard.forward_returns(panel.returns, horizon=horizon, delay=delay)
    growth = (1 + panel.returns).rolling(horizon).apply(np.prod, raw=True)
    pd.testing.assert_frame_equal(found, growth.shift(-horizon - delay) - 1, atol=1e-13)


def test_newey_west_t_equals_its_definition() -> None:
    values = np.random.default_rng(0).normal(0.1, 1, 200)
    lags, n = 6, len(values)
    centred = values - values.mean()
    variance = sum(
        (1 - abs(lag) / (lags + 1)) * (centred[abs(lag) :] @ centred[: n - abs(lag)]) / n
        for lag in range(-lags, lags + 1)
    )
    expected = values.mean() / np.sqrt(variance / n)
    assert dartboard.newey_west_t([*values, np.nan], lags=lags) == pytest.approx(
        expected, rel=1e-12
    )


def test_evaluate_agrees_with_its_parts(panel: Panel) -> None:
    signal, returns, universe = panel
    report = dartboard.evaluate(signal, returns, horizon=5, universe=universe)
    forward = dartboard.forward_returns(returns, horizon=5)
    ic = dartboard.rank_ic(signal, forward, universe=universe)
    pd.testing.assert_series_equal(report.ic, ic)
    assert report.mean_ic == pytest.approx(ic.mean())
    assert report.t_stat == dartboard.newey_west_t(ic, lags=10)
    assert report.names == pytest.approx((universe & signal.notna()).sum(axis=1).mean())


def test_quantile_returns_and_turnover_equal_pandas(panel: Panel) -> None:
    signal, returns, universe = panel
    report = dartboard.evaluate(signal, returns, horizon=5, universe=universe)
    forward = dartboard.forward_returns(returns, horizon=5)
    quantile = np.ceil(5 * dartboard.rank(signal, universe=universe, pct=True))
    for q, found in report.quantile_returns.items():
        expected = forward.where(quantile == q).mean(axis=1).mean()
        assert found == pytest.approx(expected, rel=1e-12)
    top = quantile == 5
    weights = top.div(top.sum(axis=1), axis=0)
    changes = weights.diff(5).abs().sum(axis=1).iloc[5:]
    assert report.turnover == pytest.approx(changes.mean(), rel=1e-12)


def test_memory_layout_does_not_matter(panel: Panel) -> None:
    def relaid(table: pd.DataFrame) -> pd.DataFrame:
        flipped = "C" if table.to_numpy().flags.f_contiguous else "F"
        cells = np.array(table.to_numpy(), order=flipped)  # type: ignore[call-overload]
        return pd.DataFrame(cells, table.index, table.columns)

    first = dartboard.evaluate(panel.signal, panel.returns, horizon=5, universe=panel.universe)
    second = dartboard.evaluate(
        relaid(panel.signal), relaid(panel.returns), horizon=5, universe=relaid(panel.universe)
    )
    pd.testing.assert_series_equal(first.ic, second.ic, check_exact=True)


def test_inputs_are_not_changed(panel: Panel) -> None:
    before = [table.copy() for table in panel]
    dartboard.evaluate(panel.signal, panel.returns, horizon=5, universe=panel.universe)
    for table, copy in zip(panel, before, strict=True):
        pd.testing.assert_frame_equal(table, copy, check_exact=True)


def test_misaligned_tables_are_refused(panel: Panel) -> None:
    with pytest.raises(ValueError, match="signal and returns must have the same index"):
        dartboard.evaluate(panel.signal.iloc[1:], panel.returns, horizon=5)
    shuffled = panel.universe[panel.universe.columns[::-1]]
    with pytest.raises(ValueError, match="universe and data must have the same"):
        dartboard.evaluate(panel.signal, panel.returns, horizon=5, universe=shuffled)


def test_a_universe_of_numbers_is_refused(panel: Panel) -> None:
    with pytest.raises(TypeError, match="only booleans"):
        dartboard.rank(panel.signal, universe=panel.universe.astype(float))


@pytest.mark.parametrize(
    "settings", [{"horizon": 0}, {"delay": -1}, {"quantiles": 1}, {"min_names": 1}]
)
def test_settings_out_of_range_are_refused(panel: Panel, settings: dict[str, int]) -> None:
    (name,) = settings
    with pytest.raises(ValueError, match=f"{name} must be at least"):
        dartboard.evaluate(panel.signal, panel.returns, **{"horizon": 5, **settings})  # type: ignore[arg-type]


def test_report_prints_its_numbers(panel: Panel) -> None:
    text = str(dartboard.evaluate(panel.signal, panel.returns, horizon=5))
    assert "5-session returns" in text
    assert "t-statistic (10 lags)" in text
