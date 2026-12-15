import numpy as np
import pandas as pd
import pytest
from conftest import Market

import dartboard


def _evaluate(market: Market, **changes: object) -> dartboard.FactorReport:
    inputs: dict[str, object] = {
        "factor": market.factor,
        "returns": market.returns,
        "universe": market.universe,
        "holding_period": 5,
        "num_random_factors": 50,
        **changes,
    }
    return dartboard.evaluate_factor(**inputs)  # type: ignore[arg-type]


def _assert_same(first: dartboard.FactorReport, second: dartboard.FactorReport) -> None:
    pd.testing.assert_series_equal(
        first.ic_by_date, second.ic_by_date, check_exact=True, check_names=False
    )
    assert first.p_value == second.p_value


def test_prices_are_refused(market: Market) -> None:
    prices = 100 * (1 + market.returns.fillna(0)).cumprod()
    with pytest.raises(ValueError, match=r"looks like prices; pass prices.pct_change"):
        _evaluate(market, returns=prices)


def test_percentages_are_refused(market: Market) -> None:
    with pytest.raises(ValueError, match=r"below -1, a loss of more than 100%"):
        _evaluate(market, returns=market.returns * 100)


def test_a_total_loss_is_accepted(market: Market) -> None:
    returns = market.returns.copy()
    returns.iloc[50, 0] = -1.0
    _evaluate(market, returns=returns)


def test_dates_must_be_sorted_and_unique(market: Market) -> None:
    with pytest.raises(ValueError, match="oldest date first"):
        _evaluate(market, returns=market.returns[::-1])
    repeated = pd.concat([market.returns, market.returns.iloc[-1:]])
    with pytest.raises(ValueError, match="must not repeat a date"):
        _evaluate(market, returns=repeated)


def test_series_by_date_and_asset_equal_wide_panels(market: Market) -> None:
    in_universe = pd.Series(market.universe.stack())
    as_series = {
        "factor": market.factor.stack(),
        "returns": market.returns.stack(),
        # Pairs that a universe does not list are outside it.
        "universe": in_universe[in_universe],
    }
    _assert_same(_evaluate(market, **as_series), _evaluate(market))


def test_assets_may_come_in_any_order(market: Market) -> None:
    reversed_assets = market.factor.columns[::-1]
    _assert_same(_evaluate(market, factor=market.factor[reversed_assets]), _evaluate(market))


def test_a_factor_may_start_later_than_the_returns(market: Market) -> None:
    report = _evaluate(market, factor=market.factor.iloc[40:])
    assert report.ic_by_date.iloc[:40].isna().all()
    pd.testing.assert_series_equal(
        report.ic_by_date.iloc[40:], _evaluate(market).ic_by_date.iloc[40:]
    )


def test_dates_and_assets_without_returns_are_refused(market: Market) -> None:
    with pytest.raises(ValueError, match="factor has 20 dates that returns does not have"):
        _evaluate(market, returns=market.returns.iloc[20:], universe=None)
    with pytest.raises(ValueError, match="factor has 1 assets .* for example 'A00'"):
        _evaluate(market, returns=market.returns.iloc[:, 1:], universe=None)


def test_a_universe_of_numbers_is_refused(market: Market) -> None:
    with pytest.raises(TypeError, match="only True and False"):
        _evaluate(market, universe=market.universe.astype(float))


def test_other_shapes_are_refused(market: Market) -> None:
    with pytest.raises(TypeError, match="factor must be a DataFrame of dates by assets"):
        _evaluate(market, factor=market.factor.iloc[0])


def test_groups_may_be_given_per_asset_or_per_date(market: Market) -> None:
    by_date = pd.DataFrame(
        np.broadcast_to(market.sectors, market.returns.shape),
        market.returns.index,
        market.returns.columns,
    )
    per_asset = _evaluate(market, groups=market.sectors)
    _assert_same(_evaluate(market, groups=by_date), per_asset)
    _assert_same(_evaluate(market, groups=by_date.stack()), per_asset)
    # A sector table may cover the whole market.
    whole_market = pd.concat([pd.Series({"OTHER": "tech"}), market.sectors])
    _assert_same(_evaluate(market, groups=whole_market), per_asset)


def test_assets_without_a_group_take_no_part(market: Market) -> None:
    unlabeled = market.sectors.index[:5]
    without_universe = market.universe.copy()
    without_universe[unlabeled] = False
    _assert_same(
        _evaluate(market, groups=market.sectors.drop(unlabeled)),
        _evaluate(market, groups=market.sectors, universe=without_universe),
    )
    with pytest.raises(ValueError, match="no label for any asset"):
        _evaluate(market, groups=pd.Series({"OTHER": "tech"}))


def test_memory_layout_does_not_matter(market: Market) -> None:
    def with_other_layout(panel: pd.DataFrame) -> pd.DataFrame:
        values = panel.to_numpy()
        other = np.ascontiguousarray if values.flags.f_contiguous else np.asfortranarray
        return pd.DataFrame(other(values), panel.index, panel.columns)

    for name in ("factor", "returns", "universe"):
        changed = with_other_layout(getattr(market, name))
        _assert_same(_evaluate(market, **{name: changed}), _evaluate(market))


def test_inputs_are_not_changed(market: Market) -> None:
    copies = [panel.copy() for panel in market[:3]]
    _evaluate(market, groups=market.sectors)
    for panel, copy in zip(market[:3], copies, strict=True):
        pd.testing.assert_frame_equal(panel, copy, check_exact=True)
