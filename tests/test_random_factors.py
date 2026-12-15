import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from conftest import Market, noise_returns

import dartboard


@pytest.mark.parametrize("with_sectors", [False, True])
def test_random_factors_take_the_same_test_as_real_ones(market: Market, with_sectors: bool) -> None:
    groups = market.sectors if with_sectors else None

    def evaluate(factor: pd.DataFrame, num_random_factors: int) -> dartboard.FactorReport:
        return dartboard.evaluate_factor(
            factor,
            market.returns,
            holding_period=5,
            universe=market.universe,
            groups=groups,
            num_random_factors=num_random_factors,
            random_seed=11,
        )

    null = evaluate(market.factor.fillna(0), num_random_factors=3).null_distribution
    for number, t_statistic in enumerate(null.t_statistics):
        random_factor = dartboard.generate_random_factor(
            market.returns.index,
            market.returns.columns,
            persistence=null.persistence,
            random_seed=11,
            factor_number=number,
        )
        expected = evaluate(random_factor, num_random_factors=1).t_statistic
        assert t_statistic == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("persistence", [0.0, 0.8, 0.95, 0.99, 1.0])
def test_random_factors_match_the_turnover(persistence: float) -> None:
    returns = noise_returns(0)
    factor = dartboard.generate_random_factor(
        returns.index, returns.columns, persistence=persistence, random_seed=5
    )
    report = dartboard.evaluate_factor(factor, returns, holding_period=5, num_random_factors=1)
    matched = report.null_distribution.top_quantile_turnover
    # Neighboring speeds differ by a factor of sqrt(2), so the closest is within a fifth.
    assert matched == pytest.approx(report.top_quantile_turnover, rel=0.2, abs=0.02)


def test_p_values_count_the_random_factors_beyond() -> None:
    null = dartboard.NullDistribution(np.array([-3.0, -1.0, 0.5, 2.0]), 0.9, 0.3)
    assert null.p_value(2.0) == 3 / 5  # -3, 2 and the tested factor.
    assert null.p_value(-2.0) == 3 / 5
    assert null.p_value(10.0) == 1 / 5
    assert null.p_value(0.0) == 1.0
    assert math.isnan(null.p_value(math.nan))


def test_calibrated_t_statistics_keep_sign_and_order() -> None:
    t_statistics = np.random.default_rng(0).normal(0, 1.2, 1000)
    null = dartboard.NullDistribution(t_statistics, 0.9, 0.3)
    calibrated = [null.calibrate(t) for t in (-math.inf, -2.0, -0.5, 0.0, 0.5, 2.0, math.inf)]
    assert calibrated == sorted(calibrated)
    assert calibrated[3] == 0.0
    assert calibrated[0] == -calibrated[-1]
    assert calibrated[-1] == pytest.approx(3.29, abs=0.005)
    assert math.isnan(null.calibrate(math.nan))


def test_results_do_not_depend_on_the_thread_count() -> None:
    script = (
        "import dartboard\n"
        "noise = dartboard.generate_random_factor(range(200), range(40), persistence=0.5)\n"
        "report = dartboard.evaluate_factor(\n"
        "    noise, 0.01 * (noise - 0.5), holding_period=5, num_random_factors=40\n"
        ")\n"
        "print(report.null_distribution.t_statistics.tobytes().hex())"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "RAYON_NUM_THREADS": threads},
            capture_output=True,
            check=True,
            text=True,
        ).stdout
        for threads in ("1", "3")
    }
    assert len(outputs) == 1


def test_persistence_must_be_a_probability() -> None:
    with pytest.raises(ValueError, match="persistence must be from 0 to 1"):
        dartboard.generate_random_factor(range(10), range(10), persistence=1.5)
