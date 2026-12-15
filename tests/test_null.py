import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from conftest import Panel

import dartboard

SESSIONS, NAMES = range(400), range(60)


def _returns(seed: int) -> pd.DataFrame:
    random = np.random.default_rng(seed)
    return pd.DataFrame(random.normal(0, 0.02, (len(SESSIONS), len(NAMES))), SESSIONS, NAMES)


def test_draws_equal_an_evaluation_of_the_same_noise(panel: Panel) -> None:
    _, returns, universe = panel
    null = dartboard.null_distribution(
        returns, horizon=5, turnover=0.8, universe=universe, draws=3, seed=11
    )
    for draw, found in enumerate(null.t_stats):
        noise = dartboard.persistent_noise(
            returns.index, returns.columns, persistence=null.persistence, seed=11, draw=draw
        )
        report = dartboard.evaluate(noise, returns, horizon=5, universe=universe)
        assert found == pytest.approx(report.t_stat, rel=1e-9)


@pytest.mark.parametrize("target", [0.1, 0.6, 1.2])
def test_random_signals_match_the_turnover(target: float) -> None:
    null = dartboard.null_distribution(_returns(0), horizon=5, turnover=target, draws=1)
    assert null.turnover == pytest.approx(target, abs=0.02)


def test_persistence_follows_from_turnover_in_a_wide_table() -> None:
    # With many names the top fifth has a steady threshold, so a name stays in it if it keeps
    # its score or draws another top one: turnover is 2 * 0.8 * (1 - kept).
    wide = pd.DataFrame(np.random.default_rng(0).normal(0, 0.02, (60, 5000)))
    null = dartboard.null_distribution(wide, horizon=5, turnover=0.8, draws=2)
    assert null.persistence**5 == pytest.approx(0.5, abs=0.02)


def test_turnover_out_of_reach_ends_at_the_nearest_persistence() -> None:
    still = dartboard.null_distribution(_returns(0), horizon=5, turnover=0.0, draws=1)
    assert still.persistence == pytest.approx(1.0, abs=1e-3)
    assert still.turnover == 0.0
    fast = dartboard.null_distribution(_returns(0), horizon=5, turnover=2.0, draws=1)
    assert fast.persistence == 0.0


def test_calibration_corrects_false_positives() -> None:
    """Fresh noise must pass the calibrated 5% test about 5% of the time."""
    raw: list[bool] = []
    calibrated: list[bool] = []
    for seed in range(8):
        returns = _returns(seed)
        null = dartboard.null_distribution(returns, horizon=21, turnover=0.3, draws=2000, seed=seed)
        fresh = dartboard.null_distribution(
            returns, horizon=21, turnover=0.3, draws=500, seed=1000 + seed
        ).t_stats
        raw.extend(abs(t) > 1.96 for t in fresh)
        calibrated.extend(abs(null.calibrate(t)) > 1.96 for t in fresh)
    assert np.mean(raw) > 0.08
    assert np.mean(calibrated) == pytest.approx(0.05, abs=0.015)


def test_p_values_count_the_draws_beyond() -> None:
    null = dartboard.NullDistribution(np.array([-3.0, -1.0, 0.5, 2.0]), 0.9, 0.3, 5)
    assert null.p_value(2.0) == 3 / 5  # -3, 2 and the tested signal.
    assert null.p_value(-2.0) == 3 / 5
    assert null.p_value(10.0) == 1 / 5
    assert null.p_value(0.0) == 1.0
    assert math.isnan(null.p_value(math.nan))


def test_calibrated_values_keep_sign_and_order() -> None:
    null = dartboard.null_distribution(_returns(1), horizon=5, turnover=0.4, draws=1000)
    values = [null.calibrate(t) for t in (-math.inf, -2.0, -0.5, 0.0, 0.5, 2.0, math.inf)]
    assert values == sorted(values)
    assert values[3] == 0.0
    assert values[0] == -values[-1]
    assert values[-1] == pytest.approx(3.29, abs=0.005)
    assert math.isnan(null.calibrate(math.nan))


def test_results_do_not_depend_on_the_thread_count() -> None:
    script = (
        "import dartboard\n"
        "noise = dartboard.persistent_noise(range(200), range(40), persistence=0.5, seed=4)\n"
        "null = dartboard.null_distribution(0.01 * (noise - 0.5), horizon=5, turnover=0.5, draws=40)\n"
        "print(null.t_stats.tobytes().hex())"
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


def test_too_little_data_is_refused() -> None:
    with pytest.raises(ValueError, match="fewer than two sessions with an IC"):
        dartboard.null_distribution(_returns(0).iloc[:10], horizon=21, turnover=0.3, draws=5)


def test_invalid_rates_are_refused() -> None:
    with pytest.raises(ValueError, match="persistence must be from 0 to 1"):
        dartboard.persistent_noise(SESSIONS, NAMES, persistence=1.5)
    with pytest.raises(ValueError, match="turnover must be at least 0"):
        dartboard.null_distribution(_returns(0), horizon=5, turnover=math.nan)
