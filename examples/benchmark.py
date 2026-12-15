"""Time Dartboard against the usual pandas and SciPy code.

Run from the repository root: ``uv run python examples/benchmark.py``
"""

import os
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats

import dartboard

NUM_DATES, NUM_ASSETS, HOLDING_PERIOD = 2000, 3000, 21


def fastest_of(num_runs: int, work: Callable[[], object]) -> float:
    """Return the shortest time of several runs in seconds."""
    durations = []
    for _ in range(num_runs):
        start = time.perf_counter()
        work()
        durations.append(time.perf_counter() - start)
    return min(durations)


def main() -> None:
    """Print one line per operation."""
    random = np.random.default_rng(0)
    returns = pd.DataFrame(random.normal(0, 0.02, (NUM_DATES, NUM_ASSETS)))
    sectors = pd.Series(random.integers(0, 11, NUM_ASSETS))
    factors = {
        f"factor {number}": dartboard.generate_random_factor(
            returns.index, returns.columns, persistence=0.9 + number / 250, random_seed=number
        )
        for number in range(20)
    }
    factor = factors["factor 10"]
    forward_returns = dartboard.compute_forward_returns(returns, holding_period=HOLDING_PERIOD)

    def scipy_ic() -> object:
        dates_with_returns = NUM_DATES - HOLDING_PERIOD - 1
        daily_pairs = zip(
            factor.to_numpy()[:dates_with_returns],
            forward_returns.to_numpy()[:dates_with_returns],
            strict=True,
        )
        return [stats.spearmanr(scores, outcomes).statistic for scores, outcomes in daily_pairs]

    def pandas_ic() -> object:
        factor_ranks = factor.where(forward_returns.notna()).rank(axis=1)
        return factor_ranks.corrwith(forward_returns.rank(axis=1), axis=1)

    def dartboard_ic() -> object:
        return dartboard.compute_rank_ic(factor, forward_returns)

    def evaluate() -> object:
        return dartboard.evaluate_factor(factor, returns, holding_period=HOLDING_PERIOD)

    def evaluate_within_sectors() -> object:
        return dartboard.evaluate_factor(
            factor, returns, holding_period=HOLDING_PERIOD, groups=sectors
        )

    def compare() -> object:
        return dartboard.compare_factors(factors, returns, holding_periods=[HOLDING_PERIOD])

    print(f"{NUM_DATES:,} dates x {NUM_ASSETS:,} assets, {os.cpu_count()} CPU cores")
    for label, num_runs, work in (
        ("Rank IC: scipy.stats.spearmanr for each date", 3, scipy_ic),
        ("Rank IC: pandas rank and corrwith", 3, pandas_ic),
        ("Rank IC: compute_rank_ic", 10, dartboard_ic),
        ("One factor against 1,000 random ones: evaluate_factor", 2, evaluate),
        ("The same within 11 sectors", 2, evaluate_within_sectors),
        ("20 factors against 2,000 random ones each: compare_factors", 1, compare),
    ):
        print(f"{label:<60}{fastest_of(num_runs, work):8.3f} s")


if __name__ == "__main__":
    main()
