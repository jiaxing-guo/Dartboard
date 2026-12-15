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

SESSIONS, NAMES = 2000, 3000


def best_of(runs: int, work: Callable[[], object]) -> float:
    """Return the shortest time of several runs in seconds."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    """Print one line per operation."""
    random = np.random.default_rng(0)
    returns = pd.DataFrame(random.normal(0, 0.02, (SESSIONS, NAMES)))
    signal = dartboard.persistent_noise(range(SESSIONS), range(NAMES), persistence=0.95)
    forward = dartboard.forward_returns(returns, horizon=21)
    turnover = dartboard.evaluate(signal, returns, horizon=21).turnover

    def pandas_ic() -> object:
        return signal.where(forward.notna()).rank(axis=1).corrwith(forward.rank(axis=1), axis=1)

    def scipy_ic() -> object:
        pairs = zip(signal.to_numpy()[:-22], forward.to_numpy()[:-22], strict=True)
        return [stats.spearmanr(a, b).statistic for a, b in pairs]

    def null() -> object:
        return dartboard.null_distribution(returns, horizon=21, turnover=turnover, draws=1000)

    print(f"{SESSIONS:,} sessions x {NAMES:,} names, {os.cpu_count()} CPU cores")
    for label, runs, work in (
        ("Rank IC, scipy.stats.spearmanr per session", 3, scipy_ic),
        ("Rank IC, pandas rank and corrwith", 3, pandas_ic),
        ("Rank IC, dartboard.rank_ic", 10, lambda: dartboard.rank_ic(signal, forward)),
        (
            "Full test, dartboard.evaluate",
            10,
            lambda: dartboard.evaluate(signal, returns, horizon=21),
        ),
        ("1,000 random signals, dartboard.null_distribution", 2, null),
    ):
        print(f"{label:<52}{best_of(runs, work):8.3f} s")


if __name__ == "__main__":
    main()
