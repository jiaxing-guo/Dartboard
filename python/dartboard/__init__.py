"""Alpha factor significance testing, calibrated against random factors.

Every input is a pandas panel: a ``DataFrame`` of dates (rows, oldest first) by assets
(columns), or a ``Series`` indexed by date and asset, as Alphalens uses.

`evaluate_factor` tests one factor and reports how often a random factor does as well.
`compare_factors` tests several factors and holding periods, and corrects for the number of
tests. The steps of the test are also functions of their own: `compute_forward_returns`,
`rank_assets`, `compute_rank_ic` and `newey_west_t_statistic`.
"""

from dartboard.evaluation import FactorReport, compare_factors, evaluate_factor
from dartboard.factor_statistics import (
    compute_forward_returns,
    compute_rank_ic,
    newey_west_t_statistic,
    rank_assets,
)
from dartboard.random_factors import NullDistribution, generate_random_factor

__all__ = [
    "FactorReport",
    "NullDistribution",
    "compare_factors",
    "compute_forward_returns",
    "compute_rank_ic",
    "evaluate_factor",
    "generate_random_factor",
    "newey_west_t_statistic",
    "rank_assets",
]
