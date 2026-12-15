"""Fast cross-sectional signal tests, calibrated against random signals.

Every table is a pandas ``DataFrame`` of sessions (rows, oldest first) by names (columns).

Test a signal with `evaluate`, then compare its t-statistic with `null_distribution`: the
t-statistics that random signals earn on the same returns. The steps of the test are also
functions of their own: `forward_returns`, `rank`, `rank_ic` and `newey_west_t`.
"""

from dartboard.null import NullDistribution, null_distribution, persistent_noise
from dartboard.signals import (
    SignalReport,
    evaluate,
    forward_returns,
    newey_west_t,
    rank,
    rank_ic,
)

__all__ = [
    "NullDistribution",
    "SignalReport",
    "evaluate",
    "forward_returns",
    "newey_west_t",
    "null_distribution",
    "persistent_noise",
    "rank",
    "rank_ic",
]
