"""Compiled kernels. Arrays are dates by assets and contiguous in either memory order."""

import numpy as np
import numpy.typing as npt

def compute_forward_returns(
    returns: npt.NDArray[np.float64], *, trading_delay: int, holding_period: int
) -> npt.NDArray[np.float64]: ...
def rank_assets(
    values: npt.NDArray[np.float64], universe: npt.NDArray[np.bool_], *, as_percentile: bool
) -> npt.NDArray[np.float64]: ...
def compute_rank_ic(
    factor: npt.NDArray[np.float64],
    forward_returns: npt.NDArray[np.float64],
    universe: npt.NDArray[np.bool_],
    groups: npt.NDArray[np.uint32] | None,
    *,
    min_assets: int,
) -> npt.NDArray[np.float64]: ...
def newey_west_t_statistic(values: npt.NDArray[np.float64], lags: int) -> float: ...
def summarize_quantiles(
    factor: npt.NDArray[np.float64],
    forward_returns: npt.NDArray[np.float64],
    universe: npt.NDArray[np.bool_],
    groups: npt.NDArray[np.uint32] | None,
    *,
    num_quantiles: int,
    holding_period: int,
) -> tuple[list[float], float, float]: ...
def compute_top_quantile_turnover(
    factor: npt.NDArray[np.float64],
    universe: npt.NDArray[np.bool_],
    groups: npt.NDArray[np.uint32] | None,
    *,
    num_quantiles: int,
    holding_period: int,
) -> float: ...
def generate_random_factor(
    shape: tuple[int, int], *, persistence: float, random_seed: int, factor_number: int
) -> npt.NDArray[np.float64]: ...
def test_random_factors(
    forward_returns: npt.NDArray[np.float64],
    universe: npt.NDArray[np.bool_],
    groups: npt.NDArray[np.uint32] | None,
    *,
    persistence: float,
    min_assets: int,
    newey_west_lags: int,
    num_random_factors: int,
    random_seed: int,
) -> npt.NDArray[np.float64]: ...
