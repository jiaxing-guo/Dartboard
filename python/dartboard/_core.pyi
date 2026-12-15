"""Compiled kernels. Arrays are sessions by names and contiguous in either memory order."""

import numpy as np
import numpy.typing as npt

def ranks(
    values: npt.NDArray[np.float64], usable: npt.NDArray[np.bool_], *, pct: bool
) -> npt.NDArray[np.float64]: ...
def rank_ic(
    signal: npt.NDArray[np.float64],
    forward: npt.NDArray[np.float64],
    usable: npt.NDArray[np.bool_],
    *,
    min_names: int,
) -> npt.NDArray[np.float64]: ...
def forward_returns(
    returns: npt.NDArray[np.float64], *, delay: int, horizon: int
) -> npt.NDArray[np.float64]: ...
def newey_west_t(values: npt.NDArray[np.float64], lags: int) -> float: ...
def quantiles(
    signal: npt.NDArray[np.float64],
    forward: npt.NDArray[np.float64],
    usable: npt.NDArray[np.bool_],
    *,
    quantiles: int,
    horizon: int,
) -> tuple[list[float], float, float]: ...
def turnover(
    signal: npt.NDArray[np.float64],
    usable: npt.NDArray[np.bool_],
    *,
    quantiles: int,
    horizon: int,
) -> float: ...
def persistent_noise(
    shape: tuple[int, int], *, persistence: float, seed: int, draw: int
) -> npt.NDArray[np.float64]: ...
def null_t_stats(
    forward: npt.NDArray[np.float64],
    usable: npt.NDArray[np.bool_],
    *,
    persistence: float,
    min_names: int,
    lags: int,
    draws: int,
    seed: int,
) -> npt.NDArray[np.float64]: ...
