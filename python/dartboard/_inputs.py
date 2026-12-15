"""Checks and conversions where pandas panels enter the compiled kernels.

The returns set the dates and assets of a test. Every other panel is aligned to them: a
missing label means a missing value, and a label that the returns do not have is an error.
"""

import operator

import numpy as np
import numpy.typing as npt
import pandas as pd

type Panel = pd.DataFrame | pd.Series
"""Dates by assets, or a ``Series`` indexed by date and asset."""


def read_returns(returns: Panel) -> pd.DataFrame:
    """Return simple returns as dates by assets, after checks that they are returns."""
    wide = _to_wide(returns, name="returns")
    if not wide.index.is_unique or not wide.columns.is_unique:
        raise ValueError("returns must not repeat a date or an asset")
    if not wide.index.is_monotonic_increasing:
        raise ValueError("returns must have its oldest date first; use returns.sort_index()")
    values = to_float_array(wide)
    if (values < -1).any():
        raise ValueError(
            "returns has values below -1, a loss of more than 100%; "
            "pass 0.01 for a return of 1%, and check the prices for errors"
        )
    if (values > 1).any() and not (values < 0).any():
        raise ValueError(
            "returns has no negative value, so it looks like prices; "
            "pass prices.pct_change(fill_method=None)"
        )
    return wide


def align_to_returns(
    panel: Panel, returns: pd.DataFrame, *, name: str, fill_value: float = np.nan
) -> pd.DataFrame:
    """Return a panel with the dates and assets of the returns."""
    wide = _to_wide(panel, name=name, fill_value=fill_value)
    for kind, labels, known in (
        ("dates", wide.index, returns.index),
        ("assets", wide.columns, returns.columns),
    ):
        unknown = labels.difference(known)
        if len(unknown):
            raise ValueError(
                f"{name} has {len(unknown)} {kind} that returns does not have, "
                f"for example {unknown[0]!r}"
            )
    if wide.index.equals(returns.index) and wide.columns.equals(returns.columns):
        return wide
    return wide.reindex(index=returns.index, columns=returns.columns, fill_value=fill_value)


def read_universe(universe: Panel | None, returns: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Return which assets count on each date: all of them if there is no universe."""
    if universe is None:
        return np.ones(returns.shape, dtype=np.bool_)
    aligned = align_to_returns(universe, returns, name="universe", fill_value=False)
    if not all(dtype == np.bool_ for dtype in aligned.dtypes):
        raise TypeError("universe must hold only True and False")
    return _as_contiguous(aligned.to_numpy(dtype=np.bool_))


def read_groups(
    groups: Panel | None, returns: pd.DataFrame
) -> tuple[npt.NDArray[np.uint32] | None, npt.NDArray[np.bool_]]:
    """Return a number for each asset's group on each date, and where the group is known.

    A ``Series`` with one label per asset applies to every date. It may cover more assets than
    the returns, as a sector table of the whole market does.
    """
    if groups is None:
        return None, np.ones(returns.shape, dtype=np.bool_)
    if isinstance(groups, pd.Series) and groups.index.nlevels == 1:
        labels = groups.reindex(returns.columns).to_numpy()
        numbers = np.broadcast_to(pd.factorize(labels)[0], returns.shape)
    else:
        aligned = align_to_returns(groups, returns, name="groups")
        numbers = pd.factorize(aligned.to_numpy().ravel())[0].reshape(returns.shape)
    is_known = numbers >= 0
    if not is_known.any():
        raise ValueError("groups has no label for any asset in returns")
    return np.where(is_known, numbers, 0).astype(np.uint32), _as_contiguous(is_known)


def to_float_array(panel: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return a panel's values as a contiguous float array, copied only if needed."""
    return _as_contiguous(panel.to_numpy(dtype=np.float64, na_value=np.nan))


def require_at_least(minimum: int, **settings: int) -> None:
    """Raise if one of the named whole numbers is below ``minimum``."""
    for name, value in settings.items():
        if operator.index(value) < minimum:
            raise ValueError(f"{name} must be at least {minimum}, not {value}")


def _to_wide(panel: Panel, *, name: str, fill_value: float = np.nan) -> pd.DataFrame:
    """Turn a ``Series`` indexed by date and asset into dates by assets."""
    if isinstance(panel, pd.DataFrame) and panel.index.nlevels == 1:
        return panel
    if isinstance(panel, pd.Series) and panel.index.nlevels == 2:
        wide: pd.DataFrame = panel.unstack(fill_value=fill_value)  # type: ignore[arg-type]
        return wide
    raise TypeError(
        f"{name} must be a DataFrame of dates by assets, or a Series indexed by date and asset"
    )


def _as_contiguous[T: np.generic](array: npt.NDArray[T]) -> npt.NDArray[T]:
    # pandas stores a frame of one type in Fortran order, which the kernels read as it is.
    if array.flags.c_contiguous or array.flags.f_contiguous:
        return array
    return np.ascontiguousarray(array)
