"""Checks and conversions where pandas tables enter the compiled kernels."""

import numpy as np
import numpy.typing as npt
import pandas as pd


def cells(table: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return a table's cells as a contiguous float array, copied only if needed."""
    return _contiguous(table.to_numpy(dtype=np.float64, na_value=np.nan))


def usable(universe: pd.DataFrame | None, like: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Return a universe's cells, or every cell of ``like`` when there is no universe."""
    if universe is None:
        return np.ones(like.shape, dtype=np.bool_)
    require_same_labels(universe=universe, data=like)
    if not all(dtype == np.bool_ for dtype in universe.dtypes):
        raise TypeError("universe must hold only booleans")
    return _contiguous(universe.to_numpy(dtype=np.bool_))


def require_same_labels(**tables: pd.DataFrame) -> None:
    """Raise if the named tables do not share their sessions and names, in the same order."""
    (first, reference), *others = tables.items()
    for name, table in others:
        if not (table.index.equals(reference.index) and table.columns.equals(reference.columns)):
            raise ValueError(
                f"{first} and {name} must have the same index and columns; "
                f"align them first, for example with {first}.reindex_like({name})"
            )


def require_at_least(minimum: int, **values: int) -> None:
    """Raise if one of the named values is below ``minimum``."""
    for name, value in values.items():
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}, not {value}")


def _contiguous[T: np.generic](array: npt.NDArray[T]) -> npt.NDArray[T]:
    # pandas stores a frame of one type in Fortran order, which the kernels read as it is.
    if array.flags.c_contiguous or array.flags.f_contiguous:
        return array
    return np.ascontiguousarray(array)
