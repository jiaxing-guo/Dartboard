//! The Python extension module `dartboard._core`.
//!
//! Each function checks its arrays once and runs its kernel without the GIL. The pandas
//! layer in `python/dartboard` is the public interface.

use numpy::npyffi::NPY_ORDER;
use numpy::prelude::*;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::Table;

/// Borrows a contiguous array of the expected shape in either memory order.
fn table<'a, T: numpy::Element + Copy>(
    name: &str,
    array: &'a PyReadonlyArray2<T>,
    shape: [usize; 2],
) -> PyResult<Table<'a, T>> {
    let found = shape_of(array);
    if found != shape {
        return Err(PyValueError::new_err(format!(
            "{name} has shape {found:?}, expected {shape:?}"
        )));
    }
    if array.is_c_contiguous() {
        Ok(Table::row_major(array.as_slice()?, shape))
    } else if array.is_fortran_contiguous() {
        Ok(Table::column_major(array.as_slice()?, shape))
    } else {
        Err(PyValueError::new_err(format!("{name} must be contiguous")))
    }
}

fn shape_of<T: numpy::Element>(array: &PyReadonlyArray2<T>) -> [usize; 2] {
    [array.shape()[0], array.shape()[1]]
}

/// Hands column-major cells to NumPy without a copy.
fn column_major<'py>(
    py: Python<'py>,
    cells: Vec<f64>,
    shape: [usize; 2],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_vec(py, cells).reshape_with_order(shape, NPY_ORDER::NPY_FORTRANORDER)
}

#[pyfunction]
#[pyo3(signature = (values, usable, *, pct))]
fn ranks<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    usable: PyReadonlyArray2<'py, bool>,
    pct: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = shape_of(&values);
    let values = table("values", &values, shape)?;
    let usable = table("usable", &usable, shape)?;
    let found = py.detach(|| crate::ranks::ranks(values, usable, pct));
    column_major(py, found, shape)
}

#[pyfunction]
#[pyo3(signature = (signal, forward, usable, *, min_names))]
fn rank_ic<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray2<'py, f64>,
    forward: PyReadonlyArray2<'py, f64>,
    usable: PyReadonlyArray2<'py, bool>,
    min_names: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = shape_of(&signal);
    let signal = table("signal", &signal, shape)?;
    let forward = table("forward", &forward, shape)?;
    let usable = table("usable", &usable, shape)?;
    let found = py.detach(|| crate::ranks::rank_ic(signal, forward, usable, min_names));
    Ok(PyArray1::from_vec(py, found))
}

#[pyfunction]
#[pyo3(signature = (returns, *, delay, horizon))]
fn forward_returns<'py>(
    py: Python<'py>,
    returns: PyReadonlyArray2<'py, f64>,
    delay: usize,
    horizon: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = shape_of(&returns);
    let returns = table("returns", &returns, shape)?;
    let found = py.detach(|| crate::returns::forward_returns(returns, delay, horizon));
    column_major(py, found, shape)
}

#[pyfunction]
fn newey_west_t(values: PyReadonlyArray1<'_, f64>, lags: usize) -> PyResult<f64> {
    Ok(crate::stats::newey_west_t(values.as_slice()?, lags))
}

/// Returns the quantile returns, the mean number of names and the turnover.
#[pyfunction]
#[pyo3(signature = (signal, forward, usable, *, quantiles, horizon))]
fn quantiles<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray2<'py, f64>,
    forward: PyReadonlyArray2<'py, f64>,
    usable: PyReadonlyArray2<'py, bool>,
    quantiles: usize,
    horizon: usize,
) -> PyResult<(Vec<f64>, f64, f64)> {
    let shape = shape_of(&signal);
    let signal = table("signal", &signal, shape)?;
    let forward = table("forward", &forward, shape)?;
    let usable = table("usable", &usable, shape)?;
    let found =
        py.detach(|| crate::quantiles::quantiles(signal, forward, usable, quantiles, horizon));
    Ok((found.returns, found.names, found.turnover))
}

#[pyfunction]
#[pyo3(signature = (signal, usable, *, quantiles, horizon))]
fn turnover<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray2<'py, f64>,
    usable: PyReadonlyArray2<'py, bool>,
    quantiles: usize,
    horizon: usize,
) -> PyResult<f64> {
    let shape = shape_of(&signal);
    let signal = table("signal", &signal, shape)?;
    let usable = table("usable", &usable, shape)?;
    Ok(py.detach(|| crate::quantiles::turnover(signal, usable, quantiles, horizon)))
}

#[pyfunction]
#[pyo3(signature = (shape, *, persistence, seed, draw))]
fn persistent_noise(
    py: Python<'_>,
    shape: [usize; 2],
    persistence: f64,
    seed: u64,
    draw: usize,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let [sessions, names] = shape;
    let found =
        py.detach(|| crate::null::persistent_noise(sessions, names, persistence, seed, draw));
    PyArray1::from_vec(py, found).reshape(shape)
}

#[pyfunction]
#[pyo3(signature = (forward, usable, *, persistence, min_names, lags, draws, seed))]
#[allow(clippy::too_many_arguments)]
fn null_t_stats<'py>(
    py: Python<'py>,
    forward: PyReadonlyArray2<'py, f64>,
    usable: PyReadonlyArray2<'py, bool>,
    persistence: f64,
    min_names: usize,
    lags: usize,
    draws: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = shape_of(&forward);
    let forward = table("forward", &forward, shape)?;
    let usable = table("usable", &usable, shape)?;
    let found = py.detach(|| {
        crate::null::null_t_stats(forward, usable, persistence, min_names, lags, draws, seed)
    });
    Ok(PyArray1::from_vec(py, found))
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{
        forward_returns, newey_west_t, null_t_stats, persistent_noise, quantiles, rank_ic, ranks,
        turnover,
    };
}
