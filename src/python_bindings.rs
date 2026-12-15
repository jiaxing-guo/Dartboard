//! The Python extension module `dartboard._core`.
//!
//! Each function checks its arrays once and runs its kernel without the GIL. The pandas
//! layer in `python/dartboard` is the public interface.

use numpy::npyffi::NPY_ORDER;
use numpy::prelude::*;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::PanelView;

/// Borrows a contiguous array of the expected shape in either memory order.
fn panel_view<'a, T: numpy::Element + Copy>(
    name: &str,
    array: &'a PyReadonlyArray2<T>,
    expected_shape: [usize; 2],
) -> PyResult<PanelView<'a, T>> {
    let shape = shape_of(array);
    if shape != expected_shape {
        return Err(PyValueError::new_err(format!(
            "{name} has shape {shape:?}, expected {expected_shape:?}"
        )));
    }
    if array.is_c_contiguous() {
        Ok(PanelView::row_major(array.as_slice()?, shape))
    } else if array.is_fortran_contiguous() {
        Ok(PanelView::column_major(array.as_slice()?, shape))
    } else {
        Err(PyValueError::new_err(format!("{name} must be contiguous")))
    }
}

/// Borrows the optional array of group numbers.
fn group_view<'a>(
    groups: &'a Option<PyReadonlyArray2<u32>>,
    expected_shape: [usize; 2],
) -> PyResult<Option<PanelView<'a, u32>>> {
    groups
        .as_ref()
        .map(|groups| panel_view("groups", groups, expected_shape))
        .transpose()
}

fn shape_of<T: numpy::Element>(array: &PyReadonlyArray2<T>) -> [usize; 2] {
    [array.shape()[0], array.shape()[1]]
}

/// Hands column-major values to NumPy without a copy.
fn column_major_array<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    shape: [usize; 2],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_vec(py, values).reshape_with_order(shape, NPY_ORDER::NPY_FORTRANORDER)
}

#[pyfunction]
#[pyo3(signature = (returns, *, trading_delay, holding_period))]
fn compute_forward_returns<'py>(
    py: Python<'py>,
    returns: PyReadonlyArray2<'py, f64>,
    trading_delay: usize,
    holding_period: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = shape_of(&returns);
    let returns = panel_view("returns", &returns, shape)?;
    let forward_returns = py.detach(|| {
        crate::forward_returns::compute_forward_returns(returns, trading_delay, holding_period)
    });
    column_major_array(py, forward_returns, shape)
}

#[pyfunction]
#[pyo3(signature = (values, universe, *, as_percentile))]
fn rank_assets<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    universe: PyReadonlyArray2<'py, bool>,
    as_percentile: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = shape_of(&values);
    let values = panel_view("values", &values, shape)?;
    let universe = panel_view("universe", &universe, shape)?;
    let ranks =
        py.detach(|| crate::information_coefficient::rank_assets(values, universe, as_percentile));
    column_major_array(py, ranks, shape)
}

#[pyfunction]
#[pyo3(signature = (factor, forward_returns, universe, groups, *, min_assets))]
fn compute_rank_ic<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'py, f64>,
    forward_returns: PyReadonlyArray2<'py, f64>,
    universe: PyReadonlyArray2<'py, bool>,
    groups: Option<PyReadonlyArray2<'py, u32>>,
    min_assets: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = shape_of(&factor);
    let factor = panel_view("factor", &factor, shape)?;
    let forward_returns = panel_view("forward_returns", &forward_returns, shape)?;
    let universe = panel_view("universe", &universe, shape)?;
    let groups = group_view(&groups, shape)?;
    let ic = py.detach(|| {
        crate::information_coefficient::compute_rank_ic(
            factor,
            forward_returns,
            universe,
            groups,
            min_assets,
        )
    });
    Ok(PyArray1::from_vec(py, ic))
}

#[pyfunction]
fn newey_west_t_statistic(values: PyReadonlyArray1<'_, f64>, lags: usize) -> PyResult<f64> {
    let values = values.as_slice()?;
    Ok(crate::newey_west::newey_west_t_statistic(values, lags))
}

/// Returns the mean returns, the average number of assets and the top quantile's turnover.
#[pyfunction]
#[pyo3(signature = (factor, forward_returns, universe, groups, *, num_quantiles, holding_period))]
#[allow(clippy::too_many_arguments)]
fn summarize_quantiles<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'py, f64>,
    forward_returns: PyReadonlyArray2<'py, f64>,
    universe: PyReadonlyArray2<'py, bool>,
    groups: Option<PyReadonlyArray2<'py, u32>>,
    num_quantiles: usize,
    holding_period: usize,
) -> PyResult<(Vec<f64>, f64, f64)> {
    let shape = shape_of(&factor);
    let factor = panel_view("factor", &factor, shape)?;
    let forward_returns = panel_view("forward_returns", &forward_returns, shape)?;
    let universe = panel_view("universe", &universe, shape)?;
    let groups = group_view(&groups, shape)?;
    let summary = py.detach(|| {
        crate::quantiles::summarize_quantiles(
            factor,
            forward_returns,
            universe,
            groups,
            num_quantiles,
            holding_period,
        )
    });
    Ok((
        summary.mean_returns,
        summary.average_asset_count,
        summary.top_quantile_turnover,
    ))
}

#[pyfunction]
#[pyo3(signature = (factor, universe, groups, *, num_quantiles, holding_period))]
fn compute_top_quantile_turnover<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'py, f64>,
    universe: PyReadonlyArray2<'py, bool>,
    groups: Option<PyReadonlyArray2<'py, u32>>,
    num_quantiles: usize,
    holding_period: usize,
) -> PyResult<f64> {
    let shape = shape_of(&factor);
    let factor = panel_view("factor", &factor, shape)?;
    let universe = panel_view("universe", &universe, shape)?;
    let groups = group_view(&groups, shape)?;
    Ok(py.detach(|| {
        crate::quantiles::compute_top_quantile_turnover(
            factor,
            universe,
            groups,
            num_quantiles,
            holding_period,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (shape, *, persistence, random_seed, factor_number))]
fn generate_random_factor(
    py: Python<'_>,
    shape: [usize; 2],
    persistence: f64,
    random_seed: u64,
    factor_number: usize,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let [num_dates, num_assets] = shape;
    let scores = py.detach(|| {
        crate::random_factors::generate_random_factor(
            num_dates,
            num_assets,
            persistence,
            random_seed,
            factor_number,
        )
    });
    PyArray1::from_vec(py, scores).reshape(shape)
}

#[pyfunction]
#[pyo3(signature = (
    forward_returns, universe, groups, *,
    persistence, min_assets, newey_west_lags, num_random_factors, random_seed
))]
#[allow(clippy::too_many_arguments)]
fn test_random_factors<'py>(
    py: Python<'py>,
    forward_returns: PyReadonlyArray2<'py, f64>,
    universe: PyReadonlyArray2<'py, bool>,
    groups: Option<PyReadonlyArray2<'py, u32>>,
    persistence: f64,
    min_assets: usize,
    newey_west_lags: usize,
    num_random_factors: usize,
    random_seed: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = shape_of(&forward_returns);
    let forward_returns = panel_view("forward_returns", &forward_returns, shape)?;
    let universe = panel_view("universe", &universe, shape)?;
    let groups = group_view(&groups, shape)?;
    let t_statistics = py.detach(|| {
        crate::random_factors::test_random_factors(
            forward_returns,
            universe,
            groups,
            persistence,
            min_assets,
            newey_west_lags,
            num_random_factors,
            random_seed,
        )
    });
    Ok(PyArray1::from_vec(py, t_statistics))
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{
        compute_forward_returns, compute_rank_ic, compute_top_quantile_turnover,
        generate_random_factor, newey_west_t_statistic, rank_assets, summarize_quantiles,
        test_random_factors,
    };
}
