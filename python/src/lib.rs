//! The Python interface. `python/knnect/__init__.py` checks and converts what users pass, so
//! the functions here expect valid input: matching lengths and numbers that are in range.
#![allow(clippy::too_many_arguments)]

use knnect::knn::{Metric, Rows};
use knnect::linkage::{self, Merge};
use knnect::neighbors as nn;
use knnect::two_hop::strongest_product;
use knnect::umap::{default_epochs, Params, Umap};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Ints<'py> = PyReadonlyArray1<'py, u32>;
type Floats<'py> = PyReadonlyArray1<'py, f32>;
type Array<'py, T> = Bound<'py, PyArray1<T>>;

fn table<'a>(indptr: &'a Ints, indices: &'a Ints, values: &'a Floats) -> PyResult<Rows<'a>> {
    Ok(Rows { indptr: indptr.as_slice()?, indices: indices.as_slice()?, values: values.as_slice()? })
}

/// Runs without holding up other Python threads, on the given number of cores or all.
fn run<T: Send>(py: Python, threads: Option<usize>, f: impl FnOnce() -> T + Send) -> PyResult<T> {
    let Some(threads) = threads else { return Ok(py.detach(f)) };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    let pool = pool.map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(py.detach(|| pool.install(f)))
}

#[pyfunction]
fn neighbors<'py>(
    py: Python<'py>, indptr: Ints, indices: Ints, values: Floats, cols: usize, k: usize, metric: u32,
    groups: Ints, n_groups: usize, threads: Option<usize>,
) -> PyResult<(Array<'py, i32>, Array<'py, f32>)> {
    let (rows, groups) = (table(&indptr, &indices, &values)?, groups.as_slice()?);
    let (indices, distances) =
        run(py, threads, || nn::neighbors(rows, cols, k, Metric::from_number(metric), groups, n_groups))?;
    // Missing neighbours, which are the largest number here, become -1.
    let indices: Vec<i32> = indices.into_iter().map(|i| i as i32).collect();
    Ok((indices.into_pyarray(py), distances.into_pyarray(py)))
}

#[pyfunction]
fn umap<'py>(
    py: Python<'py>, indices: Ints, distances: Floats, k: usize, start: Option<Floats>,
    mix: f32, min_dist: f32, spread: f32, epochs: Option<u32>, seed: u32, density: f32,
) -> PyResult<Array<'py, f32>> {
    let (idx, dist) = (indices.as_slice()?, distances.as_slice()?);
    let start = start.as_ref().map(|s| s.as_slice()).transpose()?;
    let epochs = epochs.unwrap_or_else(|| default_epochs(idx.len() / k, density));
    let p = Params { mix, min_dist, spread, epochs, seed, density };
    let mut u = py.detach(|| Umap::start_at(idx, dist, k, &p, start));
    // In parts, so that it can be interrupted.
    while py.detach(|| u.step(5)) < epochs {
        py.check_signals()?;
    }
    Ok(u.xy.into_pyarray(py))
}

fn as_scipy(py: Python, merges: Vec<Merge>) -> Array<f64> {
    let z: Vec<f64> = merges.into_iter().flat_map(|(a, b, d, s)| [a as f64, b as f64, d, s as f64]).collect();
    z.into_pyarray(py)
}

#[pyfunction]
fn average<'py>(py: Python<'py>, indices: Ints, distances: Floats, k: usize, far: f64) -> PyResult<Array<'py, f64>> {
    let (idx, dist) = (indices.as_slice()?, distances.as_slice()?);
    Ok(as_scipy(py, py.detach(|| linkage::average(idx, dist, k, far))))
}

#[pyfunction]
fn ward<'py>(
    py: Python<'py>, indptr: Ints, columns: Ints, values: Floats, cols: usize, indices: Ints, k: usize, unit: bool,
) -> PyResult<Array<'py, f64>> {
    let (rows, idx) = (table(&indptr, &columns, &values)?, indices.as_slice()?);
    Ok(as_scipy(py, py.detach(|| linkage::ward(rows, cols, idx, k, unit))))
}

type Csr<'py> = (Array<'py, u32>, Array<'py, u32>, Array<'py, f32>);

#[pyfunction]
fn two_hop<'py>(
    py: Python<'py>, a: (Ints, Ints, Floats), b: (Ints, Ints, Floats), cols: usize, keep: usize, threads: Option<usize>,
) -> PyResult<Csr<'py>> {
    let (a, b) = (table(&a.0, &a.1, &a.2)?, table(&b.0, &b.1, &b.2)?);
    let Some(t) = run(py, threads, || strongest_product(a, b, cols, keep))? else {
        return Err(PyValueError::new_err("The result has more than 2^32 values. Use a smaller `keep`."));
    };
    Ok((t.indptr.into_pyarray(py), t.indices.into_pyarray(py), t.values.into_pyarray(py)))
}

#[pymodule(gil_used = false)]
mod _knnect {
    #[pymodule_export]
    use super::{average, neighbors, two_hop, umap, ward};
}
