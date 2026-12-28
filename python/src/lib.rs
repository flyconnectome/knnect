use pyo3::prelude::*;
#[pymodule(gil_used = false)]
fn _knnect(_m: &Bound<PyModule>) -> PyResult<()> { Ok(()) }
