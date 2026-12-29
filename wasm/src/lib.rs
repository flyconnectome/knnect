//! Functions called from JavaScript (see `src/compute/wasm.ts`).
//!
//! The caller allocates with `bc_alloc`, fills the memory, calls, reads the results and
//! frees. Lengths are in elements, not bytes. The `bc_` prefix matters: a function
//! exported as plain `free` replaces the system one in native builds and hangs the tests.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use knnect::{
    knn::{Metric, Rows, Shard},
    pca::pca,
    tsne::Forces,
    umap::{Params, Umap},
};
use std::alloc::{alloc as raw_alloc, dealloc, Layout};
use std::slice::{from_raw_parts, from_raw_parts_mut};

fn layout(bytes: usize) -> Layout {
    Layout::from_size_align(bytes.max(8), 8).unwrap()
}

/// Returns null when memory runs out.
#[no_mangle]
pub extern "C" fn bc_alloc(bytes: usize) -> *mut u8 {
    unsafe { raw_alloc(layout(bytes)) }
}

#[no_mangle]
pub unsafe extern "C" fn bc_free(ptr: *mut u8, bytes: usize) {
    dealloc(ptr, layout(bytes))
}

unsafe fn table<'a>(indptr: *const u32, indices: *const u32, values: *const f32, rows: usize) -> Rows<'a> {
    let indptr = from_raw_parts(indptr, rows + 1);
    let nnz = indptr[rows] as usize;
    Rows { indptr, indices: from_raw_parts(indices, nnz), values: from_raw_parts(values, nnz) }
}

/// `shift` is null, or has one value per column.
#[no_mangle]
pub unsafe extern "C" fn shard_new(
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    cols: usize,
    metric: u32,
    shift: *const f32,
    width: usize,
) -> *mut Shard {
    let shift = if shift.is_null() { &[] } else { from_raw_parts(shift, cols) };
    let rows = table(indptr, indices, values, rows);
    Box::into_raw(Box::new(Shard::new(rows, cols, Metric::from_number(metric), shift, width)))
}

#[no_mangle]
pub unsafe extern "C" fn shard_query(
    shard: *const Shard,
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    k: usize,
    offset: usize,
    query_offset: usize,
    out_idx: *mut u32,
    out_dist: *mut f32,
) {
    (*shard).query(
        table(indptr, indices, values, rows),
        k,
        offset,
        query_offset,
        from_raw_parts_mut(out_idx, rows * k),
        from_raw_parts_mut(out_dist, rows * k),
    )
}

#[no_mangle]
pub unsafe extern "C" fn shard_groups(shard: *mut Shard, group: *const u32, core: *const f32, n: usize) {
    (*shard).set_groups(from_raw_parts(group, n), from_raw_parts(core, n))
}

#[no_mangle]
pub unsafe extern "C" fn shard_outside(
    shard: *const Shard,
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    offset: usize,
    group: *const u32,
    core: *const f32,
    out_idx: *mut u32,
    out_dist: *mut f32,
) {
    (*shard).outside(
        table(indptr, indices, values, rows),
        offset,
        from_raw_parts(group, rows),
        from_raw_parts(core, rows),
        from_raw_parts_mut(out_idx, rows),
        from_raw_parts_mut(out_dist, rows),
    )
}

/// `out` must be filled with zeros.
#[no_mangle]
pub unsafe extern "C" fn shard_sums(
    shard: *const Shard,
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    groups: usize,
    out: *mut f64,
) {
    (*shard).sums(table(indptr, indices, values, rows), groups, from_raw_parts_mut(out, rows * groups))
}

#[no_mangle]
pub unsafe extern "C" fn shard_all(
    shard: *const Shard,
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    out: *mut f32,
) {
    let shard = &*shard;
    shard.all(table(indptr, indices, values, rows), from_raw_parts_mut(out, rows * shard.len()))
}

#[no_mangle]
pub unsafe extern "C" fn pca_scores(
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    cols: usize,
    k: usize,
    seed: u32,
    out: *mut f32,
) {
    let scores = pca(table(indptr, indices, values, rows), cols, k, seed);
    from_raw_parts_mut(out, rows * k).copy_from_slice(&scores)
}

#[no_mangle]
pub unsafe extern "C" fn forces_new(
    from: usize,
    ptr: *const u32,
    to: *const u32,
    p: *const f32,
    rows: usize,
) -> *mut Forces {
    let ptr = from_raw_parts(ptr, rows + 1);
    let links = ptr[rows] as usize;
    Box::into_raw(Box::new(Forces::new(from, ptr, from_raw_parts(to, links), from_raw_parts(p, links))))
}

#[no_mangle]
pub unsafe extern "C" fn forces_at(f: *mut Forces, xy: *const f32, n: usize, out: *mut f32, rows: usize) -> f64 {
    (*f).at(from_raw_parts(xy, 2 * n), from_raw_parts_mut(out, 4 * rows))
}

/// `start` is null, or has x and y of each point in turn, to start from.
#[no_mangle]
pub unsafe extern "C" fn umap_new(
    idx: *const u32,
    dist: *const f32,
    n: usize,
    k: usize,
    mix: f32,
    min_dist: f32,
    spread: f32,
    epochs: u32,
    seed: u32,
    density: f32,
    start: *const f32,
) -> *mut Umap {
    let p = Params {
        mix,
        min_dist,
        spread,
        epochs,
        seed,
        density,
    };
    let start = (!start.is_null()).then(|| from_raw_parts(start, 2 * n));
    Box::into_raw(Box::new(Umap::start_at(
        from_raw_parts(idx, n * k),
        from_raw_parts(dist, n * k),
        k,
        &p,
        start,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn umap_step(u: *mut Umap, epochs: u32) -> u32 {
    (*u).step(epochs)
}

#[no_mangle]
pub unsafe extern "C" fn umap_positions(u: *const Umap) -> *const f32 {
    (*u).xy.as_ptr()
}
