//! Functions called from JavaScript (see `src/compute/wasm.ts`).
//!
//! The caller allocates with `bc_alloc`, fills the memory, calls, reads the results and
//! frees. Lengths are in elements, not bytes. The `bc_` prefix matters: a function
//! exported as plain `free` replaces the system one in native builds and hangs the tests.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use crate::{
    knn::Shard,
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

#[no_mangle]
pub unsafe extern "C" fn shard_new(
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    nnz: usize,
    cols: usize,
) -> *mut Shard {
    Box::into_raw(Box::new(Shard::new(
        from_raw_parts(indptr, rows + 1),
        from_raw_parts(indices, nnz),
        from_raw_parts(values, nnz),
        cols,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn shard_query(
    shard: *const Shard,
    indptr: *const u32,
    indices: *const u32,
    values: *const f32,
    rows: usize,
    nnz: usize,
    k: usize,
    offset: usize,
    query_offset: usize,
    out_idx: *mut u32,
    out_dist: *mut f32,
) {
    (*shard).query(
        from_raw_parts(indptr, rows + 1),
        from_raw_parts(indices, nnz),
        from_raw_parts(values, nnz),
        k,
        offset,
        query_offset,
        from_raw_parts_mut(out_idx, rows * k),
        from_raw_parts_mut(out_dist, rows * k),
    )
}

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
) -> *mut Umap {
    let p = Params {
        mix,
        min_dist,
        spread,
        epochs,
        seed,
    };
    Box::into_raw(Box::new(Umap::new(
        from_raw_parts(idx, n * k),
        from_raw_parts(dist, n * k),
        k,
        &p,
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
