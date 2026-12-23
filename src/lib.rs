//! Heavy computation for bigclust-web.
//!
//! The WebAssembly interface (`ffi`) is plain functions over pointers, so no binding
//! generator is needed. The modules behind it are ordinary Rust and tested natively.

pub mod ffi;
pub mod knn;
pub mod pca;
pub mod tsne;
pub mod umap;
