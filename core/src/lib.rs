//! Neighbours, layouts and dendrograms for large sparse tables.
//!
//! Tables are sparse rows ([`knn::Rows`]). Nothing here ever holds the distances between
//! all pairs of rows.

pub mod knn;
pub mod linkage;
pub mod neighbors;
pub mod pca;
pub mod tsne;
pub mod two_hop;
pub mod umap;
