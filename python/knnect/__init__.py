"""Neighbours, layouts and dendrograms for large sparse tables.

Everything starts from the nearest neighbours of each row. The distances between all pairs of
rows are never held in memory.

>>> import knnect
>>> indices, distances = knnect.neighbors(X, k=15)       # X: sparse, one row per item
>>> xy = knnect.umap(indices, distances)                 # a layout
>>> Z = knnect.ward(X, indices)                          # a dendrogram, as in SciPy

Neighbours are given as two arrays with one row per item, nearest first: the row numbers of the
neighbours (-1 where there is none) and their distances.
"""

import warnings
from importlib.metadata import version

import numpy as np
import scipy.sparse as sp

from . import _knnect

__version__ = version("knnect")
__all__ = ["average", "neighbors", "two_hop", "umap", "ward"]

# In the order of `Metric` in core/src/knn.rs
METRICS = ("euclidean", "cosine", "cityblock", "correlation", "chebyshev")
# Dendrograms take minutes if a row is a neighbour of more rows than this
MANY = 10_000


def neighbors(X, k=15, *, metric="cosine", groups=None, threads=None):
    """Find the exact nearest neighbours of each row.

    Parameters
    ----------
    X :         (n, m) sparse matrix, array or DataFrame
    k :         int
                Number of neighbours, not counting the row itself.
    metric :    "cosine" | "euclidean" | "cityblock" | "correlation" | "chebyshev"
                With "cosine" and "correlation", rows without values are 1 away from all others.
    groups :    (n, ) array, optional
                The group of each row, such as the dataset it comes from. If given, finds `k`
                neighbours in *every* group, so `k` times the number of groups. Without this,
                neighbours may all be from the same group if groups differ systematically.
    threads :   int, optional
                Number of processor cores to use. All by default.

    Returns
    -------
    indices :   (n, k) array of int32
                Row numbers of the neighbours, nearest first. -1 where there is none. Of equally
                near rows, those that follow the row are chosen, starting over after the last.
    distances : (n, k) array of float32
                Infinite where there is no neighbour.
    """
    if metric not in METRICS:
        raise ValueError(f"`metric` must be one of {', '.join(METRICS)}, not {metric!r}.")
    k = _positive(k, "k")
    X = _rows(X)
    n = X.shape[0]
    names, codes = np.unique(np.zeros(n) if groups is None else np.asarray(groups), return_inverse=True)
    if codes.shape != (n,):
        raise ValueError(f"`groups` must have one value for each of the {n:,} rows.")
    width = k * max(len(names), 1)
    if n * width >= 2**32:
        raise ValueError(
            f"The result can have up to 2^32 places, but {n:,} rows with {k:,} neighbours in each of "
            f"{len(names):,} groups need more. Use a smaller `k` or fewer `groups`."
        )
    used, _ = _used_columns(X)
    indices, distances = _knnect.neighbors(
        _parts(used), used.shape[1], X.shape[1], k, METRICS.index(metric),
        codes.astype(np.uint32), len(names), _positive_or_none(threads, "threads"),
    )
    return indices.reshape(n, width), distances.reshape(n, width)


def umap(
    indices, distances, *, init=None, min_dist=0.1, spread=1.0, epochs=None, seed=42, density=0.0, mix=1.0
):
    """Calculate a layout in two dimensions from nearest neighbours.

    Follows umap-learn. Layouts are of the same quality, but not identical. The same input and
    seed always give the same layout.

    Parameters
    ----------
    indices, distances : (n, k) arrays
                As returned by `neighbors`.
    init :      (n, 2) array, optional
                Positions to start from. Use another layout of the same rows to get one that can
                be compared with it. By default, starts from the large-scale structure.
    min_dist, spread : float
                How tightly points are packed, as in umap-learn. `min_dist` can be up to `spread`.
    epochs :    int, optional
                Number of rounds. By default 500 for up to 10,000 rows and 200 for more, and 200
                more with `density`.
    seed :      int
    density :   float
                How strongly to keep differences in density (densMAP). umap-learn uses 2.
    mix :       float
                How to combine "i lists j as a neighbour" with the reverse: 1 if either is enough,
                as in umap-learn, and 0 if both are needed. bigclust uses 0.5.

    Returns
    -------
    (n, 2) array of float32
    """
    indices, distances = _graph(indices, distances)
    n, k = indices.shape
    if init is not None:
        init = np.asarray(init, dtype=np.float32)
        if init.shape != (n, 2) or not np.isfinite(init).all():
            raise ValueError(f"`init` must have two finite values for each of the {n:,} rows.")
        init = init.ravel()
    if not (0 <= min_dist <= spread and 0 < spread < np.inf):
        raise ValueError("`spread` must be a number above 0, and `min_dist` from 0 to `spread`.")
    if not (0 <= density < np.inf and 0 <= mix <= 1):
        raise ValueError("`density` must be a number of 0 or more, and `mix` from 0 to 1.")
    xy = _knnect.umap(
        indices.ravel(), distances.ravel(), k, init, mix, min_dist, spread,
        _positive_or_none(epochs, "epochs"), seed, density,
    )
    return xy.reshape(n, 2)


def ward(X, indices, *, metric="cosine"):
    """Build a dendrogram with Ward's method, joining only clusters linked by neighbours.

    Heights are exact. If every pair of rows is linked, the result is that of SciPy. As not all
    pairs are considered, a merge can be closer than the one before it. It then gets the height
    of the one before.

    Clusters without any links between them are joined at the top, the largest first.

    Slow if a single row is a neighbour of most others, which gives a warning.

    Parameters
    ----------
    X :         (n, m) sparse matrix, array or DataFrame
    indices :   (n, k) array
                As returned by `neighbors`.
    metric :    "cosine" | "euclidean"
                Ward's method needs Euclidean distances. With "cosine", rows are scaled to length
                1 first, where the squared Euclidean distance is twice the cosine distance. Rows
                without values then count as unrelated to all others.

    Returns
    -------
    (n - 1, 4) array
                A linkage as used by `scipy.cluster.hierarchy`.
    """
    if metric not in ("cosine", "euclidean"):
        raise ValueError(f"`metric` must be cosine or euclidean, not {metric!r}.")
    X, _ = _used_columns(_rows(X))
    indices, _ = _graph(indices)
    if len(indices) != X.shape[0]:
        raise ValueError(f"`X` has {X.shape[0]:,} rows, but `indices` has {len(indices):,}.")
    _warn_if_slow(indices)
    Z = _knnect.ward(_parts(X), X.shape[1], indices.ravel(), indices.shape[1], metric == "cosine")
    return Z.reshape(-1, 4)


def average(indices, distances, *, far=1.0):
    """Build a dendrogram with average linkage, from nearest neighbours alone.

    The distance between two clusters is the average over all pairs of their members, where
    pairs that are not neighbours count as `far` apart.

    Slow if a single row is a neighbour of most others, which gives a warning.

    Parameters
    ----------
    indices, distances : (n, k) arrays
                As returned by `neighbors`, or from elsewhere, such as NBLAST. If two rows list
                each other with different distances, the smaller one counts.
    far :       float
                Distance of pairs that are not neighbours. Should be the distance of unrelated
                rows: 1 for cosine distances between rows without negative values. Larger
                distances count as this.

    Returns
    -------
    (n - 1, 4) array
                A linkage as used by `scipy.cluster.hierarchy`. Clusters without any links
                between them are joined at `far`.
    """
    if not (np.isfinite(far) and far > 0):
        raise ValueError("`far` must be a number above 0.")
    indices, distances = _graph(indices, distances)
    _warn_if_slow(indices)
    return _knnect.average(indices.ravel(), distances.ravel(), indices.shape[1], far).reshape(-1, 4)


def two_hop(A, B=None, *, keep=100, threads=None):
    """Connections over one stop in between: the matrix product `A @ B`.

    Keeps the `keep` strongest connections of each row while calculating. The full product of a
    connectome with itself is often too large to hold, although nearly all values are tiny.

    Stops are matched by position. If both tables are DataFrames, their labels must agree.

    Parameters
    ----------
    A :         (n, s) sparse matrix, array or DataFrame
                Weights from rows to stops. Must not be negative.
    B :         (s, m) sparse matrix, array or DataFrame, optional
                Weights from stops to columns. Must not be negative. `A` by default, which then
                needs as many rows as columns. Use `two_hop(A.T)` for the other direction.
    keep :      int
                Of equally strong connections, those to the first columns are kept.
    threads :   int, optional
                Number of processor cores to use. All by default.

    Returns
    -------
    (n, m) scipy.sparse.csr_matrix of float32
    """
    onward = A if B is None else B
    if hasattr(A, "columns") and hasattr(onward, "index") and not A.columns.equals(onward.index):
        raise ValueError(
            "The columns of `A` must have the same labels as the rows to go on from, in the same order. "
            "Reorder them with `.reindex`, or use `.to_numpy()` to match them by position."
        )
    A = _rows(A)
    B = A if B is None else _rows(B)
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"`A` has {A.shape[1]:,} columns, but there are {B.shape[0]:,} rows to go on from.")
    if any(X.nnz and X.data.min() < 0 for X in (A, B)):
        raise ValueError("Weights must not be negative.")
    shape = A.shape[0], B.shape[1]
    B, columns = _used_columns(B)
    indptr, indices, values = _knnect.two_hop(
        _parts(A), _parts(B), B.shape[1], _positive(keep, "keep"),
        _positive_or_none(threads, "threads"),
    )
    if columns is not None:
        indices = columns[indices]
    return sp.csr_matrix((values, indices, indptr), shape=shape)


def _rows(X):
    """Anything that looks like a table as sparse rows of float32, without changing it."""
    if hasattr(X, "dtypes"):  # a DataFrame, of which the columns may be sparse
        is_sparse = all(str(t).startswith("Sparse") for t in X.dtypes)
        X = X.sparse.to_coo() if is_sparse and X.shape[1] else X.to_numpy()
    X = sp.csr_matrix(X, dtype=np.float32)
    if not X.has_canonical_format:
        X = X.copy()
        X.sum_duplicates()
    if not np.isfinite(X.data).all():
        raise ValueError("The table has values that are missing or infinite.")
    if max(X.nnz, X.shape[0]) >= 2**32:
        raise ValueError("Tables can have up to 2^32 rows and values.")
    return X


def _used_columns(X):
    """Leave out columns without values if there are many, as each one takes up memory.

    Columns may be numbered by IDs, of which there can be far more than memory has room for.
    Returns the table and the numbers of the columns that are left, or None for all.
    """
    if X.shape[1] <= X.nnz:
        return X, None
    columns, indices = np.unique(X.indices, return_inverse=True)
    return sp.csr_matrix((X.data, indices, X.indptr), shape=(X.shape[0], len(columns))), columns


def _parts(X):
    # Rust needs values that follow each other in memory, which those of SciPy may not
    return X.indptr.astype(np.uint32), X.indices.astype(np.uint32), np.ascontiguousarray(X.data)


def _graph(indices, distances=None):
    """Neighbours as arrays of uint32 (missing ones are the largest number) and float32."""
    indices = np.asarray(indices)
    if indices.ndim != 2 or indices.shape[1] == 0 or indices.dtype.kind not in "iu":
        raise ValueError("`indices` must be a table of whole numbers with one row per item.")
    n = len(indices)
    if indices.size and (indices.min() < -1 or indices.max() >= n):
        raise ValueError(f"`indices` must be row numbers from 0 to {n - 1:,}, or -1 for none.")
    missing = indices == -1
    if distances is not None:
        distances = np.asarray(distances, dtype=np.float32)
        if distances.shape != indices.shape:
            raise ValueError("`indices` and `distances` must have the same shape.")
        if not (distances[~missing] >= 0).all():
            raise ValueError("`distances` must be numbers that are not negative.")
        missing |= np.isinf(distances)
    indices = indices.astype(np.uint32)
    indices[missing] = 2**32 - 1
    return indices, distances


def _warn_if_slow(indices):
    most = np.bincount(indices[indices != 2**32 - 1]).max(initial=0)
    if most > MANY:
        warnings.warn(
            f"One row is a neighbour of {most:,} others, so this can take minutes. Such rows often "
            "have hardly any values, and leaving them out helps.",
            stacklevel=3,
        )


def _positive(value, name):
    if int(value) != value or value < 1:
        raise ValueError(f"`{name}` must be a whole number above 0, not {value!r}.")
    return int(value)


def _positive_or_none(value, name):
    return None if value is None else _positive(value, name)
