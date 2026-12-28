"""Compared with scikit-learn and SciPy, which calculate the same from full tables."""

import multiprocessing
import sys
import time
import warnings

import knnect
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, is_valid_linkage, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score


def table(n=300, m=80, seed=0):
    """Sparse counts, with columns that are filled to different degrees."""
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 30, size=(n, m)) * (rng.random((n, m)) < np.linspace(0.01, 0.6, m))
    x[:, 0] += 1  # no empty rows
    return x.astype(np.float32)


@pytest.fixture(scope="module")
def planted():
    """20 types of 15 rows each, and their types."""
    rng = np.random.default_rng(1)
    types = np.repeat(np.arange(20), 15)
    centers = rng.integers(0, 40, size=(20, 100)) * (rng.random((20, 100)) < 0.2)
    return rng.poisson(centers[types]).astype(np.float32) + (rng.random((300, 100)) < 0.02), types


def everyone(n):
    """Every row as a neighbour of every other."""
    return np.array([[j for j in range(n) if j != i] for i in range(n)])


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "cityblock", "correlation", "chebyshev"])
def test_neighbors(metric):
    x = table()
    d = squareform(pdist(x.astype(float), metric))
    np.fill_diagonal(d, np.inf)
    indices, distances = knnect.neighbors(sp.csr_matrix(x), k=7, metric=metric)
    np.testing.assert_allclose(distances, np.sort(d, axis=1)[:, :7], atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(np.take_along_axis(d, indices, axis=1), distances, atol=2e-5, rtol=1e-5)


def test_neighbors_in_every_group():
    x, k = table(), 4
    groups = np.array(["b", "a", "c"])[np.random.default_rng(0).integers(0, 3, len(x))]
    indices, distances = knnect.neighbors(x, k=k, groups=groups)
    assert indices.shape == (300, 12)
    assert (np.diff(distances, axis=1) >= 0).all()
    d = squareform(pdist(x.astype(float), "cosine"))
    np.fill_diagonal(d, np.inf)
    for name in "abc":
        assert ((groups[indices] == name).sum(axis=1) == k).all()
        want = np.sort(d[:, groups == name], axis=1)[:, :k]
        found = np.sort(np.where(groups[indices] == name, distances, np.inf), axis=1)[:, :k]
        np.testing.assert_allclose(found, want, atol=1e-5)


def test_too_few_neighbors():
    indices, distances = knnect.neighbors(table(4), k=5, groups=[0, 0, 0, 1])
    assert ((indices == -1).sum(axis=1) == 7).all()
    assert np.isinf(distances[indices == -1]).all() and np.isfinite(distances[indices != -1]).all()
    assert (indices[:, -1] == -1).all()  # missing ones are last


def test_result_does_not_depend_on_threads():
    x = np.repeat(table(500), 3, axis=0)  # many ties
    one, all_ = knnect.neighbors(x, threads=1), knnect.neighbors(x)
    np.testing.assert_array_equal(one[0], all_[0])
    np.testing.assert_array_equal(one[1], all_[1])
    assert (all_[0][:3, :2] == [[1, 2], [0, 2], [0, 1]]).all()


def test_kinds_of_tables():
    x = table()
    want = knnect.neighbors(x)[1]
    for other in (sp.csc_matrix(x), sp.coo_array(x), pd.DataFrame(x), pd.DataFrame.sparse.from_spmatrix(sp.csr_matrix(x)), x.astype(np.uint16)):
        np.testing.assert_array_equal(knnect.neighbors(other)[1], want)


def assert_same_tree(Z, want):
    np.testing.assert_allclose(Z[:, 2], want[:, 2], rtol=1e-4)
    for t in (5, 20, 60):
        assert adjusted_rand_score(fcluster(Z, t, "maxclust"), fcluster(want, t, "maxclust")) == 1


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_ward_is_that_of_scipy_if_all_are_linked(metric):
    x = table(120).astype(float)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True) if metric == "cosine" else x
    want = linkage(unit, "ward")
    Z = knnect.ward(x, everyone(120), metric=metric)
    assert_same_tree(Z, want)


def test_average_is_that_of_scipy_if_all_are_linked():
    x = table(120).astype(float)
    d = squareform(pdist(x, "cosine"))
    idx = everyone(120)
    want = linkage(squareform(d, checks=False), "average")
    Z = knnect.average(idx, np.take_along_axis(d, idx, axis=1))
    assert_same_tree(Z, want)


def test_average_counts_missing_pairs_as_far():
    # 0-1 are close, 1-2 less so, and 0-2 are not linked
    Z = knnect.average(np.array([[1], [2], [1]]), np.array([[0.1], [0.4], [0.4]]))
    np.testing.assert_allclose(Z, [[0, 1, 0.1, 2], [2, 3, (0.4 + 1) / 2, 3]], rtol=1e-6)


@pytest.mark.parametrize("method", ["ward", "average"])
def test_dendrograms_from_few_neighbors(planted, method):
    x, types = planted
    indices, distances = knnect.neighbors(x, k=6)  # links only within types, or few others
    Z = knnect.ward(x, indices) if method == "ward" else knnect.average(indices, distances)
    assert is_valid_linkage(Z) and Z[-1, 3] == 300
    assert (np.diff(Z[:, 2]) >= 0).all()
    assert (Z[:, 0] < Z[:, 1]).all()
    assert adjusted_rand_score(types, fcluster(Z, 20, "maxclust")) == 1


@pytest.mark.parametrize("missing", [np.array([[-1], [-1], [-1]]), np.array([[1], [0], [-1]])])
def test_dendrograms_without_links(missing):
    x = np.eye(3)
    for Z in (knnect.ward(x, missing), knnect.average(missing, np.where(missing < 0, np.inf, 0.5))):
        assert is_valid_linkage(Z) and Z[-1, 3] == 3
    np.testing.assert_allclose(knnect.ward(x, missing)[:, 2], linkage(x, "ward")[:, 2])


def test_umap(planted):
    x, types = planted
    graph = knnect.neighbors(x, k=10)
    xy = knnect.umap(*graph)
    assert xy.shape == (300, 2) and np.isfinite(xy).all()
    near = np.argsort(squareform(pdist(xy)), axis=1)[:, 1:6]
    assert (types[near] == types[:, None]).mean() > 0.95
    np.testing.assert_array_equal(xy, knnect.umap(*graph))


def test_umap_follows_given_positions(planted):
    x, types = planted
    graph = knnect.neighbors(x, k=10)
    for direction in (1, -1):  # a mirrored start gives a mirrored layout
        xy = knnect.umap(*graph, init=np.c_[direction * types * 100.0, np.zeros(300)])
        middle = [xy[types == t, 0].mean() for t in range(20)]
        assert direction * np.corrcoef(middle, np.arange(20))[0, 1] > 0.7


def test_two_hop():
    A = sp.random(200, 200, density=0.1, random_state=0, format="csr", dtype=np.float32)
    full = (A @ A).toarray()
    np.testing.assert_allclose(knnect.two_hop(A, keep=200).toarray(), full, rtol=1e-5)
    top = knnect.two_hop(A, keep=5)
    assert (np.diff(top.indptr) <= 5).all()
    np.testing.assert_allclose(np.sort(top.toarray(), axis=1)[:, -5:], np.sort(full, axis=1)[:, -5:], rtol=1e-5)


def test_two_hop_through_other_stops():
    rng = np.random.default_rng(0)
    A, B = (sp.random(*shape, density=0.2, random_state=rng, format="csr", dtype=np.float32) for shape in ((30, 80), (80, 50)))
    np.testing.assert_allclose(knnect.two_hop(A, B, keep=50).toarray(), (A @ B).toarray(), rtol=1e-5)


def test_umap_takes_neighbors_in_any_order(planted):
    indices, distances = knnect.neighbors(planted[0], k=10)
    backwards = indices[:, ::-1], distances[:, ::-1]
    np.testing.assert_array_equal(knnect.umap(*backwards, epochs=20), knnect.umap(indices, distances, epochs=20))


def test_input_is_not_changed():
    x = sp.csr_matrix((np.ones(3), np.array([1, 0, 0]), np.array([0, 2, 3])), shape=(2, 2))
    before = x.data.copy(), x.indices.copy()
    knnect.neighbors(x, k=1)
    np.testing.assert_array_equal(x.data, before[0])
    np.testing.assert_array_equal(x.indices, before[1])


def test_columns_numbered_by_ids():
    ids = np.array([720575940600000001, 720575940600000002, 720575940600000001, 5])
    x = sp.csr_matrix((np.ones(4), ids, [0, 2, 3, 4]), shape=(3, 2**60))
    small = np.array([[0, 1, 1], [0, 1, 0], [1, 0, 0]])
    for metric in ("cosine", "euclidean"):
        np.testing.assert_allclose(knnect.neighbors(x, k=2, metric=metric)[1], knnect.neighbors(small, k=2, metric=metric)[1])
    np.testing.assert_allclose(knnect.ward(x, everyone(3)), knnect.ward(small, everyone(3)))
    hops = knnect.two_hop(np.eye(3), x)
    assert hops.shape == x.shape and (hops != x).nnz == 0


def test_columns_without_values_count_for_the_correlation():
    x = np.zeros((4, 1000))
    x[np.arange(4), [3, 3, 500, 999]] = 1
    x[:, 7] = [1, 2, 3, 4]
    d = squareform(pdist(x, "correlation")) + np.diag([np.inf] * 4)
    np.testing.assert_allclose(knnect.neighbors(x, k=3, metric="correlation")[1], np.sort(d, axis=1)[:, :3], atol=1e-6)


def test_values_with_gaps_in_memory():
    values = np.arange(1, 9, dtype=np.float32)[::2]
    x = sp.csr_matrix((values, np.array([0, 1, 0, 1]), np.array([0, 2, 4])), shape=(2, 2))
    assert not x.data.flags.c_contiguous
    for result in (knnect.neighbors(x, k=1)[1], knnect.ward(x, everyone(2)), knnect.two_hop(x).data):
        assert np.isfinite(result).all()


def test_empty_rows_are_unrelated_in_ward():
    x = np.array([[1, 0], [0, 1], [0, 0], [0, 0]])
    want = linkage(np.eye(4), "ward")
    np.testing.assert_allclose(knnect.ward(x, everyone(4))[:, 2], want[:, 2])


@pytest.mark.parametrize("value", [0, 1])
def test_many_equal_rows(value):
    # They must not all have the same neighbours, which would make dendrograms very slow
    x = np.vstack([table(300), np.full((20_000, 80), value)])
    indices, distances = knnect.neighbors(x, k=10)
    assert np.bincount(indices.ravel()).max() < 200
    start = time.time()
    for Z in (knnect.ward(x, indices), knnect.average(indices, distances)):
        assert is_valid_linkage(Z)
    assert time.time() - start < 20  # takes well below 1 s


@pytest.mark.parametrize("mix", [1.0, 0.0])
def test_umap_without_links(mix):
    # With `mix=0`, only neighbours that list each other are linked, and here none do
    indices = np.array([[1], [2], [0]]) if mix == 0 else np.full((3, 1), -1)
    assert np.isfinite(knnect.umap(indices, np.ones((3, 1)), mix=mix)).all()
    assert np.isfinite(knnect.umap([[-1]], [[np.inf]])).all()


@pytest.mark.parametrize("settings", [{"min_dist": 2}, {"spread": np.inf}, {"density": np.inf}])
def test_umap_settings_without_a_layout(settings):
    with pytest.raises(ValueError, match="must be"):
        knnect.umap(*knnect.neighbors(table()), **settings)


def test_two_hop_checks_labels():
    A = pd.DataFrame([[0, 1], [2, 0]], index=["a", "b"], columns=["a", "b"])
    np.testing.assert_array_equal(knnect.two_hop(A).toarray(), A @ A)
    for tables in ([A[["b", "a"]]], [A, A.loc[["b", "a"]]]):
        with pytest.raises(ValueError, match="same labels"):
            knnect.two_hop(*tables)
    # Without labels, they are matched by position
    np.testing.assert_array_equal(knnect.two_hop(A, A.to_numpy()).toarray(), A @ A)


def test_warns_if_a_row_is_near_most_others(monkeypatch):
    x = table()
    i, d = np.zeros((300, 1), dtype=int), np.full((300, 1), 0.5)
    i[0] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        knnect.ward(x, i)
    monkeypatch.setattr(knnect, "MANY", 200)
    for build in (lambda: knnect.ward(x, i), lambda: knnect.average(i, d)):
        with pytest.warns(UserWarning, match="neighbour of 299 others"):
            build()


def test_table_without_rows():
    indices, distances = knnect.neighbors(np.zeros((0, 5)), k=3)
    assert indices.shape == distances.shape == (0, 3)


@pytest.mark.skipif(sys.platform == "win32", reason="has no fork")
@pytest.mark.filterwarnings("ignore:.*fork.*")
def test_in_a_forked_process():
    x = table(100)
    knnect.neighbors(x)  # starts threads, which the other process does not have
    process = multiprocessing.get_context("fork").Process(target=knnect.neighbors, args=(x,))
    process.start()
    process.join(20)
    stuck = process.is_alive()
    process.kill()
    assert not stuck and process.exitcode == 0


@pytest.mark.parametrize(
    "call",
    [
        lambda x, i, d: knnect.neighbors(x, k=0),
        lambda x, i, d: knnect.neighbors(x, k=10**12),
        lambda x, i, d: knnect.neighbors(x, metric="manhattan"),
        lambda x, i, d: knnect.neighbors(x, groups=[1, 2]),
        lambda x, i, d: knnect.neighbors(np.where(x > 25, np.nan, x)),
        lambda x, i, d: knnect.ward(x[:-1], i),
        lambda x, i, d: knnect.ward(x, i + 1000),
        lambda x, i, d: knnect.average(i, d[:, 1:]),
        lambda x, i, d: knnect.average(i, d, far=np.inf),
        lambda x, i, d: knnect.umap(i, -d),
        lambda x, i, d: knnect.umap(i, d, init=np.zeros((3, 2))),
        lambda x, i, d: knnect.two_hop(x),
        lambda x, i, d: knnect.two_hop(-np.eye(3)),
    ],
)
def test_wrong_input(call):
    x = table(50)
    with pytest.raises(ValueError):
        call(x, *knnect.neighbors(x, k=3))
