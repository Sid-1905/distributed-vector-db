from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest

from vectordb import BruteForceIndex, Metric


def numpy_reference_search(dataset: np.ndarray, ids: np.ndarray, query: np.ndarray, k: int, metric: Metric):
    """Pure NumPy ground-truth reference for verifying C++ results."""
    if metric == Metric.L2:
        dists = np.sum((dataset - query) ** 2, axis=1)
    else:
        dot = dataset @ query
        norms = np.linalg.norm(dataset, axis=1) * np.linalg.norm(query)
        sim = np.clip(dot / np.where(norms == 0, 1.0, norms), -1.0, 1.0)
        dists = 1.0 - sim

    top_idx = np.argsort(dists)[:k]
    return [(int(ids[i]), float(dists[i])) for i in top_idx]


@pytest.mark.parametrize("metric", [Metric.L2, Metric.COSINE])
def test_exact_match_with_numpy(metric):
    rng = np.random.default_rng(42)
    num_vectors, dim, k = 1000, 64, 10

    dataset = rng.uniform(-1.0, 1.0, size=(num_vectors, dim)).astype(np.float32)
    ids = np.arange(10000, 10000 + num_vectors, dtype=np.uint64)
    query = rng.uniform(-1.0, 1.0, size=(dim,)).astype(np.float32)

    index = BruteForceIndex(dim, metric)
    for vec_id, vec in zip(ids, dataset):
        index.insert(int(vec_id), vec)

    assert len(index) == num_vectors

    cpp_results = index.search(query, k)
    ref_results = numpy_reference_search(dataset, ids, query, k, metric)

    assert len(cpp_results) == k
    for cpp_res, (ref_id, ref_dist) in zip(cpp_results, ref_results):
        assert cpp_res.id == ref_id
        assert cpp_res.distance == pytest.approx(ref_dist, abs=1e-4)


def test_error_handling_on_invalid_arrays():
    index = BruteForceIndex(4, Metric.L2)
    valid = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    index.insert(1, valid)

    # Wrong dtype (float64 instead of float32)
    wrong_dtype = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    with pytest.raises(ValueError, match="float32"):
        index.insert(2, wrong_dtype)
    with pytest.raises(ValueError, match="float32"):
        index.search(wrong_dtype, 1)

    # Wrong shape (2D instead of 1D)
    wrong_shape = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="1D"):
        index.insert(3, wrong_shape)

    # Wrong vector dimension (length 3 instead of 4)
    wrong_dim = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="dimension"):
        index.insert(4, wrong_dim)
    with pytest.raises(ValueError, match="dimension"):
        index.search(wrong_dim, 1)

    # Non-contiguous array (sliced with step 2 -> stride != 1)
    non_contiguous = np.arange(8, dtype=np.float32)[::2]
    assert not non_contiguous.flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError, match="contiguous"):
        index.insert(5, non_contiguous)


def test_concurrent_multithreaded_search():
    rng = np.random.default_rng(123)
    num_vectors, dim, k = 1000, 64, 5

    dataset = rng.uniform(-1.0, 1.0, size=(num_vectors, dim)).astype(np.float32)
    index = BruteForceIndex(dim, Metric.L2)
    for i, vec in enumerate(dataset):
        index.insert(i, vec)

    # Create 20 different queries and run them across 8 threads simultaneously
    queries = [rng.uniform(-1.0, 1.0, size=(dim,)).astype(np.float32) for _ in range(20)]
    expected = [index.search(q, k) for q in queries]

    def worker(q):
        return index.search(q, k)

    with ThreadPoolExecutor(max_workers=8) as pool:
        threaded_results = list(pool.map(worker, queries))

    for res, exp in zip(threaded_results, expected):
        assert [r.id for r in res] == [e.id for e in exp]