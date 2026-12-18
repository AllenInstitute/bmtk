"""Host sorting helpers equal the NumPy operations they replace, including the threaded paths."""

import numpy as np
import pytest

from bmtk.simulator.dpointnet import host_sort


@pytest.fixture(params=[False, True], ids=["numpy", "threaded"])
def threaded(request, monkeypatch):
    if request.param:
        monkeypatch.setattr(host_sort, "_PARALLEL_MIN", 16)
    return request.param


def _keys(rng, n):
    return {
        "uint32_rows": rng.integers(0, 50_000, n).astype(np.uint32),
        "int64_wide": rng.integers(0, 2**40, n).astype(np.int64),
        "uint64_pairs": rng.integers(0, 3000, n).astype(np.uint64) * np.uint64(3000) + rng.integers(0, 3000, n).astype(np.uint64),
        "skewed": np.concatenate([np.zeros(n // 2, np.int64), rng.integers(0, 7, n - n // 2)]),
        "small": rng.integers(0, 600, n).astype(np.int64),
        "uint16": rng.integers(0, 65535, n).astype(np.uint16),
    }


@pytest.mark.parametrize("n", [0, 1, 1000, 200_003])
def test_stable_argsort_and_unique_equal_numpy(threaded, n):
    rng = np.random.default_rng(n)
    for name, keys in _keys(rng, n).items():
        np.testing.assert_array_equal(host_sort.stable_argsort(keys, threads=3),
                                      np.argsort(keys, kind="stable"), err_msg=name)
        unique, inverse = np.unique(keys, return_inverse=True)
        got_unique, got_inverse = host_sort.unique_inverse(keys, threads=3)
        assert got_unique.dtype == unique.dtype, name
        np.testing.assert_array_equal(got_unique, unique, err_msg=name)
        np.testing.assert_array_equal(got_inverse, inverse.reshape(-1), err_msg=name)
        np.testing.assert_array_equal(host_sort.unique_values(keys), unique, err_msg=name)


def test_non_integer_and_negative_keys_fall_back_to_numpy(threaded):
    rng = np.random.default_rng(1)
    for keys in (rng.normal(size=5000), rng.integers(-50, 50, 5000)):
        np.testing.assert_array_equal(host_sort.stable_argsort(keys), np.argsort(keys, kind="stable"))
        unique, inverse = np.unique(keys, return_inverse=True)
        got_unique, got_inverse = host_sort.unique_inverse(keys)
        np.testing.assert_array_equal(got_unique, unique)
        np.testing.assert_array_equal(got_inverse, inverse.reshape(-1))


@pytest.mark.parametrize("index_dtype", [np.int64, np.uint32, np.uint64])
def test_take_scatter_and_inverse_permutation(threaded, index_dtype):
    rng = np.random.default_rng(2)
    n = 100_001
    permutation = rng.permutation(n).astype(index_dtype)
    values = rng.normal(size=n).astype(np.float32)
    pairs = rng.integers(0, 2**31, (n, 2)).astype(np.uint32)
    np.testing.assert_array_equal(host_sort.take(values, permutation, threads=3), values[permutation])
    np.testing.assert_array_equal(host_sort.take(pairs, permutation, threads=3), pairs[permutation])
    expected = np.empty_like(values)
    expected[permutation] = values
    np.testing.assert_array_equal(host_sort.scatter(np.empty_like(values), permutation, values, threads=3), expected)
    inverse = host_sort.inverse_permutation(permutation, threads=3)
    assert inverse.dtype == permutation.dtype
    np.testing.assert_array_equal(inverse, np.argsort(permutation))


def test_present_type_ids_reads_the_population_once():
    class Population:
        reads = 0

        @property
        def type_ids(self):
            Population.reads += 1
            return np.array([7, 3, 7, 100, 3], np.uint32)

    population = Population()
    for _ in range(3):
        np.testing.assert_array_equal(host_sort.present_type_ids(population), [3, 7, 100])
    assert Population.reads == 1
