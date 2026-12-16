"""Host sorting helpers for edge-sized integer arrays.

Network construction sorts and deduplicates arrays with one entry per edge (billions at
whole-cortex scale). NumPy's comparison sorts are single threaded and ``np.unique`` sorts
its input; these helpers give the identical results in linear passes and NumPy-released
threads:

* :func:`stable_argsort` equals ``np.argsort(keys, kind="stable")`` for non-negative integers.
* :func:`unique_inverse` and :func:`unique_values` equal ``np.unique`` (sorted values, inverse).
* :func:`take`, :func:`scatter` and :func:`inverse_permutation` are threaded ``values[indices]``,
  ``out[indices] = values`` (distinct indices) and ``argsort(permutation)``.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Below this many elements the NumPy call is already fast.
_PARALLEL_MIN = 1 << 22
# Dense counting is used when the value range is at most this multiple of the length.
_DENSE_RANGE = 4


def host_threads():
    """CPU threads available to this process (the Slurm/affinity allocation), at most 64."""
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, min(64, available))


def _nonnegative_integers(values):
    values = np.asarray(values)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        return None
    if values.size and np.issubdtype(values.dtype, np.signedinteger) and int(values.min()) < 0:
        return None
    return values


def stable_argsort(keys, threads=None):
    """``np.argsort(keys, kind="stable")`` for a 1-D array of non-negative integers.

    Keys are partitioned by their high bits with NumPy's stable (radix) sort of 16-bit bucket
    ids, then each bucket is sorted stably in its own thread (NumPy releases the GIL while
    sorting). A stable partition followed by stable sorts gives exactly the stable order.
    Other inputs use ``np.argsort`` directly.
    """
    values = _nonnegative_integers(keys)
    if values is None or values.size < _PARALLEL_MIN or values.dtype.itemsize <= 2:
        return np.argsort(keys, kind="stable")
    threads = host_threads() if threads is None else max(1, int(threads))
    high = int(values.max())
    if high < 1 << 16:
        return np.argsort(values.astype(np.uint16), kind="stable")
    buckets = min(1 << 16, 8 * threads)
    shift = max(0, high.bit_length() - (buckets - 1).bit_length())
    bucket = (values >> shift).astype(np.uint16)
    order = np.argsort(bucket, kind="stable")
    splits = np.zeros((int(bucket.max()) + 2,), np.int64)
    np.cumsum(np.bincount(bucket), out=splits[1:])
    del bucket
    result = np.empty_like(order)

    def sort_bucket(index):
        start, stop = splits[index], splits[index + 1]
        if stop - start:
            members = order[start:stop]
            result[start:stop] = members[np.argsort(values[members], kind="stable")]

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(sort_bucket, range(len(splits) - 1)))
    return result


def unique_inverse(values, threads=None):
    """``np.unique(values, return_inverse=True)`` for a 1-D array (sorted values, inverse)."""
    integers = _nonnegative_integers(values)
    if integers is None or integers.size < _PARALLEL_MIN:
        unique, inverse = np.unique(values, return_inverse=True)
        return unique, inverse.reshape(-1)
    high = int(integers.max())
    if high < _DENSE_RANGE * integers.size:
        present = np.bincount(integers, minlength=high + 1) > 0
        unique = np.flatnonzero(present).astype(integers.dtype, copy=False)
        rank = np.zeros(high + 1, np.intp)
        rank[unique] = np.arange(unique.size, dtype=np.intp)
        return unique, rank[integers]
    order = stable_argsort(integers, threads)
    ordered = integers[order]
    first = np.empty(ordered.size, bool)
    first[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=first[1:])
    unique = ordered[first]
    inverse = np.empty(ordered.size, np.intp)
    inverse[order] = np.cumsum(first, dtype=np.intp) - 1
    return unique, inverse


def unique_values(values):
    """``np.unique(values)`` for a 1-D array."""
    integers = _nonnegative_integers(values)
    if integers is None or integers.size < _PARALLEL_MIN:
        return np.unique(values)
    high = int(integers.max())
    if high < _DENSE_RANGE * integers.size:
        return np.flatnonzero(np.bincount(integers, minlength=high + 1)).astype(integers.dtype, copy=False)
    return unique_inverse(integers)[0]


def present_type_ids(edge_population):
    """Sorted distinct edge-type ids of a SONATA edge population, read once per population.

    The per-edge type dataset is as long as the population (billions of entries at
    whole-cortex scale); construction asks for its distinct values several times.
    """
    cached = getattr(edge_population, "_dpointnet_present_type_ids", None)
    if cached is None:
        cached = unique_values(np.asarray(edge_population.type_ids))
        cached.setflags(write=False)
        try:
            edge_population._dpointnet_present_type_ids = cached
        except AttributeError:
            pass
    return cached


def _chunks(n, threads):
    step = max(1, -(-n // (4 * threads)))
    return [(start, min(start + step, n)) for start in range(0, n, step)]


def take(values, indices, threads=None):
    """``values[indices]`` along the first axis for a 1-D integer ``indices``, threaded."""
    values, indices = np.asarray(values), np.asarray(indices)
    if indices.ndim != 1 or indices.size < _PARALLEL_MIN or not np.issubdtype(indices.dtype, np.integer):
        return values[indices]
    threads = host_threads() if threads is None else max(1, int(threads))
    out = np.empty((indices.size,) + values.shape[1:], values.dtype)

    def gather(bounds):
        start, stop = bounds
        np.take(values, indices[start:stop].astype(np.intp, copy=False), axis=0, out=out[start:stop])

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(gather, _chunks(indices.size, threads)))
    return out


def scatter(out, indices, values, threads=None):
    """``out[indices] = values`` for distinct 1-D integer ``indices``, threaded; returns ``out``."""
    indices, values = np.asarray(indices), np.asarray(values)
    if indices.ndim != 1 or indices.size < _PARALLEL_MIN or not np.issubdtype(indices.dtype, np.integer):
        out[indices] = values
        return out
    threads = host_threads() if threads is None else max(1, int(threads))

    def put(bounds):
        start, stop = bounds
        out[indices[start:stop]] = values[start:stop]

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(put, _chunks(indices.size, threads)))
    return out


def inverse_permutation(permutation, dtype=None, threads=None):
    """The inverse of a permutation of ``0 .. n - 1`` (``inverse[permutation[i]] = i``), threaded."""
    permutation = np.asarray(permutation)
    dtype = permutation.dtype if dtype is None else dtype
    inverse = np.empty(permutation.size, dtype)
    if permutation.size < _PARALLEL_MIN:
        inverse[permutation] = np.arange(permutation.size, dtype=dtype)
        return inverse
    threads = host_threads() if threads is None else max(1, int(threads))

    def put(bounds):
        start, stop = bounds
        inverse[permutation[start:stop]] = np.arange(start, stop, dtype=dtype)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(put, _chunks(permutation.size, threads)))
    return inverse
