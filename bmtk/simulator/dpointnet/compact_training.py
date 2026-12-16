"""Compact trainable recurrent/input connectivity for billion-edge single-process training.

Each population is stored as delayed-source rows (``source + (delay - 1) * width``):
int64 row offsets, one packed uint32 ``target * n_types + synapse_type`` per edge and
the FP32 master weights in the same row order. Only these per-step tables live on the
device (12 bytes per edge with the FP32 weight-gradient accumulator); the row-order to
canonical-order permutation stays on the host, where :class:`~.csr_master.CsrMasterLayout`
uses it for checkpoints, exports and loss indices exactly as for standard CSR masters.

The forward is ``CompactInferenceCurrents``; the reverse ``CompactTrainingReverse``
returns dense source credit (silent rows included) and accumulates the FP32 weight
gradient in place. Only the direct recorded adjoint trains this layout.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf
from tensorflow.python.eager import tape as _tape

from .custom_ops import compact_inference_ops
from .host_sort import host_threads, stable_argsort


COMPACT_LAYOUT = "compact"


def _storage(variable):
    """The ``tf.Variable`` behind a Keras 3 variable, or ``variable`` itself (``tf.Variable.value`` is a method)."""
    value = getattr(variable, "value", None)
    return variable if value is None or callable(value) else value


class CompactConnectivity(dict):
    """A compact population: device ``row_ptr``/``targets`` and the host ``host_edge_order``."""

    def close(self):
        return None


def compact_training_status():
    """``None`` when compact training can run, else the reason it cannot."""
    if not (compact_inference_ops.resource_training_available()
            and compact_inference_ops.resource_gather_available()):
        return "compact training operators unavailable (rebuild them): " + compact_inference_ops.status()
    return None


def build_compact_connectivity(indices, syn_ids, n_rows, n_post, n_types):
    """Compact rows of ``indices`` (``[edges, 2]`` as ``[target, delayed source row]``).

    Returns a :class:`CompactConnectivity` whose ``host_edge_order`` maps each row-order
    position to its canonical edge (stable within a row), as ``build_csr_connectivity``
    does for ``host_lifecycle=True``.
    """
    indices = np.asarray(indices)
    syn_ids = np.asarray(syn_ids)
    n_rows, n_post, n_types = int(n_rows), int(n_post), int(n_types)
    if indices.ndim != 2 or indices.shape[1:] != (2,) or syn_ids.shape != (len(indices),):
        raise ValueError("Compact connectivity needs [edges, 2] indices and one synapse type per edge.")
    if n_rows < 1 or n_post < 1 or n_types < 1:
        raise ValueError("Compact connectivity needs positive row, target and type counts.")
    if n_post * n_types > 2**32:
        raise ValueError("Compact target/type packing exceeds uint32 (n_post * n_types > 2**32).")
    n_edges = len(indices)
    if n_edges:
        targets, rows = indices[:, 0], indices[:, 1]
        if (int(targets.min()) < 0 or int(targets.max()) >= n_post or int(rows.min()) < 0
                or int(rows.max()) >= n_rows or int(syn_ids.min()) < 0 or int(syn_ids.max()) >= n_types):
            raise ValueError("Compact connectivity index outside its target, row or type range.")
        row_keys = rows.astype(np.uint32 if n_rows <= np.iinfo(np.uint32).max else np.int64, copy=False)
        order = stable_argsort(row_keys).astype(np.int64, copy=False)
        del row_keys
        counts = np.bincount(rows, minlength=n_rows).astype(np.int64, copy=False)
        packed = np.empty(n_edges, np.uint32)
        chunk = 1 << 24

        def pack(start):
            part = order[start:start + chunk]
            packed[start:start + chunk] = (
                targets[part].astype(np.uint64) * np.uint64(n_types) + syn_ids[part].astype(np.uint64)
            ).astype(np.uint32)

        with ThreadPoolExecutor(host_threads()) as pool:
            list(pool.map(pack, range(0, n_edges, chunk)))
    else:
        order = np.zeros(0, np.int64)
        counts = np.zeros(n_rows, np.int64)
        packed = np.zeros(0, np.uint32)
    row_ptr = np.zeros(n_rows + 1, np.int64)
    np.cumsum(counts, out=row_ptr[1:])
    # Device tables are created outside any tape/function and are not checkpointed:
    # they are derived from the (checkpointed, canonical) endpoint variables.
    # Initial values are host tensors copied into the device variables (no device-side copy).
    with tf.init_scope():
        with tf.device("/CPU:0"):
            row_ptr_value, targets_value = tf.constant(row_ptr), tf.constant(packed)
        row_ptr_variable = tf.Variable(row_ptr_value, trainable=False, name="compact_row_ptr")
        targets_variable = tf.Variable(targets_value, trainable=False, name="compact_targets")
        del row_ptr_value, targets_value
    del packed
    return CompactConnectivity(
        layout=COMPACT_LAYOUT, n_edges=int(n_edges), n_rows=n_rows, n_post=n_post, n_types=n_types,
        host_edge_order=order, row_ptr=row_ptr_variable, targets=targets_variable,
        index_dtype="int64", n_pairs=0, n_sources=1,
        # Standard optional-route flags, all inapplicable to the compact layout. Required
        # standard metadata (``metadata_handle``) is deliberately absent so that a standard
        # projection kernel can never receive compact connectivity.
        fixed4_incoming=False, fixed4_eligible=False, has_repeated_targets=False,
        projection_basis_shared=False, uint8_types=False,
    )


def is_compact(connectivity):
    return isinstance(connectivity, dict) and connectivity.get("layout") == COMPACT_LAYOUT


def currents(spikes, connectivity, weights, basis):
    """``[batch * n_post, bases]`` FP32 currents of one compact population (no tape gradient).

    ``weights`` is the FP32 master variable, read through its handle. The read is reported to
    the tape as a variable access (as a dense read would be), so an enclosing
    ``tf.custom_gradient`` - the direct recorded adjoint - differentiates the master.
    """
    if weights.trainable:  # as a dense read of the variable reports it
        _tape.variable_accessed(_storage(weights))
    return compact_inference_ops.training_currents_resource(
        spikes, connectivity["row_ptr"], connectivity["targets"], weights, tf.cast(basis, spikes.dtype),
        connectivity["n_post"], connectivity["n_edges"])


def reverse(spikes, current_grad, connectivity, weights, basis, scale, gradient=None):
    """Dense source credit of one reverse step; adds the weight gradient into ``gradient`` in place.

    ``gradient`` is an FP32 variable of the population's edge count (``None``: credit only).
    """
    return compact_inference_ops.training_reverse_resource(
        spikes, connectivity["row_ptr"], connectivity["targets"], weights, tf.cast(basis, spikes.dtype),
        current_grad, scale, gradient, connectivity["n_post"], connectivity["n_edges"])


def host_values(variable, chunk=1 << 26):
    """The FP32 master as a host array, gathered in bounded chunks.

    Reads through the handle without making the variable copy-on-read (a dense read of a
    copy-on-read variable - ``.numpy()``, or ``tf.custom_gradient``'s variable read - copies the
    whole edge-sized buffer on the device).
    """
    if not tf.executing_eagerly():
        raise ValueError("Host reads of compact masters are an eager boundary.")
    n = int(variable.shape[0])
    values = np.empty(n, np.float32)
    device = getattr(_storage(variable), "device", None)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        with tf.device(device):
            values[start:stop] = compact_inference_ops.resource_gather(
                variable, tf.range(start, stop, dtype=tf.int64), n).numpy()
    return values


def new_gradient_variable(name):
    """An FP32 weight-gradient variable for :func:`zero` to size in place (no host or device copy)."""
    with tf.init_scope():
        return tf.Variable(tf.zeros([0], tf.float32), shape=tf.TensorShape([None]), trainable=False,
                           name=name)


def zero(gradient, n_edges):
    return compact_inference_ops.resource_zero(gradient, n_edges)


def scatter_add(gradient, rows, values, n_edges):
    return compact_inference_ops.resource_scatter_add(gradient, rows, values, n_edges)
