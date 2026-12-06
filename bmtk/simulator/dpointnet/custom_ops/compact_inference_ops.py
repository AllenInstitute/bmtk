"""Optional native frozen projection; missing binaries never trigger a build."""

from pathlib import Path

import tensorflow as tf

from . import csr_spike_ops

_PATH = Path(__file__).with_name("_compact_inference_ops.so")
_OPS = None
_ERROR = "compact inference operator is not built"
if _PATH.exists():
    try:
        _OPS = tf.load_op_library(str(_PATH))
    except (tf.errors.OpError, OSError) as error:
        _ERROR = f"compact inference operator could not be loaded: {error}"


def _compatibility_error():
    if tf.config.get_visible_devices("GPU"):
        if csr_spike_ops._environment_flag("BMTK_DPOINTNET_DISABLE_FUSED_CUDA"):
            return "compact CUDA disabled by BMTK_DPOINTNET_DISABLE_FUSED_CUDA"
        architecture_path = _PATH.with_suffix(".archs")
        targets, ptx = csr_spike_ops._read_built_architectures(architecture_path)
        return csr_spike_ops._gpu_compatibility_error(
            sm_architectures=targets, ptx_architecture=ptx,
            architecture_path=architecture_path)
    return None


def status():
    if _OPS is None:
        return _ERROR
    error = _compatibility_error()
    if error:
        return error
    return f"compact inference operator loaded from {_PATH}"


def available():
    return _OPS is not None and _compatibility_error() is None


def currents(spikes, row_ptr, targets, weights, basis, neurons):
    if _OPS is None:
        raise RuntimeError(status())

    @tf.custom_gradient
    def project(values, coefficients):
        result = _OPS.compact_inference_currents(
            values, row_ptr, targets, coefficients, basis, n_neurons=neurons)

        def gradient(_):
            raise ValueError("Compact inference is frozen and has no adjoint; use standard connectivity for training.")

        return result, gradient

    return project(spikes, weights)


def training_available():
    """The loaded library has the compact training reverse (rebuilt after it was added)."""
    return available() and hasattr(_OPS, "compact_training_reverse")


def training_currents(spikes, row_ptr, targets, weights, basis, neurons):
    """Recurrent currents of the compact layout for the direct recorded adjoint (no tape VJP)."""
    if _OPS is None:
        raise RuntimeError(status())
    return _OPS.compact_inference_currents(spikes, row_ptr, targets, weights, basis, n_neurons=neurons)


def training_reverse(spikes, row_ptr, targets, weights, basis, current_grad, scale, accumulator, neurons):
    """``(spike_grad, accumulator)`` of one step on the compact layout.

    ``spike_grad[b, row] = scale * sum_e w_e * sum_r basis[type_e, r] * current_grad[b * n + target_e, r]``
    for every delayed-source row (silent rows included); ``accumulator`` (FP32, edge order of
    ``targets``) adds ``sum_b spikes[b, row] * (...)`` on rows with a positive spike.
    """
    if not training_available():
        raise RuntimeError("compact training reverse operator is not built: " + status())
    return _OPS.compact_training_reverse(
        spikes, row_ptr, targets, weights, basis, current_grad, scale, accumulator, n_neurons=neurons)


def _handle(variable):
    handle = getattr(variable, "handle", None)
    if handle is None:
        handle = variable.value.handle  # Keras 3 variable
    return handle


def resource_training_available():
    return training_available() and hasattr(_OPS, "compact_training_reverse_resource")


def training_currents_resource(spikes, row_ptr, targets, weights, basis, neurons, n_edges):
    """Compact forward reading the FP32 master ``weights`` variable through its handle."""
    return _OPS.compact_training_currents_resource(
        spikes, row_ptr, targets, _handle(weights), basis, n_neurons=neurons, n_edges=n_edges)


def training_reverse_resource(spikes, row_ptr, targets, weights, basis, current_grad, scale, accumulator,
                              neurons, n_edges):
    """Source credit of one reverse step; adds the weight gradient into ``accumulator`` in place.

    ``accumulator=None`` returns the credit only (the master is still read through its handle).
    """
    return _OPS.compact_training_reverse_resource(
        spikes, row_ptr, targets, _handle(weights), basis, current_grad, scale,
        _handle(weights if accumulator is None else accumulator),
        n_neurons=neurons, n_edges=n_edges, accumulate=accumulator is not None)


def resource_zero(variable, n_edges):
    """Set ``variable`` to ``n_edges`` FP32 zeros in place (allocated once at that size)."""
    return _OPS.compact_resource_zero(_handle(variable), n_edges=n_edges)


def resource_scatter_add(variable, rows, values, n_edges):
    """``variable[rows] += values`` in place."""
    return _OPS.compact_resource_scatter_add(
        _handle(variable), tf.cast(rows, tf.int64), tf.cast(values, tf.float32), n_edges=n_edges)


def resource_gather_available():
    return (_OPS is not None and hasattr(_OPS, "compact_resource_gather")
            and hasattr(_OPS, "compact_resource_assign_slice"))


def resource_gather(variable, indices, n_edges=None):
    """``variable[indices]`` (FP32 vector) without switching the variable to copy-on-read."""
    n_edges = int(variable.shape[0]) if n_edges is None else int(n_edges)
    return _OPS.compact_resource_gather(_handle(variable), tf.cast(indices, tf.int64), n_edges=n_edges)


def resource_assign_slice(variable, start, values, n_edges=None):
    """``variable[start:start + len(values)] = values`` without switching it to copy-on-read."""
    n_edges = int(variable.shape[0]) if n_edges is None else int(n_edges)
    return _OPS.compact_resource_assign_slice(
        _handle(variable), tf.cast(start, tf.int64), tf.cast(values, tf.float32), n_edges=n_edges)
