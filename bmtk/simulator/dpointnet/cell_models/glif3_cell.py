import os
import warnings
from contextlib import nullcontext
import tensorflow as tf
from numbers import Integral

import numpy as np
import pickle as pkl
from pathlib import Path
from types import SimpleNamespace
from .._options import UNSET, resolve_renamed_option, validate_bool_option, warn_clipped_delays
from .nest_dynamics import (
    integration_coefficients,
    active_update,
    spike_reset,
    time_steps,
)
from .state_rnn import _rollout_constant
from ..distribution import data_parallel_replica_id
from bmtk.simulator.dpointnet.io_tools import io
from bmtk.simulator.dpointnet.custom_ops import (
    build_csr_connectivity,
    cuda_op_status,
    fused_dense_state,
    fused_cuda_available,
    fused_glif_state_available,
    fused_nest_state,
    fused_nest_state_available,
    fused_nest_event_vjp_available,
    fused_nest_state_history_available,
    fused_nest_type_indexed_coefficients_available,
    fused_voltage_penalty_available,
    fused_voltage_penalty_mean_step,
    fused_spike_shift,
    fused_spike_currents,
    glif_state_op_status,
    pack_nest_state_coefficients,
    pack_type_indexed_nest_state_coefficients,
    reorder_csr_values,
    restore_csr_values,
)
from bmtk.simulator.dpointnet.custom_ops.csr_spike_ops import (
    _gpu_compute_architecture,
    _resolve_packed_sm120_model_option,
    _validate_packed_sm120_option,
    ADAPTIVE_ROUTING_SCHEMA,
    fused_recurrent_accumulation_available,
    fused_recurrent_weight_carry,
    combined_sweep_available,
    fused_combined_currents,
    validate_combined_target_tile_size,
)
from bmtk.simulator.dpointnet.custom_ops.glif_state_ops import (
    fused_pascal_nest_launch_available,
)
from bmtk.simulator.dpointnet.csr_master import CSR_MASTER_SCHEMA


def _prepare_host_index_variables(network, inputs):
    if tf.distribute.has_strategy():
        raise ValueError("Host index variables must be prepared outside distribution scope.")
    with tf.device("/CPU:0"):
        return {
            "recurrent": tf.Variable(
                network["synapses"]["indices"], dtype=tf.int64, trainable=False
            ),
            "inputs": {
                name: tf.Variable(item["indices"], dtype=tf.int64, trainable=False)
                for name, item in inputs.items()
            },
        }


def _synapse_type_range(glif_network, inputs):
    """(min, max) integer synapse type ID over recurrent and input edges, else None."""
    try:
        arrays = [np.asarray(glif_network["synapses"]["syn_ids"])]
        arrays += [
            np.asarray(item["syn_ids"]) for item in (inputs or {}).values() if "syn_ids" in item
        ]
    except (KeyError, TypeError, AttributeError):
        return None
    arrays = [array for array in arrays if array.size]
    if not arrays or not all(np.issubdtype(array.dtype, np.integer) for array in arrays):
        return None
    return int(min(array.min() for array in arrays)), int(max(array.max() for array in arrays))


def _input_index_dtype(indices, bound):
    """int32 for small signed (or narrow unsigned) input indices whose delayed range fits, else int64.

    The host copy of a large input's ``[edges, 2]`` indices is then half the
    size; CSR construction and the canonical int64 index variable accept both.
    """
    dtype = np.asarray(indices).dtype
    narrow = (
        np.issubdtype(dtype, np.signedinteger) and dtype.itemsize <= 4
        or np.issubdtype(dtype, np.unsignedinteger) and dtype.itemsize <= 2
    )
    return np.int32 if narrow and int(bound) <= np.iinfo(np.int32).max else np.int64


def _canonical_index_variable(indices, prepared=None):
    if prepared is None:
        return tf.Variable(indices, dtype=tf.int64, trainable=False)
    if (
        not isinstance(prepared, tf.Variable)
        or prepared.dtype != tf.int64
        or prepared.trainable
        or "CPU:" not in prepared.device
        or prepared.shape != indices.shape
    ):
        raise ValueError("Prepared canonical indices require a matching nontrainable CPU int64 variable.")
    with tf.device("/CPU:0"):
        prepared.assign(indices)
    return prepared


try:
    from numba import njit

    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def decorator(func):
            return func

        return decorator


def make_pre_ind_table(indices, n_source_neurons):
    # Validate inputs
    if n_source_neurons <= 0:
        raise ValueError(
            f"The number of source neurons = {n_source_neurons}, must be greater than 0."
        )
    indices_np = np.asarray(indices)  # convert to np array just-in-casse
    if indices_np.ndim != 2 or indices_np.shape[1] < 2:
        raise ValueError(
            f"`indices` must have shape [n_synapses, >=2], got {indices_np.shape}."
        )
    pre_ids = indices_np[:, 1].astype(np.int64, copy=False)
    invalid = (pre_ids < 0) | (pre_ids >= n_source_neurons)
    if np.any(invalid):
        bad = int(pre_ids[np.flatnonzero(invalid)[0]])
        raise ValueError(
            f"Presynaptic index {bad} is out of bounds for `n_source_neurons={n_source_neurons}`."
        )

    if pre_ids.size == 0:
        order_np = np.empty((0,), dtype=np.int32)
        row_splits_np = np.zeros((n_source_neurons + 1,), dtype=np.int64)
    elif HAS_NUMBA:
        order_np, row_splits_np = _build_csr_order_numba(pre_ids, n_source_neurons)
    else:
        # Safe deterministic fallback if numba is unavailable.
        order_np = np.argsort(pre_ids, kind="stable")
        counts_np = np.bincount(pre_ids[order_np], minlength=n_source_neurons)
        row_splits_np = np.empty((n_source_neurons + 1,), dtype=np.int64)
        row_splits_np[0] = 0
        np.cumsum(counts_np, dtype=np.int64, out=row_splits_np[1:])

    if order_np.size <= np.iinfo(np.int32).max:
        order_tf = tf.convert_to_tensor(order_np, dtype=tf.int32)
    else:
        order_tf = tf.convert_to_tensor(order_np, dtype=tf.int64)
    row_splits_tf = tf.convert_to_tensor(row_splits_np, dtype=tf.int32)

    return tf.RaggedTensor.from_row_splits(order_tf, row_splits_tf, validate=False)


# Define a custom gradient for the spike function.
# Diverse functions can be used to define the gradient.
# Here we provide variations depending on the gradient type.
def gauss_pseudo(v_scaled, sigma, amplitude):
    dtype = v_scaled.dtype
    sigma = tf.cast(sigma, dtype)
    amplitude = tf.cast(amplitude, dtype)
    return tf.math.exp(-tf.square(v_scaled) / tf.square(sigma)) * amplitude


def pseudo_derivative(v_scaled, dampening_factor):
    dtype = v_scaled.dtype
    dampening_factor = tf.cast(dampening_factor, dtype)
    one = tf.cast(1.0, dtype)
    zero = tf.cast(0.0, dtype)
    return dampening_factor * tf.maximum(one - tf.abs(v_scaled), zero)


@tf.custom_gradient
def spike_gauss(v_scaled, sigma, amplitude):
    dtype = v_scaled.dtype
    z_ = tf.greater(v_scaled, tf.cast(0.0, dtype))
    z_ = tf.cast(z_, dtype)

    def grad(dy):
        # de_dz = tf.cast(dy, dtype)
        de_dz = dy
        dz_dv_scaled = gauss_pseudo(v_scaled, sigma, amplitude)
        de_dv_scaled = de_dz * dz_dv_scaled

        return [de_dv_scaled, None, None]

    return tf.identity(z_, name="spike_gauss"), grad


@tf.custom_gradient
def spike_function(v_scaled, dampening_factor):
    dtype = v_scaled.dtype
    z_ = tf.greater(v_scaled, tf.cast(0.0, dtype))
    z_ = tf.cast(z_, dtype)

    def grad(dy):
        # de_dz = tf.cast(dy, dtype)
        de_dz = dy
        dz_dv_scaled = pseudo_derivative(v_scaled, dampening_factor)
        de_dv_scaled = de_dz * dz_dv_scaled

        return [de_dv_scaled, None]

    return tf.identity(z_, name="spike_function"), grad


@tf.custom_gradient
def calculate_synaptic_currents(
    rec_z_buf,
    synapse_indices,
    weight_values,
    weight_values_compute,
    dense_shape,
    synaptic_basis_weights,
    syn_ids,
    pre_ind_table,
    dampening_factor,
):
    """
    Optimized synaptic current calculation with memory-efficient gradients for RSNN timestep iteration.

    Mathematical formulation:
    - Forward: I[b,post,r] = sum_pre(spike[b,pre] * W[post,pre] * basis[type[post,pre], r])
        - Grad w.r.t spike: dL/dspike[b,pre] = dampening_factor
            * sum_post sum_r(dL/dI[b,post,r] * W[post,pre] * basis[type,r])
    - Grad w.r.t W: dL/dW[post,pre] = sum_b sum_r(dL/dI[b,post,r] * spike[b,pre] * basis[type,r])

    Key optimizations:
    1. Use int32 for GPU-bound operations (segment_ids, arithmetic, unsorted_segment_sum)
    2. Use int64 for CPU-bound operations (RaggedTensor gather) and SparseTensor indices (required)
    3. Recompute cheap operations in backward pass to minimize saved activations (VRAM)
    4. Use einsum for fused multiply-sum operations on weight gradients
    """
    # Get batch size and network dimensions
    # tf.shape returns int32, dense_shape is int64 (for SparseTensor compatibility)
    batch_size = tf.cast(tf.shape(rec_z_buf)[0], dtype=tf.int64)
    n_post_neurons = dense_shape[0]  # int64
    compute_dtype = rec_z_buf.dtype  # e.g., float16 for mixed precision

    # Find non-zero spike indices
    # tf.where() returns int64 by default (GPU optimized for this operation)
    non_zero_indices = tf.where(rec_z_buf > 0)  # [num_spikes, 2], int64
    batch_indices = non_zero_indices[:, 0]  # int64
    pre_neuron_indices = non_zero_indices[
        :, 1
    ]  # keep int64 for RaggedTensor gather (CPU-optimized)

    # Retrieve connections and weights for active presynaptic neurons
    # This uses pre_ind_table (RaggedTensor), which benefits from int64 on CPU
    new_indices, new_weights, new_syn_ids, post_in_degree, all_synaptic_inds = (
        get_new_inds_table(
            synapse_indices,
            weight_values_compute,
            syn_ids,
            pre_neuron_indices,
            pre_ind_table,
        )
    )
    # new_syn_ids = tf.cast(new_syn_ids, dtype=tf.int32)  # int32 to reduce VRAM since its reused in backward pass

    # Returns: new_indices (int64), new_syn_ids (int64), post_in_degree (int32), all_synaptic_inds (int32)

    # Build segment IDs for unsorted_segment_sum using int32 for the GPU kernel.
    batch_indices_per_connection = tf.repeat(batch_indices, post_in_degree)  # int64
    post_neuron_indices = new_indices[
        :, 0
    ]  # keep as int64 for compatibility, will be cast in segment_ids calculation
    num_segments = batch_size * n_post_neurons  # int64
    segment_ids = (
        batch_indices_per_connection * n_post_neurons + post_neuron_indices
    )  # int64
    segment_ids = tf.cast(segment_ids, dtype=tf.int32)
    num_segments = tf.cast(num_segments, dtype=tf.int32)

    # Compute weighted basis factors for active synapses
    # Note: basis_factors will be recomputed in grad() to save VRAM (cheap gather operation)
    # basis_factors = tf.cast(
    #     tf.gather(synaptic_basis_weights, new_syn_ids, axis=0), compute_dtype
    # )  # [n_active, n_basis], compute_dtype
    basis_factors = tf.gather(
        synaptic_basis_weights, new_syn_ids, axis=0
    )  # [n_active, n_basis]
    new_syn_ids = tf.cast(
        new_syn_ids, dtype=tf.int32
    )  # int32 to reduce VRAM since its reused in backward pass
    # Mixed precision: cast gathered subsets to compute_dtype (float16) AFTER gather.
    # This avoids creating a temporary float16 copy of the full weight table (~23M elements)
    # and only casts the ~1-2M active connections — 10-20x less cast work and no extra VRAM.
    new_weights = tf.cast(new_weights, compute_dtype)
    weighted_basis = (
        new_weights[:, tf.newaxis] * basis_factors
    )  # [n_active, n_basis], compute_dtype
    # weighted_basis = new_weights[:, tf.newaxis] * basis_factors  # [n_active, n_basis], compute_dtype --- IGNORE ---

    # if per_type_training:
    #     per_type_weights = tf.expand_dims(tf.gather(recurrent_per_type_weight_values,
    #                                                 tf.gather(connection_type_ids, all_synaptic_inds)), axis=1)
    #     new_weights = new_weights * per_type_weights

    # Sum to get currents per (batch, neuron, receptor) — float32
    i_rec_flat = tf.math.unsorted_segment_sum(weighted_basis, segment_ids, num_segments)

    # if i_rec_flat.dtype != compute_dtype:
    #     i_rec_flat = tf.cast(i_rec_flat, dtype=compute_dtype)

    def grad(dy):
        # Gradient computation - recompute cheap operations to save VRAM since this runs every timestep
        # dy arrives in compute_dtype (float16) since i_rec_flat is in compute_dtype

        # =================================================================
        # GRADIENT W.R.T. INPUT SPIKES (rec_z_buf)
        # =================================================================
        # dL/dspike[b,pre] = sum_post,r( dy[b,post,r] * W[post,pre] * basis[type,r] )
        n_syn_basis = tf.shape(synaptic_basis_weights, out_type=tf.int32)[1]
        n_post_neurons_g = dense_shape[0]  # int64
        n_pre_neurons_g = dense_shape[1]  # int64
        # weight_values_g = weight_values_compute

        def per_receptor_accum(r_id, acc):
            dy_r = tf.reshape(dy[:, r_id], [batch_size, n_post_neurons_g])
            recurrent_weights_factors = tf.gather(
                synaptic_basis_weights[:, r_id], syn_ids, axis=0
            )
            weights_syn_receptors = weight_values_compute * recurrent_weights_factors
            sparse_w_rec = tf.sparse.SparseTensor(
                synapse_indices, weights_syn_receptors, dense_shape
            )
            de_dv_rid = tf.sparse.sparse_dense_matmul(
                dy_r, sparse_w_rec, adjoint_a=False
            )

            return r_id + 1, acc + de_dv_rid

        init_acc = tf.zeros((batch_size, n_pre_neurons_g), dtype=compute_dtype)
        _, de_dv = tf.while_loop(
            lambda r_id, _: r_id < n_syn_basis,
            per_receptor_accum,
            [tf.constant(0, dtype=tf.int32), init_acc],
            parallel_iterations=1,
        )
        de_dv *= tf.cast(dampening_factor, de_dv.dtype)

        # # Extract the gradient for this receptor type (shape: [batch_size, n_post_neurons])
        # r_id = 0
        # dy_r = tf.reshape(dy[:, r_id], [batch_size, n_post_neurons])
        # # dy_r = dy_reshaped[:, :, r_id]
        # # Compute gradient w.r.t rec_z_buf for this receptor type
        # recurrent_weights_factors = tf.gather(synaptic_basis_weights[:, r_id], syn_ids, axis=0)
        # weights_syn_receptors = weight_values * recurrent_weights_factors
        # sparse_w_rec = tf.sparse.SparseTensor(synapse_indices, weights_syn_receptors, dense_shape)
        # de_dv_rid = tf.sparse.sparse_dense_matmul(dy_r, sparse_w_rec, adjoint_a=False)
        # de_dv = tf.cast(de_dv_rid, dtype=rec_z_buf.dtype)

        # =================================================================
        # GRADIENT W.R.T. WEIGHTS
        # =================================================================
        # For active synapses: dL/dW[syn] = sum_b,r( dy[b,post[syn],r] * basis[type[syn],r] )

        # Gather gradients for active connections (reuses segment_ids from forward pass)
        dnew_weights = tf.gather(dy, segment_ids)  # [n_active, n_basis]
        # Recompute basis_factors (cheap gather, saves VRAM by not storing across all timesteps)
        basis_factors_grad = tf.gather(synaptic_basis_weights, new_syn_ids, axis=0)
        # Compute weight gradients in master-weight dtype (typically float32) to avoid
        # quantizing dW in mixed precision before optimizer update.
        # basis_factors_grad = tf.cast(basis_factors_grad, weight_values.dtype)
        de_dweight_values_connection = tf.einsum(
            "cr,cr->c", dnew_weights, basis_factors_grad
        )
        # de_dweight_values_connection = tf.reduce_sum(dnew_weights * basis_factors_grad, axis=1)  # [n_active], compute_dtype
        # Accumulate to original synapse positions
        # Instead of tensor_scatter_nd_add, use unsorted_segment_sum:
        de_dweight_values = tf.math.unsorted_segment_sum(
            data=de_dweight_values_connection,
            segment_ids=all_synaptic_inds,
            num_segments=tf.shape(weight_values)[0],
        )
        de_dweight_values = tf.cast(de_dweight_values, dtype=weight_values.dtype)

        # de_dweight_values_connection = tf.cast(de_dweight_values_connection, dtype=weight_values.dtype)
        # de_dweight_values = _coalesce_indexed_slices_1d(
        #     values=de_dweight_values_connection,
        #     indices=all_synaptic_inds,
        #     dense_size=tf.shape(weight_values, out_type=tf.int32)[0],
        #     out_index_dtype=tf.int32
        # )

        return [
            de_dv,  # Gradient w.r.t rec_z_buf (compute_dtype)
            None,  # synapse_indices (constant)
            de_dweight_values,  # Gradient w.r.t weight_values (float32, matches master weights)
            None,  # weight_values_compute (non-trainable shadow copy)
            None,  # dense_shape[0] (constant)
            None,  # dense_shape[1] (constant)
            None,  # synaptic_basis_weights (constant)
            None,  # syn_ids (constant)
            None,  # pre_ind_table (constant)
            None,  # dampening_factor (constant)
        ]

    return i_rec_flat, grad


def get_new_inds_table(indices, weights, syn_ids, non_zero_cols, pre_ind_table):
    """Optimized function that prepares new sparse indices tensor."""
    # Gather the rows corresponding to the non_zero_cols
    selected_rows = tf.gather(pre_ind_table, non_zero_cols)
    # Flatten the selected rows to get all_inds
    all_synapse_inds = selected_rows.flat_values
    # Get the number of postsynaptic connections per active presynaptic neuron.
    # Keep as int64 — tf.repeat and downstream arithmetic use int64 segment_ids
    # for optimal GPU kernel performance (unsorted_segment_sum, gather).
    post_in_degree = selected_rows.row_lengths()  # int64
    # Gather active rows from indices/weights/syn_ids.
    # Note: gathering full active rows avoids materializing indices[:, 0]
    # for the entire synapse table, which can trigger OOM on large networks.
    new_indices = tf.gather(indices, all_synapse_inds)
    new_weights = tf.gather(weights, all_synapse_inds)
    new_syn_ids = tf.gather(syn_ids, all_synapse_inds)

    return new_indices, new_weights, new_syn_ids, post_in_degree, all_synapse_inds


@tf.custom_gradient
def calculate_input_currents(
    x_t,
    input_indices,
    input_weight_values,
    input_weight_values_compute,
    input_dense_shape,
    synaptic_basis_weights,
    input_syn_ids,
    pre_input_ind_table,
):
    """Memory-efficient input (LGN/background) synaptic current, mirroring
    ``calculate_synaptic_currents`` but for an external spike input ``x_t``.

    Forward: I[b,post,r] = sum_pre( x_t[b,pre] * W_in[post,pre] * basis[type,r] ), where
    ``x_t[b,pre]`` may be a multi-spike count (not just 0/1). Forward reads the compute-dtype
    shadow ``input_weight_values_compute``; the custom backward returns the gradient w.r.t. the
    trainable master ``input_weight_values`` and recomputes the cheap basis gather instead of
    retaining per-timestep activations. The plain-autodiff version stacked those activations
    across the whole sequence, which dominated background-input memory at high firing rates.
    No gradient flows to ``x_t`` (external input).
    """
    batch_size = tf.cast(tf.shape(x_t)[0], dtype=tf.int64)
    # input_dense_shape may be a Python/int32 tuple; force int64 for segment-id arithmetic
    n_post_neurons = tf.cast(input_dense_shape[0], dtype=tf.int64)
    compute_dtype = synaptic_basis_weights.dtype

    if x_t.dtype == tf.bool:
        non_zero_indices = tf.where(x_t)
    else:
        non_zero_indices = tf.where(x_t > 0)
    batch_indices = non_zero_indices[:, 0]
    pre_neuron_indices = non_zero_indices[:, 1]

    new_indices, new_weights, new_syn_ids, post_in_degree, all_synaptic_inds = (
        get_new_inds_table(
            input_indices,
            input_weight_values_compute,
            input_syn_ids,
            pre_neuron_indices,
            pre_input_ind_table,
        )
    )

    batch_indices_per_connection = tf.repeat(batch_indices, post_in_degree)
    post_neuron_indices = new_indices[:, 0]
    segment_ids = batch_indices_per_connection * n_post_neurons + post_neuron_indices
    segment_ids = tf.cast(segment_ids, dtype=tf.int32)
    num_segments = tf.cast(batch_size * n_post_neurons, dtype=tf.int32)

    basis_factors = tf.gather(synaptic_basis_weights, new_syn_ids, axis=0)
    new_syn_ids = tf.cast(
        new_syn_ids, dtype=tf.int32
    )  # int32 to reduce VRAM (reused in backward)
    # Per-connection presynaptic spike count (supports multi-spike inputs).
    n_pre_spikes = tf.cast(tf.gather_nd(x_t, non_zero_indices), compute_dtype)
    n_pre_per_connection = tf.repeat(n_pre_spikes, post_in_degree)
    new_weights = tf.cast(new_weights, compute_dtype)
    new_weights_final = (new_weights * n_pre_per_connection)[
        :, tf.newaxis
    ] * basis_factors
    i_in_flat = tf.math.unsorted_segment_sum(
        new_weights_final, segment_ids, num_segments
    )

    def grad(dy):
        # dL/dW_in[syn] = sum_b,r( dy[b,post[syn],r] * n_pre_spikes[syn] * basis[type[syn],r] )
        dnew_weights = tf.gather(dy, segment_ids)  # [n_active, n_basis]
        basis_factors_grad = tf.gather(
            synaptic_basis_weights, new_syn_ids, axis=0
        )  # recomputed (saves VRAM)
        de_dweight_connection = (
            tf.einsum("cr,cr->c", dnew_weights, basis_factors_grad)
            * n_pre_per_connection
        )
        de_dweight_values = tf.math.unsorted_segment_sum(
            data=de_dweight_connection,
            segment_ids=all_synaptic_inds,
            num_segments=tf.shape(input_weight_values)[0],
        )
        de_dweight_values = tf.cast(de_dweight_values, dtype=input_weight_values.dtype)
        return [
            None,  # x_t (external input)
            None,  # input_indices (constant)
            de_dweight_values,  # input_weight_values (master, matches trainable dtype)
            None,  # input_weight_values_compute (non-trainable shadow)
            None,  # input_dense_shape[0] (constant)
            None,  # input_dense_shape[1] (constant)
            None,  # synaptic_basis_weights (constant)
            None,  # input_syn_ids (constant)
            None,  # pre_input_ind_table (constant)
        ]

    return i_in_flat, grad


@njit(cache=True)
def _build_csr_order_numba(pre_ids, n_source_neurons):
    """O(n_syn + n_source) stable bucket build for CSR order/row_splits."""
    n_syn = pre_ids.shape[0]
    counts = np.zeros(n_source_neurons, dtype=np.int64)
    for i in range(n_syn):
        counts[pre_ids[i]] += 1

    row_splits = np.empty(n_source_neurons + 1, dtype=np.int64)
    row_splits[0] = 0
    for i in range(n_source_neurons):
        row_splits[i + 1] = row_splits[i] + counts[i]

    write_ptr = np.empty(n_source_neurons, dtype=np.int64)
    for i in range(n_source_neurons):
        write_ptr[i] = row_splits[i]

    order = np.empty(n_syn, dtype=np.int64)
    for syn_idx in range(n_syn):
        p = pre_ids[syn_idx]
        pos = write_ptr[p]
        order[pos] = syn_idx
        write_ptr[p] = pos + 1

    return order, row_splits


class SignedConstraint(tf.keras.constraints.Constraint):
    def __init__(self, positive):
        # self._positive = positive
        self.condition = positive

    def __call__(self, w):
        # condition = tf.greater(self._positive, 0)  # yields bool
        sign_corrected_w = tf.where(self.condition, tf.nn.relu(w), -tf.nn.relu(-w))
        return sign_corrected_w


def straight_through_dampen(x, dampening):
    dampening = tf.cast(dampening, x.dtype)
    tf_zero = tf.cast(0.0, x.dtype)
    tf_one = tf.cast(1.0, x.dtype)
    dampening = tf.clip_by_value(dampening, tf_zero, tf_one)
    return x * (tf_one - dampening) + tf.stop_gradient(x * dampening)


@tf.custom_gradient
def _primal_with_vjp(primal, differentiable):
    """Use an exact stored primal with the FP32 replay expression's derivative."""

    def grad(dy):
        return None, dy

    return tf.identity(primal), grad


@tf.custom_gradient
def quantized_fp32(value):
    """FP16-valued replay tensor with an FP32 identity storage Jacobian."""
    rounded = tf.cast(tf.cast(value, tf.float16), tf.float32)

    def grad(dy):
        return dy

    return rounded, grad


@tf.custom_gradient
def _range_voltage_penalty_mean(voltage, inverse_n_neurons):
    centered = tf.cast(voltage, tf.float32) - 0.5
    outside = tf.nn.relu(tf.abs(centered) - 0.5)
    mean_penalty = tf.reduce_sum(tf.square(outside), axis=1) * inverse_n_neurons

    def grad(dy):
        factor = 2.0 * outside * tf.sign(centered)
        reduction = tf.cast(dy, tf.float32)[:, None] * inverse_n_neurons
        return tf.cast(reduction * factor, voltage.dtype), None

    return mean_penalty, grad


@tf.custom_gradient
def _threshold_voltage_penalty_mean(voltage, inverse_n_neurons):
    offset = tf.cast(voltage, tf.float32) - 1.0
    mean_penalty = tf.reduce_sum(tf.square(offset), axis=1) * inverse_n_neurons

    def grad(dy):
        factor = 2.0 * offset
        reduction = tf.cast(dy, tf.float32)[:, None] * inverse_n_neurons
        return tf.cast(reduction * factor, voltage.dtype), None

    return mean_penalty, grad


def voltage_penalty_mean_step(voltage, n_neurons, penalty_mode="range"):
    """Return one timestep's neuron-mean voltage penalty per sample."""
    inverse_n_neurons = tf.math.reciprocal(tf.cast(n_neurons, tf.float32))
    if penalty_mode == "range":
        return _range_voltage_penalty_mean(voltage, inverse_n_neurons)
    if penalty_mode == "threshold":
        return _threshold_voltage_penalty_mean(voltage, inverse_n_neurons)
    raise ValueError("penalty_mode must be 'range' or 'threshold'.")


def _validate_fused_cuda_option(value):
    return validate_bool_option(value, "use_fused_cuda", allow_auto=True, unwrap_numpy=True)


def _fused_cuda_dtype_error(compute_dtype, variable_dtype):
    compute_dtype = tf.as_dtype(compute_dtype)
    variable_dtype = tf.as_dtype(variable_dtype)
    if compute_dtype in (tf.float16, tf.float32) and variable_dtype == tf.float32:
        return None
    return (
        "the fused operator requires float16 or float32 computation and "
        "float32 variables; got "
        f"compute_dtype={compute_dtype.name}, "
        f"variable_dtype={variable_dtype.name}"
    )


def _validate_pair_projection_option(value):
    return validate_bool_option(value, "use_pair_projection", allow_auto=True, unwrap_numpy=True)


def _validate_fixed4_forward_option(value):
    return validate_bool_option(value, "use_fixed4_input_forward", unwrap_numpy=True)


def _validate_fused_current_accumulation_option(value):
    return validate_bool_option(value, "use_fused_current_accumulation", unwrap_numpy=True)


def _validate_direct_csr_gradient_option(value):
    return validate_bool_option(value, "use_direct_csr_recurrent_gradient", unwrap_numpy=True)


def _resolve_pair_projection(option, fused_cuda, batch_size, n_syn_basis):
    from ..acceleration import pair_projection_predicates

    option = _validate_pair_projection_option(option)
    predicates = pair_projection_predicates(fused_cuda, batch_size, n_syn_basis)
    incompatibilities = [name for name, ok in predicates.items() if not ok]
    if option is True and incompatibilities:
        raise ValueError(
            "use_pair_projection=True is incompatible with this model: "
            + "; ".join(incompatibilities)
        )
    return option is not False and all(pair_projection_predicates(
        fused_cuda, batch_size, n_syn_basis, compatibility=option == "auto",
    ).values())


def _resolve_fused_state(
    option,
    n_syn_basis,
    pseudo_gauss,
    dynamics_mode="legacy",
    compute_dtype=tf.float32,
    variable_dtype=tf.float32,
):
    option = _validate_fused_cuda_option(option)
    incompatibilities = []
    dtype_error = _fused_cuda_dtype_error(compute_dtype, variable_dtype)
    if dtype_error is not None:
        incompatibilities.append(dtype_error)
    available = (
        fused_nest_state_available()
        if dynamics_mode == "nest"
        else fused_glif_state_available()
    )
    if not available:
        incompatibilities.append(
            f"{dynamics_mode} state operator unavailable; rebuild CUDA operators: "
            + glif_state_op_status()
        )
    if (
        dynamics_mode == "nest" and _gpu_compute_architecture() == 61
        and not fused_pascal_nest_launch_available()
    ):
        incompatibilities.append(
            "SM61 NEST requires rebuilt occupancy-aware launch capability"
        )
    if n_syn_basis != 4:
        incompatibilities.append(f"the synaptic basis has {n_syn_basis} columns, not 4")
    if option is True and incompatibilities:
        raise ValueError(
            "use_fused_state=True is incompatible with this model: "
            + "; ".join(incompatibilities)
        )
    return option is not False and not incompatibilities


def _resolve_fused_state_history(option, dynamics_mode, fused_state):
    if not isinstance(option, bool):
        raise ValueError("use_fused_state_history must be a boolean.")
    if option and (
        dynamics_mode != "nest" or not fused_state or not fused_nest_state_history_available()
    ):
        raise ValueError(
            "use_fused_state_history=True requires NEST, enabled fused state, "
            "and rebuilt state/history CUDA operators."
        )
    return option


class GLIF3Cell(tf.keras.layers.Layer):
    """GLIF3 neuron population with compatible legacy gradient controls.

    Parameters
    ----------
    spike_surrogate : {"gaussian", "triangular"}, optional
        Preferred surrogate selector; defaults to ``"gaussian"``.
    spike_surrogate_width : float, optional
        Preferred Gaussian width; defaults to 0.28.
    spike_surrogate_gain : float, optional
        Preferred surrogate gain; defaults to 0.05.
    recurrent_spike_gradient_scale : float, optional
        Preferred recurrent spike-gradient retention; defaults to 1.0.
    voltage_state_gradient_scale : float, optional
        Preferred voltage state-gradient retention in [0, 1]; defaults to 1.0.
    gauss_std : float, optional
        Deprecated compatibility alias for ``spike_surrogate_width``.
    dampening_factor : float, optional
        Deprecated compatibility alias for ``spike_surrogate_gain``.
    recurrent_dampening_factor : float, optional
        Deprecated compatibility alias for ``recurrent_spike_gradient_scale``.
    voltage_gradient_dampening : float, optional
        Deprecated removed-fraction control. Convert using
        ``voltage_state_gradient_scale = 1 - clip(value, 0, 1)``.
    pseudo_gauss : bool, optional
        Deprecated selector: True maps to ``spike_surrogate="gaussian"``,
        False to ``spike_surrogate="triangular"``.

    Notes
    -----
    Explicit legacy arguments emit a visible ``FutureWarning``. They remain
    supported, including their original positional slots and value conversions;
    no removal version is scheduled. Omitted legacy arguments do not warn.
    Supplying both names for one control raises ``ValueError``.
    See :ref:`dpointnet_training_standards--clear-names-for-gradient-controls`
    for migration guidance.
    """

    noise_state_index = 6

    def weight_loss_values(self, name="<recurrent>"):
        """Live optimizer variable; external loss metadata must use this row order."""
        return (
            self.recurrent_weight_values if name == "<recurrent>"
            else self.inputs[name]["input_weight_values"]
        )

    def weight_loss_indices(self, canonical_indices, name="<recurrent>"):
        """Compose canonical loss indices into live order once before loss tracing."""
        if not self._csr_master_weights:
            return tf.convert_to_tensor(canonical_indices)
        layout = (
            self.recurrent_master_layout if name == "<recurrent>"
            else self.inputs[name]["master_layout"]
        )
        return layout.canonical_indices_to_live(canonical_indices)

    def weight_loss_reference(self, canonical_reference, name="<recurrent>"):
        """Prepare canonical per-edge reference/group metadata in live loss order."""
        if not self._csr_master_weights:
            return tf.convert_to_tensor(canonical_reference)
        layout = (
            self.recurrent_master_layout if name == "<recurrent>"
            else self.inputs[name]["master_layout"]
        )
        if self._csr_host_lifecycle:
            if not tf.executing_eagerly():
                raise ValueError("Prepare per-edge loss references before tracing.")
            with tf.device("/CPU:0"):
                return tf.convert_to_tensor(layout.host_to_live(np.asarray(canonical_reference)))
        return layout.to_live(canonical_reference)

    def canonical_weight_values(self, name="<recurrent>"):
        master = (
            self.recurrent_weight_values if name == "<recurrent>"
            else self.inputs[name]["input_weight_values"]
        )
        if not self._csr_master_weights:
            return tf.convert_to_tensor(master)
        layout = (
            self.recurrent_master_layout if name == "<recurrent>"
            else self.inputs[name]["master_layout"]
        )
        if self._csr_host_lifecycle:
            if not tf.executing_eagerly():
                raise ValueError("Canonical export is a host boundary, not a live loss operation.")
            if self._compact_training:
                from ..compact_training import host_values

                live = host_values(master)
            else:
                live = master.numpy()
            with tf.device("/CPU:0"):
                return tf.convert_to_tensor(layout.host_to_canonical(live))
        return layout.to_canonical(master)

    def assign_canonical_weights(self, values, name="<recurrent>"):
        master = (
            self.recurrent_weight_values if name == "<recurrent>"
            else self.inputs[name]["input_weight_values"]
        )
        if self._csr_master_weights:
            layout = (
                self.recurrent_master_layout if name == "<recurrent>"
                else self.inputs[name]["master_layout"]
            )
            layout.assign_canonical(master, values)
        else:
            master.assign(values)
        self.refresh_recurrent_weight_shadow()

    def bind_optimizer_checkpoint_slots(self, optimizer, *, after_update=False):
        """Serialize optimizer slots of CSR-ordered masters in canonical order.

        ``RNN.train`` and ``TrainingEngine`` call this after building the optimizer and
        before its first update. Custom training loops that apply the optimizer
        themselves must call it after ``optimizer.build`` and before the first update;
        a ``tf.train.Checkpoint`` restore may come before or after it. No-op with
        canonical-order masters. See ``csr_master.bind_optimizer_checkpoint_slots``.
        """
        from ..csr_master import bind_optimizer_checkpoint_slots

        return bind_optimizer_checkpoint_slots(self, optimizer, after_update=after_update)

    def _trackable_children(self, save_type="checkpoint", **kwargs):
        children = super()._trackable_children(save_type, **kwargs)
        view = getattr(self, "_canonical_shadow_view", None)
        if view is not None and getattr(save_type, "value", save_type) == "checkpoint":
            children = dict(children)
            children.update(view.children)
            if "inputs" in children:
                children["inputs"] = self._canonical_inputs_checkpoint_view(children["inputs"])
        return children

    def _lookup_dependency(self, name, *args, **kwargs):
        view = getattr(self, "_canonical_shadow_view", None)
        if view is not None:
            if name in view.children:
                return view.children[name]
            if name == "inputs":
                tracked = super()._lookup_dependency(name, *args, **kwargs)
                return None if tracked is None else self._canonical_inputs_checkpoint_view(tracked)
        return super()._lookup_dependency(name, *args, **kwargs)

    def _canonical_inputs_checkpoint_view(self, tracked_inputs):
        """Per-input stand-ins when the inputs dict is tracked (TF-Keras 2)."""
        view = self._canonical_shadow_view
        if getattr(view, "inputs", None) is not None:
            return view.inputs
        from ..csr_master import CanonicalShadowCheckpoint, CheckpointChildrenView

        per_input = {}
        for name, item in tracked_inputs._trackable_children().items():
            net = self.inputs.get(name)
            children = dict(item._trackable_children())
            if net is not None and "master_layout" in net:
                master, layout = net["input_weight_values"], net["master_layout"]
                if self.variable_dtype != self.compute_dtype or master.trainable:
                    children["input_weight_values_compute"] = CanonicalShadowCheckpoint(
                        master, layout, self.compute_dtype, canonical_order=True,
                    )
                if self._use_fused_cuda and net.get("fused_connectivity") is not None:
                    children["csr_weight_values_compute"] = CanonicalShadowCheckpoint(
                        master, layout, self.compute_dtype, canonical_order=False,
                    )
            per_input[name] = CheckpointChildrenView(children)
        view.inputs = CheckpointChildrenView(per_input)
        return view.inputs

    def _register_canonical_shadow_checkpoints(self, individual_training):
        """Checkpoint stand-ins for the shadows a canonical-order cell would track."""
        from ..csr_master import CanonicalShadowCheckpoint

        children = {}
        master, layout = self.recurrent_weight_values, self.recurrent_master_layout
        if self.variable_dtype != self.compute_dtype or individual_training:
            children["recurrent_weight_values_compute"] = CanonicalShadowCheckpoint(
                master, layout, self.compute_dtype, canonical_order=True,
            )
        if self._use_fused_cuda:
            children["recurrent_csr_weight_values_compute"] = CanonicalShadowCheckpoint(
                master, layout, self.compute_dtype, canonical_order=False,
            )
        # SimpleNamespace keeps the stand-ins out of automatic attribute tracking.
        self._canonical_shadow_view = SimpleNamespace(children=children)

    def _own_store_variables(self):
        if hasattr(self, "_trainable_variables") and hasattr(self, "_non_trainable_variables"):
            return list(self._trainable_variables) + list(self._non_trainable_variables)
        # TF-Keras 2 lists attribute-tracked variables only after updating trackables,
        # as its load_own_variables does.
        update = getattr(self, "_update_trackables", None)
        if update is not None:
            update()
        return list(self._trainable_weights) + list(self._non_trainable_weights)

    @staticmethod
    def _canonical_store_layout(variable):
        from ..csr_master import _raw_variable

        return getattr(_raw_variable(variable), "_dpointnet_canonical_layout", None)

    def save_own_variables(self, store):
        """Keras weights files store CSR-ordered edge variables in canonical order."""
        if not getattr(self, "_csr_master_weights", False):
            return super().save_own_variables(store)
        for index, variable in enumerate(self._own_store_variables()):
            layout = self._canonical_store_layout(variable)
            value = np.asarray(variable.numpy())
            store[f"{index}"] = value if layout is None else layout.host_to_canonical(value)

    def load_own_variables(self, store):
        if not getattr(self, "_csr_master_weights", False):
            return super().load_own_variables(store)
        converted = {key: store[key] for key in store.keys()}
        for index, variable in enumerate(self._own_store_variables()):
            layout = self._canonical_store_layout(variable)
            key = f"{index}"
            if layout is not None and key in converted:
                converted[key] = layout.host_to_live(np.asarray(converted[key]))
        return super().load_own_variables(converted)

    def csr_host_lifecycle_metadata(self):
        """Exact owned payload bytes; not allocator, cache or driver measurements."""
        if not self._csr_master_weights:
            raise ValueError("CSR metadata accounting requires CSR masters.")
        surfaces = [
            ("<recurrent>", self.recurrent_master_layout, self._master_recurrent_connectivity,
             self.recurrent_indices, self.syn_ids, self._recurrent_export_factor),
            *[
                (name, net["master_layout"], net["master_connectivity"],
                 net["input_indices"], net["input_syn_ids"], net["export_factor"])
                for name, net in self.inputs.items()
            ],
        ]
        report = {}
        for name, layout, connectivity, indices, types, factor in surfaces:
            def payload(value):
                dtype = tf.as_dtype(value.dtype)
                return int(np.prod(value.shape)) * dtype.size
            host_bytes = payload(layout.csr_to_canonical)
            if not layout.host_lifecycle:
                host_bytes += payload(layout.canonical_to_csr)
            metadata_bytes = connectivity.get("metadata_bytes")
            if metadata_bytes is None:
                n, width, pairs = (
                    connectivity["n_edges"], connectivity["n_sources"], connectivity.get("n_pairs", 0)
                )
                metadata_bytes = (3 * n + width + 1 + (n + 2 * pairs if pairs else 0)) * (
                    tf.as_dtype(connectivity.get("index_dtype", "int64")).size
                )
            report[name] = {
                "edges": connectivity["n_edges"],
                "mapping_host_bytes": host_bytes,
                "persistent_inverse": not layout.host_lifecycle,
                "mapping_storage": str(layout.csr_to_canonical.dtype),
                "native_metadata_bytes": metadata_bytes,
                **({
                    "metadata_shape": connectivity["metadata_shape"],
                    "metadata_schema": connectivity["metadata_schema"],
                    **{key: connectivity[key] for key in (
                        "metadata_dtype", "type_dtype", "type_byte_offset",
                        "type_payload_bytes", "metadata_padding_bytes", "metadata_payload_bytes",
                        "type_logical_min", "type_logical_max",
                    )},
                    "canonical_edge_id_offset": connectivity["canonical_edge_id_offset"],
                    "canonical_edge_ids_present": connectivity["device_edge_ids"],
                    "metadata_resource_ids": [
                        id(handle) for handle in connectivity.metadata_resource_handles
                    ],
                    "metadata_resource_devices": [
                        handle.device for handle in connectivity.metadata_resource_handles
                    ],
                } if self._use_fused_cuda else {}),
                "native_incoming_bytes": sum(
                    payload(connectivity[key]) for key in (
                        "incoming_pre_ids", "incoming_edge_ids", "incoming_types"
                    ) if key in connectivity
                ),
                "native_canonical_edge_id_bytes": (
                    0 if layout.host_lifecycle and self._use_fused_cuda else
                    connectivity["n_edges"] * tf.as_dtype(connectivity.get("index_dtype", "int64")).size
                ),
                "endpoint_host_bytes": payload(indices) if "CPU:" in indices.device else 0,
                "endpoint_device_bytes": payload(indices) if "GPU:" in indices.device else 0,
                "type_host_bytes": payload(types) if "CPU:" in types.device else 0,
                "type_device_bytes": payload(types) if "GPU:" in types.device else 0,
                "export_factor_host_bytes": int(factor.nbytes),
            }
        return report

    def _tracked_weight(self, initial_value, name, trainable, dtype, constraint=None):
        initial_value = np.asarray(initial_value)
        initializer = tf.keras.initializers.Constant(initial_value)
        if getattr(self, "_compact_training", False):
            # Keras' Constant casts on the device and multiplies by ones: several edge-sized
            # temporaries. Round once on the host (the same value) and copy it in from the host.
            host_value = initial_value.astype(tf.as_dtype(dtype).as_numpy_dtype)

            def initializer(shape, dtype=None):
                with tf.device("/CPU:0"):
                    return tf.constant(host_value)
        kwargs = {
            "name": name,
            "shape": initial_value.shape,
            "dtype": dtype,
            "initializer": initializer,
            "trainable": trainable,
            "constraint": constraint,
        }
        try:
            return self.add_weight(autocast=False, **kwargs)
        except TypeError as exc:
            if "autocast" not in str(exc):
                raise
            return self.add_weight(experimental_autocast=False, **kwargs)

    def _untracked_variable(self, variable):
        return variable

    def create_compute_shadow(self, initial_value, *, name, dtype=None):
        """Create a nontrainable compute copy, not a canonical weight resource.

        ``dtype`` defaults to the cell's compute dtype. The caller owns refresh
        after master updates/assignment/restore and explicit checkpoint coverage.
        Creation does not register a new projection or its gradient mapping.
        """
        dtype = self.compute_dtype if dtype is None else dtype
        return self._untracked_variable(
            tf.Variable(tf.cast(initial_value, dtype), trainable=False, name=name)
        )

    @property
    def _guarded_type_indexed_dispatch(self):
        """Hoist the type-identity predicate onto the GPU for device-side dispatch.

        Admitted for the standard single-replica automatic TensorFlow 2.21 model on
        any GPU the loaded fat library supports (``fused_nest_device_dispatch_available``
        checks the library); the conditional type-indexed path otherwise costs a host
        round trip per time step in both the forward and the backward loop.
        """
        return bool(
            self.acceleration_report is not None
            and self.acceleration_report["profile"] == "auto"
            and self.acceleration_report["architecture"] is not None
            and self.acceleration_report["tensorflow"].startswith("2.21.")
            and self.temporal_gradient_precision == "compute"
            and self._performance_auto_context is not None
            and self._performance_auto_context["standard_cell"]
            and self._performance_auto_context["single_replica"]
        )

    @property
    def native_execution_options(self):
        """Return a snapshot of the base cell's selected native execution flags.

        This works for explicit profiles as well as auto. It describes selection,
        not proof of kernel execution or a subclass's separate projection.
        """
        options = {
            "use_fused_cuda": self._use_fused_cuda,
            "use_fused_state": self._use_fused_state,
            "use_fused_state_history": self._use_fused_state_history,
            "use_pair_projection": self._use_pair_projection,
            "use_fused_nest_event_vjp": self.use_fused_nest_event_vjp,
        }
        for name in (
            "use_direct_state_rnn_loop", "use_native_voltage_penalty",
            "use_combined_current_sweep", "use_direct_csr_recurrent_gradient",
            "use_active_row_forward", "use_forward_run_aggregation",
            "use_device_active_queue_forward", "use_fused_current_accumulation",
            "use_prepacked_nest_coefficients", "use_type_indexed_nest_coefficients",
            "use_static_type_indexed_nest_dispatch", "use_cooperative_row_projection",
            "use_fanout_row_projection", "use_target_gather_projection",
            "use_scalar_input_projection", "use_locality_row_schedule",
        ):
            options[name] = getattr(self, "_" + name)
        options.update(
            use_fused_recurrent_accumulation=self.use_fused_recurrent_accumulation,
            use_javier_recurrent_vjp=self.use_javier_recurrent_vjp,
            use_csr_master_weights=self._csr_master_weights,
            use_uint8_synapse_types=self._uint8_synapse_types,
            use_adaptive_routing=self._adaptive_routing,
        )
        return options

    def __init__(
        self,
        glif_network,
        inputs,
        dt=1.0,
        gauss_std=UNSET,
        dampening_factor=UNSET,
        recurrent_dampening_factor=UNSET,
        voltage_gradient_dampening=UNSET,
        # input_weight_scale=1.0,
        recurrent_weight_scale=1.0,
        lr_scale=1.0,
        max_delay=5,
        # bkg_firing_rate=250,
        pseudo_gauss=UNSET,
        train_recurrent=True,
        train_recurrent_per_type=False,
        # train_input=False,
        # train_noise=True,
        noise_seed=0,
        hard_reset=UNSET,
        tau_basis=None,
        synaptic_basis_weights=None,
        use_fused_cuda=UNSET,
        use_fused_state=UNSET,
        use_fused_nest_event_vjp=UNSET,
        use_pair_projection=UNSET,
        use_packed_sm120_backward=UNSET,
        use_packed_sm120_external_backward=UNSET,
        use_fixed4_input_forward=UNSET,
        use_fused_current_accumulation=UNSET,
        use_direct_csr_recurrent_gradient=UNSET,
        use_small_batch_recurrent_backward=False,
        use_active_row_forward=UNSET,
        use_forward_run_aggregation=UNSET,
        use_device_active_queue_forward=UNSET,
        use_uniform_input_delay_projection=False,
        batch_size=None,
        track_voltage_penalty=True,
        voltage_penalty_mode="range",
        return_voltage_sequences=False,
        dynamics_mode="nest",
        state_precision=None,
        detach_reset=True,
        detach_asc_reset=False,
        temporal_gradient_precision="compute",
        temporal_checkpoint_chunk_size=25,
        temporal_pack_spike_checkpoints=False,
        current_replay_mode=None,
        use_fused_recurrent_accumulation=UNSET,
        use_javier_recurrent_vjp=UNSET,
        use_prepacked_nest_coefficients=UNSET,
        use_type_indexed_nest_coefficients=UNSET,
        require_type_indexed_nest_coefficients=False,
        use_static_type_indexed_nest_dispatch=UNSET,
        use_direct_state_rnn_loop=UNSET,
        use_native_voltage_penalty=UNSET,
        online_voltage_losses=None,
        use_fused_state_history=UNSET,
        use_device_poisson=False,
        # current_input=False,
        *,
        use_prepared_cpu_poisson=UNSET,
        use_cooperative_row_projection=UNSET,
        use_fanout_row_projection=UNSET,
        use_target_gather_projection=UNSET,
        use_csr_master_weights=UNSET,
        use_uint8_synapse_types=UNSET,
        use_adaptive_routing=UNSET,
        use_scalar_input_projection=UNSET,
        use_locality_row_schedule=UNSET,
        spike_surrogate=UNSET,
        spike_surrogate_width=UNSET,
        spike_surrogate_gain=UNSET,
        recurrent_spike_gradient_scale=UNSET,
        voltage_state_gradient_scale=UNSET,
        hard_reset_gradient_mode=UNSET,
        acceleration_profile="auto",
        _canonical_gradient_boundary=False,
        use_combined_current_sweep=UNSET,
        combined_current_target_tile_size=UNSET,
        _host_index_variables=None,
        _performance_auto_context=None,
        _compact_recurrent=None,
        recurrent_layout="standard",
    ):
        execution = {
            name: value for name, value in locals().items()
            if name.startswith("use_") and value is not UNSET
        }
        super().__init__()
        self._performance_auto_context = _performance_auto_context
        self._declared_sequence_length = (_performance_auto_context or {}).get("sequence_length")
        self._declared_batch_size = (
            int(batch_size) if isinstance(batch_size, Integral) and not isinstance(batch_size, bool)
            and batch_size > 0 else None
        )
        self._compact_recurrent = _compact_recurrent
        if recurrent_layout not in ("standard", "compact"):
            raise ValueError('recurrent_layout must be "standard" or "compact".')
        self._compact_training = recurrent_layout == "compact"
        if self._compact_training:
            # Compact projections carry no tape gradient; other routes would drop the weight credit.
            self.direct_route_gradients_only = True
        validate_bool_option(_canonical_gradient_boundary, "_canonical_gradient_boundary")
        from .nest_dynamics import resolve_hard_reset_options

        hard_reset, hard_reset_gradient_mode = resolve_hard_reset_options(
            hard_reset, hard_reset_gradient_mode, dynamics_mode=dynamics_mode
        )
        self.hard_reset_gradient_mode = hard_reset_gradient_mode
        if hard_reset_gradient_mode == "soft_surrogate":
            io.log_info(
                "Hard-reset soft-surrogate gradients: forward reset "
                "and refractory clamping remain hard; voltage derivatives follow "
                "the unclamped integration and soft-reset rule."
            )
        gauss_std = resolve_renamed_option(
            "spike_surrogate_width", spike_surrogate_width, "gauss_std", gauss_std, 0.28,
            stacklevel=3,
        )
        dampening_factor = resolve_renamed_option(
            "spike_surrogate_gain", spike_surrogate_gain, "dampening_factor", dampening_factor, 0.05,
            stacklevel=3,
        )
        recurrent_dampening_factor = resolve_renamed_option(
            "recurrent_spike_gradient_scale", recurrent_spike_gradient_scale,
            "recurrent_dampening_factor", recurrent_dampening_factor, 1.0,
            stacklevel=3,
        )
        voltage_scale = resolve_renamed_option(
            "voltage_state_gradient_scale", voltage_state_gradient_scale,
            "voltage_gradient_dampening", voltage_gradient_dampening, 1.0,
            transform=lambda value: 1.0 - np.clip(value, 0.0, 1.0),
            stacklevel=3,
        )
        if not np.isfinite(voltage_scale) or not 0.0 <= voltage_scale <= 1.0:
            raise ValueError("voltage_state_gradient_scale must be finite and between 0 and 1.")
        if voltage_gradient_dampening is UNSET:
            voltage_gradient_dampening = 1.0 - voltage_scale
        surrogate = resolve_renamed_option(
            "spike_surrogate", spike_surrogate, "pseudo_gauss", pseudo_gauss, "gaussian",
            transform=lambda value: "gaussian" if validate_bool_option(value, "pseudo_gauss") else "triangular",
            stacklevel=3,
        )
        if surrogate not in ("gaussian", "triangular"):
            raise ValueError('spike_surrogate must be "gaussian" or "triangular".')
        pseudo_gauss = surrogate == "gaussian"
        self.spike_surrogate = surrogate
        self.spike_surrogate_width = gauss_std
        self.spike_surrogate_gain = dampening_factor
        self.recurrent_spike_gradient_scale = recurrent_dampening_factor
        self.voltage_state_gradient_scale = voltage_scale
        if state_precision is None:
            state_precision = "selective" if self.compute_dtype == "float16" and self.variable_dtype == "float32" else "compute"
        from ..acceleration import resolve_acceleration_options

        if isinstance(tau_basis, (str, Path)):
            tau_basis = np.load(tau_basis)
        execution.update(
            acceleration_profile=acceleration_profile,
            dynamics_mode=dynamics_mode,
            state_precision=state_precision,
            temporal_gradient_precision=temporal_gradient_precision,
            train_recurrent=train_recurrent,
            train_recurrent_per_type=train_recurrent_per_type,
            track_voltage_penalty=track_voltage_penalty,
            hard_reset_gradient_mode=hard_reset_gradient_mode,
        )
        if combined_current_target_tile_size is not UNSET:
            execution["combined_current_target_tile_size"] = combined_current_target_tile_size
        requested_execution = dict(execution)
        execution, self.acceleration_report = resolve_acceleration_options(
            execution, compute_dtype=self.compute_dtype, variable_dtype=self.variable_dtype,
            batch_size=batch_size,
            basis_width=None if tau_basis is None else np.asarray(tau_basis).size,
            train_recurrent_per_type=train_recurrent_per_type,
            canonical_gradient_boundary=_canonical_gradient_boundary,
            performance_context=_performance_auto_context,
            synapse_type_range=_synapse_type_range(glif_network, inputs),
        )
        if _compact_recurrent is not None:
            if train_recurrent or train_recurrent_per_type or _canonical_gradient_boundary:
                raise ValueError("Compact recurrent connectivity is frozen inference-only.")
            from ..compact_inference import RECURRENT_OPTIONS
            # After the automatic resolver: explicit requests still raise, automatic
            # selections that need standard recurrent connectivity are switched off.
            for name in RECURRENT_OPTIONS:
                if requested_execution.get(name) not in (None, False, "auto"):
                    raise ValueError(
                        f"{name}={requested_execution[name]!r} is incompatible with compact inference.")
                execution[name] = False
                if self.acceleration_report is not None:
                    self.acceleration_report["selected"][name] = False
                    self.acceleration_report["reasons"][name] = (
                        "compact frozen inference connectivity replaces the standard recurrent route")
        if self._compact_training:
            self._resolve_compact_training_options(
                execution, requested_execution, _compact_recurrent=_compact_recurrent,
                dynamics_mode=dynamics_mode, train_recurrent_per_type=train_recurrent_per_type,
                temporal_gradient_precision=temporal_gradient_precision,
                canonical_gradient_boundary=_canonical_gradient_boundary,
            )
        for name in ("use_csr_master_weights", "use_uint8_synapse_types", "use_adaptive_routing"):
            validate_bool_option(execution.get(name, False), name)
        self._csr_master_weights = execution.get("use_csr_master_weights", False)
        # The host-prepared lifecycle is the only CSR-master lifecycle.
        self._csr_host_lifecycle = self._csr_master_weights
        self._uint8_synapse_types = execution.get("use_uint8_synapse_types", False)
        self._adaptive_routing = execution.get("use_adaptive_routing", False)
        if self._uint8_synapse_types and not self._csr_master_weights:
            raise ValueError(
                "use_uint8_synapse_types=True requires use_csr_master_weights=True."
            )
        if self._adaptive_routing and not self._uint8_synapse_types:
            raise ValueError(
                "use_adaptive_routing=True requires use_uint8_synapse_types=True "
                "(and therefore use_csr_master_weights=True)."
            )
        use_fused_cuda = execution.get("use_fused_cuda", False)
        use_fused_state = execution.get("use_fused_state", False)
        use_fused_nest_event_vjp = execution.get("use_fused_nest_event_vjp", False)
        use_fixed4_input_forward = execution.get("use_fixed4_input_forward", False)
        use_fused_current_accumulation = execution.get("use_fused_current_accumulation", False)
        use_combined_current_sweep = execution.get("use_combined_current_sweep", False)
        combined_current_target_tile_size = execution.get("combined_current_target_tile_size", 2048)
        # Auto resolves these to True/False; prepared Poisson resolves to "auto",
        # which falls back silently where an explicit True would raise.
        use_prepared_cpu_poisson = execution.get("use_prepared_cpu_poisson", False)
        use_cooperative_row_projection = execution.get("use_cooperative_row_projection", False)
        use_fanout_row_projection = execution.get("use_fanout_row_projection", False)
        use_target_gather_projection = execution.get("use_target_gather_projection", False)
        use_direct_csr_recurrent_gradient = execution.get("use_direct_csr_recurrent_gradient", False)
        use_active_row_forward = execution.get("use_active_row_forward", False)
        use_forward_run_aggregation = execution.get("use_forward_run_aggregation", False)
        use_device_active_queue_forward = execution.get("use_device_active_queue_forward", False)
        use_fused_recurrent_accumulation = execution.get("use_fused_recurrent_accumulation", False)
        use_javier_recurrent_vjp = execution.get("use_javier_recurrent_vjp", False)
        if self._csr_master_weights:
            unsupported = [
                requirement for requirement, ok in (
                    ("NEST dynamics", dynamics_mode == "nest"),
                    ("compute temporal gradients", temporal_gradient_precision == "compute"),
                    ("per-edge recurrent weights", not train_recurrent_per_type),
                    ("one replica", tf.distribute.get_strategy().num_replicas_in_sync == 1),
                    ("FP32 master variables", tf.as_dtype(self.variable_dtype) == tf.float32),
                ) if not ok
            ]
            if unsupported:
                raise ValueError(
                    "use_csr_master_weights=True requires " + ", ".join(unsupported)
                    + "; set use_csr_master_weights=False to keep canonical-order masters."
                )
            if use_fused_cuda and not use_combined_current_sweep and not self._compact_training:
                raise ValueError(
                    "use_csr_master_weights=True with native CUDA requires the combined current "
                    "sweep (use_combined_current_sweep); set use_csr_master_weights=False."
                )
            if self._uint8_synapse_types and not use_fused_cuda:
                raise ValueError(
                    "use_uint8_synapse_types=True requires native fused CUDA and the combined sweep."
                )
            if self._adaptive_routing:
                if not (use_fused_cuda and use_combined_current_sweep):
                    raise ValueError(
                        "use_adaptive_routing=True requires native fused CUDA and the combined sweep."
                    )
                from ..custom_ops.csr_spike_ops import require_adaptive_routing

                require_adaptive_routing()
            if not use_fused_cuda and tf.config.get_visible_devices("GPU"):
                raise ValueError(
                    "use_csr_master_weights=True without native fused CUDA selects the CPU "
                    "reference implementation, which is only available with no visible GPU. "
                    "Enable the native combined sweep or set use_csr_master_weights=False."
                )
            if not use_fused_cuda:
                from ..custom_ops.master_projection import reference_available

                if not reference_available():
                    raise RuntimeError(
                        "use_csr_master_weights=True without native fused CUDA uses the CPU "
                        "reference kernels in _csr_spike_ops.so, which could not be loaded for "
                        "this TensorFlow or lack the dpointnet_master_projection/"
                        "dpointnet_master_projection_grad reference ops; rebuild the operators "
                        "or set use_csr_master_weights=False."
                    )
                use_direct_csr_recurrent_gradient = False
                use_fused_recurrent_accumulation = False
                use_javier_recurrent_vjp = False
                if self.acceleration_report is not None:
                    for name in (
                        "use_direct_csr_recurrent_gradient",
                        "use_fused_recurrent_accumulation", "use_javier_recurrent_vjp",
                    ):
                        self.acceleration_report["selected"][name] = False
        if self.acceleration_report is not None:
            self.acceleration_report["csr_master_weights"] = (
                CSR_MASTER_SCHEMA if self._csr_master_weights else "disabled"
            )
            self.acceleration_report["csr_master_projection"] = (
                "disabled" if not self._csr_master_weights
                else "optimized_combined_csr_fp32_master" if use_fused_cuda
                else "cpu_reference_csr_fp32_master"
            )
            self.acceleration_report["csr_uint8_types"] = (
                "csr_live_uint8_type_tail_v1" if self._uint8_synapse_types else "disabled"
            )
            self.acceleration_report["adaptive_routing"] = (
                ADAPTIVE_ROUTING_SCHEMA if self._adaptive_routing else "disabled"
            )
        use_prepacked_nest_coefficients = execution.get("use_prepacked_nest_coefficients", False)
        use_type_indexed_nest_coefficients = execution.get("use_type_indexed_nest_coefficients", False)
        use_static_type_indexed_nest_dispatch = execution.get("use_static_type_indexed_nest_dispatch", False)
        use_direct_state_rnn_loop = execution.get("use_direct_state_rnn_loop", False)
        use_native_voltage_penalty = execution.get("use_native_voltage_penalty", False)
        use_fused_state_history = execution.get("use_fused_state_history", False)
        use_pair_projection = execution.get("use_pair_projection", "auto")
        use_packed_sm120_backward = execution.get("use_packed_sm120_backward", "auto")
        use_packed_sm120_external_backward = execution.get("use_packed_sm120_external_backward", "auto")
        self._online_voltage_losses = list(online_voltage_losses or ())

        if state_precision not in ("compute", "selective"):
            raise ValueError("state_precision must be 'compute' or 'selective'.")
        if state_precision == "selective" and (
            tf.as_dtype(self.compute_dtype) != tf.float16
            or tf.as_dtype(self.variable_dtype) != tf.float32
        ):
            raise ValueError("state_precision='selective' requires mixed_float16.")
        for name, value in (
            ("detach_reset", detach_reset),
            ("detach_asc_reset", detach_asc_reset),
            ("use_fused_nest_event_vjp", use_fused_nest_event_vjp),
            ("use_javier_recurrent_vjp", use_javier_recurrent_vjp),
            ("use_device_poisson", use_device_poisson),
            *(() if use_prepared_cpu_poisson == "auto" else (("use_prepared_cpu_poisson", use_prepared_cpu_poisson),)),
            ("use_prepacked_nest_coefficients", use_prepacked_nest_coefficients),
            ("use_type_indexed_nest_coefficients", use_type_indexed_nest_coefficients),
            (
                "require_type_indexed_nest_coefficients",
                require_type_indexed_nest_coefficients,
            ),
            (
                "use_static_type_indexed_nest_dispatch",
                use_static_type_indexed_nest_dispatch,
            ),
            ("use_direct_state_rnn_loop", use_direct_state_rnn_loop),
            ("use_native_voltage_penalty", use_native_voltage_penalty),
        ):
            validate_bool_option(value, name)
        if not np.isfinite(gauss_std) or gauss_std <= 0:
            raise ValueError("gauss_std must be finite and positive.")
        if not np.isfinite(dampening_factor) or dampening_factor < 0:
            raise ValueError("dampening_factor must be finite and nonnegative.")
        self.state_precision = state_precision
        self._use_device_poisson = use_device_poisson
        if use_prepared_cpu_poisson == "auto" and use_device_poisson:
            use_prepared_cpu_poisson = False
        self._use_prepared_cpu_poisson = use_prepared_cpu_poisson
        if use_prepared_cpu_poisson is True and use_device_poisson:
            raise ValueError("Prepared CPU Poisson cannot be combined with device Poisson.")
        self.use_fused_nest_event_vjp = use_fused_nest_event_vjp
        self._use_type_indexed_nest_coefficients = use_type_indexed_nest_coefficients
        self._require_type_indexed_nest_coefficients = require_type_indexed_nest_coefficients
        self._use_static_type_indexed_nest_dispatch = use_static_type_indexed_nest_dispatch
        self._use_prepacked_nest_coefficients = (
            use_prepacked_nest_coefficients or use_type_indexed_nest_coefficients
        )
        self._use_direct_state_rnn_loop = use_direct_state_rnn_loop
        self._use_native_voltage_penalty = use_native_voltage_penalty
        self._rollout_nest_coefficients = None
        if temporal_gradient_precision not in ("compute", "float32"):
            raise ValueError(
                "temporal_gradient_precision must be 'compute' or 'float32'."
            )
        if temporal_gradient_precision == "float32":
            if state_precision != "selective":
                raise ValueError(
                    "FP32 temporal gradients require state_precision='selective'."
                )
            if (
                use_packed_sm120_backward is True
                or use_packed_sm120_external_backward is True
                or use_small_batch_recurrent_backward is True
            ):
                raise ValueError(
                    "FP32 temporal gradients require generic FP32 backward kernels; "
                    "explicit FP16 packed/small-batch backward requests are incompatible."
                )
        if (
            isinstance(temporal_checkpoint_chunk_size, bool)
            or not isinstance(temporal_checkpoint_chunk_size, (int, np.integer))
            or temporal_checkpoint_chunk_size < 1
        ):
            raise ValueError(
                "temporal_checkpoint_chunk_size must be a positive integer."
            )
        self.temporal_gradient_precision = temporal_gradient_precision
        validate_bool_option(use_fused_recurrent_accumulation, "use_fused_recurrent_accumulation")
        self.use_fused_recurrent_accumulation = use_fused_recurrent_accumulation
        self.use_javier_recurrent_vjp = use_javier_recurrent_vjp
        if use_javier_recurrent_vjp and not use_fused_recurrent_accumulation:
            raise ValueError(
                "use_javier_recurrent_vjp requires use_fused_recurrent_accumulation."
            )
        if use_fused_recurrent_accumulation:
            supported_temporal_route = (
                temporal_gradient_precision == "float32" or use_direct_state_rnn_loop
            )
            if (
                not supported_temporal_route
                or not use_direct_csr_recurrent_gradient
                or not (isinstance(batch_size, Integral) and not isinstance(batch_size, bool) and batch_size >= 1)
                or not train_recurrent
                or train_recurrent_per_type
            ):
                raise ValueError(
                    "Fused recurrent accumulation requires FP32 temporal carry or "
                    "the direct state RNN loop, a positive static batch, direct CSR and "
                    "trainable per-edge recurrent weights."
                )
        if current_replay_mode not in (None, "record", "recompute"):
            raise ValueError("current_replay_mode must be None, 'record' or 'recompute'.")
        self.current_replay_mode_requested = current_replay_mode
        if current_replay_mode is None:
            current_replay_mode = (
                "record" if temporal_gradient_precision == "float32" else None
            )
        elif temporal_gradient_precision != "float32":
            raise ValueError(
                f"current_replay_mode={current_replay_mode!r} requires "
                "temporal_gradient_precision='float32'; omit it or use None "
                "for the ordinary compute route, where current replay is inactive."
            )
        if current_replay_mode == "recompute":
            warnings.warn(
                "current_replay_mode='recompute' is approximate: atomic current "
                "projection is not bitwise deterministic. Use 'record' to replay "
                "the original forward currents.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.current_replay_mode = current_replay_mode
        self.temporal_checkpoint_chunk_size = int(temporal_checkpoint_chunk_size)
        validate_bool_option(temporal_pack_spike_checkpoints, "temporal_pack_spike_checkpoints")
        self.temporal_pack_spike_checkpoints = bool(temporal_pack_spike_checkpoints)
        self._temporal_continuous_inputs = any(
            item.get("options", {}).get("input_type", item["input_type"]) == "current"
            and item["n_inputs"] > 0
            for item in inputs.values()
        )
        self.detach_reset = detach_reset
        self.detach_asc_reset = detach_asc_reset
        self.state_dtype = (
            tf.float32
            if state_precision == "selective"
            else tf.as_dtype(self.compute_dtype)
        )
        # Keras must not narrow the heterogeneous recurrent state on cell entry.
        self._autocast = False
        self.autocast = False
        if dynamics_mode not in ("nest", "legacy"):
            raise ValueError("dynamics_mode must be 'nest' or 'legacy'")
        self.dynamics_mode = dynamics_mode
        self.spike_time_offset_steps = int(dynamics_mode == "nest")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if hard_reset is None:
            hard_reset = dynamics_mode == "nest"
        validate_bool_option(use_small_batch_recurrent_backward, "use_small_batch_recurrent_backward")
        self._use_small_batch_recurrent_backward = use_small_batch_recurrent_backward
        validate_bool_option(use_active_row_forward, "use_active_row_forward")
        self._use_active_row_forward = use_active_row_forward
        validate_bool_option(use_forward_run_aggregation, "use_forward_run_aggregation")
        self._use_forward_run_aggregation = use_forward_run_aggregation
        validate_bool_option(use_combined_current_sweep, "use_combined_current_sweep")
        self._use_combined_current_sweep = use_combined_current_sweep
        scalar = execution.get("use_scalar_input_projection", False)
        self._scalar_input_projection_auto = scalar == "auto"
        if self._scalar_input_projection_auto:
            from ..custom_ops.csr_spike_ops import scalar_input_projection_available

            # Resolved at build: enabled only when an eligible named input exists.
            scalar = bool(
                use_combined_current_sweep and self._adaptive_routing
                and scalar_input_projection_available()
            )
        self._use_scalar_input_projection = scalar
        validate_bool_option(self._use_scalar_input_projection, "use_scalar_input_projection")
        self._scalar_input_source = None
        if self._use_scalar_input_projection:
            from ..custom_ops.csr_spike_ops import scalar_input_projection_available

            if not use_combined_current_sweep or not self._adaptive_routing:
                raise ValueError(
                    "use_scalar_input_projection=True requires the adaptive combined current sweep."
                )
            if not scalar_input_projection_available():
                raise RuntimeError("Rebuild both CUDA operators for scalar input projection.")
        schedule = execution.get("use_locality_row_schedule", False)
        self._locality_row_schedule_auto = schedule == "auto"
        if not self._locality_row_schedule_auto:
            validate_bool_option(schedule, "use_locality_row_schedule")
        self._use_locality_row_schedule = schedule
        self.recurrent_row_schedule = "natural order (row schedule not requested)"
        if schedule is True:
            from ..custom_ops.csr_spike_ops import scheduled_accumulate_backward_available

            if not (self._csr_master_weights and self.use_javier_recurrent_vjp):
                raise ValueError(
                    "use_locality_row_schedule=True requires CSR-master weights and the FP16 "
                    "Javier-derived recurrent backward (use_javier_recurrent_vjp)."
                )
            if not scheduled_accumulate_backward_available():
                raise RuntimeError("Rebuild the CSR operators for the row-scheduled accumulate backward.")
        validate_bool_option(use_cooperative_row_projection, "use_cooperative_row_projection")
        self._use_cooperative_row_projection = use_cooperative_row_projection
        validate_bool_option(use_fanout_row_projection, "use_fanout_row_projection")
        self._use_fanout_row_projection = use_fanout_row_projection
        if use_fanout_row_projection:
            from ..custom_ops.csr_spike_ops import fanout_combined_sweep_available

            if not use_combined_current_sweep:
                raise ValueError("Fanout row projection requires the combined current sweep.")
            if not fanout_combined_sweep_available():
                raise RuntimeError("Rebuild both CUDA operators for fanout row projection.")
        validate_bool_option(use_target_gather_projection, "use_target_gather_projection")
        self._use_target_gather_projection = use_target_gather_projection
        if use_target_gather_projection:
            from ..custom_ops.csr_spike_ops import gather_combined_sweep_available

            if not use_combined_current_sweep:
                raise ValueError("Target gather projection requires the combined current sweep.")
            if not gather_combined_sweep_available():
                raise RuntimeError("Rebuild both CUDA operators for target gather projection.")
        if use_cooperative_row_projection:
            from ..custom_ops.csr_spike_ops import cooperative_combined_sweep_available

            if not use_combined_current_sweep:
                raise ValueError("Cooperative row projection requires the combined current sweep.")
            if not cooperative_combined_sweep_available():
                raise RuntimeError("Rebuild both CUDA operators for cooperative row projection.")
        self.combined_current_target_tile_size = validate_combined_target_tile_size(
            combined_current_target_tile_size
        )
        if not use_combined_current_sweep and self.combined_current_target_tile_size != 2048:
            raise ValueError(
                "combined_current_target_tile_size requires use_combined_current_sweep=True."
            )
        if use_combined_current_sweep:
            if dynamics_mode != "nest" or temporal_gradient_precision == "float32":
                raise ValueError("Combined current sweep requires NEST and compute temporal gradients.")
            if not combined_sweep_available():
                raise RuntimeError("Rebuild both CUDA operators for use_combined_current_sweep=True.")
            if not 1 <= len(inputs) <= 7:
                raise ValueError("Combined current sweep requires one to seven named spike inputs.")
            if self.acceleration_report is not None:
                self.acceleration_report["selected"]["use_combined_current_sweep"] = True
                self.acceleration_report["selected"]["combined_current_target_tile_size"] = (
                    self.combined_current_target_tile_size
                )
        validate_bool_option(use_device_active_queue_forward, "use_device_active_queue_forward")
        self._use_device_active_queue_forward = use_device_active_queue_forward
        validate_bool_option(use_uniform_input_delay_projection, "use_uniform_input_delay_projection")
        self._use_uniform_input_delay_projection = (
            use_uniform_input_delay_projection
        )
        self.__seq_idx = 0
        use_pair_projection = _validate_pair_projection_option(use_pair_projection)
        self._use_packed_sm120_backward = _validate_packed_sm120_option(
            use_packed_sm120_backward
        )
        self._use_fixed4_input_forward = _validate_fixed4_forward_option(
            use_fixed4_input_forward
        )
        self._use_fused_current_accumulation = (
            _validate_fused_current_accumulation_option(use_fused_current_accumulation)
        )
        self._use_direct_csr_recurrent_gradient = _validate_direct_csr_gradient_option(
            use_direct_csr_recurrent_gradient
        )
        use_fused_cuda = _validate_fused_cuda_option(use_fused_cuda)
        fused_dtype_error = _fused_cuda_dtype_error(
            self.compute_dtype, self.variable_dtype
        )
        fused_available = fused_cuda_available() and fused_dtype_error is None
        if use_fused_cuda is True and not fused_available:
            unavailable_reason = fused_dtype_error or cuda_op_status()
            raise RuntimeError(
                "use_fused_cuda=True but the fused DPointNet CUDA operator "
                f"is unavailable: {unavailable_reason}"
            )
        self._use_fused_cuda = fused_available and (
            use_fused_cuda is True or use_fused_cuda == "auto"
        )
        if self._compact_training and not self._use_fused_cuda:
            raise RuntimeError(
                'recurrent_layout="compact" requires the native DPointNet state operators: '
                + (fused_dtype_error or cuda_op_status())
            )
        if self._use_combined_current_sweep and not self._use_fused_cuda:
            raise ValueError("Combined current sweep requires fused CUDA currents.")
        if self._use_fused_current_accumulation and not self._use_fused_cuda:
            raise ValueError(
                "use_fused_current_accumulation=True requires fused CUDA currents."
            )
        if self._use_direct_csr_recurrent_gradient and not self._use_fused_cuda:
            raise ValueError(
                "use_direct_csr_recurrent_gradient=True requires fused CUDA currents."
            )
        if use_small_batch_recurrent_backward and (
            not self._use_fused_cuda or batch_size not in range(1, 9)
        ):
            raise ValueError(
                "Small-batch recurrent backward requires fused CUDA and batch size 1..8."
            )
        if use_active_row_forward and (
            not self._use_fused_cuda or batch_size not in range(1, 33)
        ):
            raise ValueError(
                "Active-row forward requires fused CUDA and batch size 1..32."
            )
        if use_forward_run_aggregation and not self._use_fused_cuda:
            raise ValueError(
                "use_forward_run_aggregation=True requires fused CUDA currents."
            )
        if use_device_active_queue_forward and (
            not self._use_fused_cuda or batch_size not in range(1, 33)
        ):
            raise ValueError(
                "use_device_active_queue_forward=True requires fused CUDA and batch size 1..32."
            )
        if use_fused_cuda == "auto" and not self._use_fused_cuda:
            unavailable_reason = fused_dtype_error or cuda_op_status()
            io.log_warning(
                "DPointNet fused CUDA currents are unavailable; using the "
                f"TensorFlow fallback. Status: {unavailable_reason}"
            )
        elif self._use_fused_cuda:
            io.log_info(f"DPointNet fused CUDA currents enabled ({cuda_op_status()}).")

        _node_params = dict(glif_network["node_params"])
        if state_precision == "selective":
            _node_params = {
                name: np.asarray(value, dtype=np.float64)
                for name, value in _node_params.items()
            }

        voltage_scale = _node_params["V_th"] - _node_params["E_L"]

        ## TODO: Don't update the dictionary, just make adjusted_asc_amps a variable
        _node_params["asc_amps"] = _node_params["asc_amps"] / voltage_scale[..., None]

        self._node_type_ids = np.array(glif_network["node_type_ids"])
        (
            self._nest_unique_type_ids,
            self._nest_type_first_indices_np,
            self._nest_type_indices_np,
        ) = np.unique(self._node_type_ids, return_index=True, return_inverse=True)
        self._nest_type_indices = tf.constant(self._nest_type_indices_np, dtype=tf.int64)
        self._nest_type_first_indices = tf.constant(
            self._nest_type_first_indices_np, dtype=tf.int32
        )
        self._nest_type_count = int(len(self._nest_unique_type_ids))
        self._dt = tf.constant(dt, self.state_dtype)
        self._recurrent_dampening = tf.constant(
            recurrent_dampening_factor, self.compute_dtype
        )
        self._dampening_factor = tf.constant(dampening_factor, self.state_dtype)
        self._voltage_gradient_dampening = tf.constant(
            voltage_gradient_dampening, self.state_dtype
        )
        self._pseudo_gauss = pseudo_gauss
        self._lr_scale = tf.constant(lr_scale, dtype=self.compute_dtype)

        self._noise_seed_base = tf.constant(int(noise_seed), dtype=tf.int64)
        self.noise_seed = tf.Variable(
            int(noise_seed), trainable=False, dtype=tf.int64, name="noise_seed"
        )
        self.noise_stream = tf.Variable(0, trainable=False, dtype=tf.int64)
        self._hard_reset = hard_reset
        if voltage_penalty_mode not in ("range", "threshold"):
            raise ValueError("voltage_penalty_mode must be 'range' or 'threshold'.")
        self._track_voltage_penalty = bool(track_voltage_penalty)
        self._voltage_penalty_mode = voltage_penalty_mode
        self._return_voltage_sequences = bool(return_voltage_sequences)
        if not self._return_voltage_sequences and not self._track_voltage_penalty:
            raise ValueError(
                "Disabling voltage sequences requires track_voltage_penalty=True."
            )
        # self._current_input = current_input
        self._n_neurons = int(glif_network["n_nodes"])
        self._gauss_std = tf.constant(gauss_std, self.state_dtype)

        # Determine the membrane time decay constant
        tau = _node_params["C_m"] / _node_params["g"]
        membrane_decay = np.exp(-dt / tau)
        current_factor = (
            -np.expm1(-dt / tau) if state_precision == "selective"
            else 1 - membrane_decay
        ) / _node_params["g"]

        # Determine the dynamic parameters for each synaptic basis function.
        if tau_basis is None:
            raise ValueError(
                f"Invalid tau_basis = {tau_basis}, please pass in a numpy array or a path to a npy file."
            )
        if isinstance(tau_basis, (str, Path)):
            tau_path = tau_basis
            tau_basis = np.load(tau_path)
        elif isinstance(tau_basis, (list, tuple)):
            tau_basis = np.array(tau_basis)
        if state_precision == "selective":
            tau_basis = np.asarray(tau_basis, dtype=np.float64)

        self._n_syn_basis = tau_basis.size
        syn_decay_np = np.exp(-dt / tau_basis)
        syn_decay_np = np.tile(syn_decay_np, self._n_neurons)
        self.syn_decay = tf.constant(
            syn_decay_np[None, :], dtype=self.state_dtype
        )  # expand the dimension for processing different receptor types
        psc_initial_np = np.e / tau_basis
        psc_initial_np = np.tile(psc_initial_np, self._n_neurons)
        self.psc_initial = tf.constant(
            psc_initial_np[None, :], dtype=self.state_dtype
        )  # expand the dimension for processing different receptor types

        network_max_delay = np.max(glif_network["synapses"]["delays"], initial=dt)
        if max_delay is None or max_delay <= 0:
            self.max_delay = int(np.round(network_max_delay))
        else:
            self.max_delay = int(np.round(np.min([network_max_delay, max_delay])))
        self._delay_limit_ms = self.max_delay
        if dynamics_mode == "nest":
            self._delay_limit_ms = float(
                network_max_delay
                if max_delay is None or max_delay <= 0
                else min(network_max_delay, max_delay)
            )
            self.max_delay = max(1, int(time_steps(self._delay_limit_ms, dt)))
        warn_clipped_delays(
            glif_network["synapses"]["delays"], max_delay, self._delay_limit_ms,
            (lambda ms: time_steps(ms, dt)) if dynamics_mode == "nest"
            else (lambda ms: np.round(np.asarray(ms) / dt)),
            # Legacy rounds even the uncapped limit to whole milliseconds.
            uncapped_limit=network_max_delay if dynamics_mode == "nest"
            else int(np.round(network_max_delay)),
        )

        # Gather the neuron parameters for every neuron
        t_ref_per_neuron = _node_params["t_ref"][self._node_type_ids]
        t_ref_steps = np.ceil(t_ref_per_neuron / dt).astype(np.int16)
        if dynamics_mode == "nest":
            t_ref_steps = time_steps(t_ref_per_neuron, dt).astype(np.int16)
        t_ref_steps = np.maximum(t_ref_steps, 1)
        max_ref_steps = int(np.max(t_ref_steps))
        if max_ref_steps > 127:
            self._refractory_state_dtype = tf.int16
            print(
                f"Warning: max refractory period is {max_ref_steps} steps, which exceeds int8 capacity. Using int16 for refractory state."
            )
        else:
            self._refractory_state_dtype = tf.int8
        self.t_ref_steps = tf.constant(t_ref_steps, dtype=self._refractory_state_dtype)

        self.asc_amps = tf.Variable(
            tf.cast(
                tf.gather(_node_params["asc_amps"], indices=self._node_type_ids),
                self.state_dtype,
            ),
            trainable=False,
            dtype=self.state_dtype,
        )

        # def _gather(prop):
        #     return tf.gather(prop, self._node_type_ids)

        # def _f(_v, trainable=False, dtype=None):
        #     if dtype is None:
        #         dtype = self.compute_dtype
        #     return tf.Variable(
        #         tf.cast(_gather(_v), dtype),
        #         trainable=trainable,
        #         dtype=dtype,
        #     )

        # self.asc_amps_2 = _f(_node_params['asc_amps'], trainable=False)

        if state_precision == "selective":
            rates = _node_params["k"][self._node_type_ids]
            if not np.isfinite(rates).all() or (rates <= 0).any():
                raise ValueError("Adaptation rates must be finite and positive.")
            self.asc_decay = tf.constant(np.exp(-dt * rates), self.state_dtype)
        else:
            _k = tf.cast(_node_params["k"], self.compute_dtype)
            _k = tf.gather(_k, self._node_type_ids)
            _k = tf.math.log(_k / (1.0 - _k))
            _k = tf.Variable(tf.cast(_k, self.compute_dtype), trainable=False)
            self.asc_decay = tf.exp(-self._dt * tf.nn.sigmoid(_k.read_value()))
        self.v_th = tf.constant(1.0, dtype=self.state_dtype)
        self.v_reset = tf.constant(0.0, dtype=self.state_dtype)

        # Cast before constructing the Variable: tf.Variable does not auto-cast a
        # float32 initial value to a float16 compute_dtype under mixed precision.
        self.decay = tf.Variable(
            tf.cast(tf.gather(membrane_decay, self._node_type_ids), self.state_dtype),
            trainable=False,
            dtype=self.state_dtype,
        )
        self.current_factor = tf.Variable(
            tf.cast(tf.gather(current_factor, self._node_type_ids), self.state_dtype),
            trainable=False,
            dtype=self.state_dtype,
        )

        if dynamics_mode == "nest":
            _, _, psc_voltage, rise_voltage = integration_coefficients(
                dt, _node_params["C_m"], _node_params["g"], tau_basis
            )
            self.psc_voltage = tf.constant(
                psc_voltage[self._node_type_ids], dtype=self.state_dtype
            )
            self.rise_voltage = tf.constant(
                rise_voltage[self._node_type_ids], dtype=self.state_dtype
            )
            rates = np.asarray(_node_params["k"])[self._node_type_ids]
            if not np.isfinite(rates).all() or (rates <= 0).any():
                raise ValueError(
                    "NEST adaptation decay rates must be finite and positive"
                )
            self.asc_decay = tf.constant(np.exp(-dt * rates), dtype=self.state_dtype)
            self.asc_mean = tf.constant(
                -np.expm1(-dt * rates) / (dt * rates), dtype=self.state_dtype
            )
            self.asc_refractory_decay = tf.constant(
                np.asarray(_node_params.get("asc_r", np.ones_like(_node_params["k"])))[
                    self._node_type_ids
                ]
                * np.exp(-rates * t_ref_per_neuron[:, None]),
                dtype=self.state_dtype,
            )
            reset = (
                np.asarray(_node_params["V_reset"]) - _node_params["E_L"]
            ) / voltage_scale
            self.v_reset = tf.constant(
                reset[self._node_type_ids], dtype=self.state_dtype
            )
            initial = (
                np.asarray(_node_params.get("V_m", _node_params["E_L"]))
                - _node_params["E_L"]
            ) / voltage_scale
            self.initial_voltage = tf.constant(
                initial[self._node_type_ids], dtype=self.state_dtype
            )
            initial_asc = (
                np.asarray(
                    _node_params.get("asc_init", np.zeros_like(_node_params["k"]))
                )
                / voltage_scale[:, None]
            )
            self.initial_asc = tf.constant(
                initial_asc[self._node_type_ids].reshape(-1), dtype=self.state_dtype
            )

        ## TODO: This shouldn't be stored in a separate pickle.
        # path = os.path.join(glif_network["data_dir"], 'tf_data', 'syn_id_to_syn_weights_dict.pkl')
        # path = 'GLIF_network/tf_data/syn_id_to_syn_weights_dict.pkl'
        # with open(path, "rb") as f:
        #     syn_id_to_syn_weights_dict = pkl.load(f)
        # synaptic_basis_weights_ = np.array(list(syn_id_to_syn_weights_dict.values()))
        # synaptic_basis_weights_ = tf.constant(synaptic_basis_weights_, dtype=self.compute_dtype)

        if synaptic_basis_weights is None:
            _synaptic_basis_weights = glif_network["synapses"]["dynamics_params"][
                "basis_weights"
            ]
        elif isinstance(synaptic_basis_weights, str):
            with open(synaptic_basis_weights, "rb") as f:
                syn_id_to_syn_weights_dict = pkl.load(f)
            _synaptic_basis_weights = np.array(
                list(syn_id_to_syn_weights_dict.values())
            )
        elif isinstance(synaptic_basis_weights, (list, np.ndarray)):
            _synaptic_basis_weights = np.array(synaptic_basis_weights)
        else:
            raise NotImplementedError()

        self.synaptic_basis_weights = tf.constant(
            _synaptic_basis_weights, dtype=self.compute_dtype
        )
        self._use_fused_state = _resolve_fused_state(
            use_fused_state,
            self._n_syn_basis,
            self._pseudo_gauss,
            dynamics_mode,
            compute_dtype=self.compute_dtype,
            variable_dtype=self.variable_dtype,
        )
        self._use_fused_state_history = _resolve_fused_state_history(
            use_fused_state_history, dynamics_mode, self._use_fused_state
        )
        if use_fused_nest_event_vjp and (
            dynamics_mode != "nest" or not self._use_fused_state
            or not fused_nest_event_vjp_available()
        ):
            raise ValueError(
                "use_fused_nest_event_vjp=True requires NEST dynamics, fused state "
                "and rebuilt compatible NEST event-VJP CUDA operators."
            )
        if use_native_voltage_penalty and not fused_voltage_penalty_available():
            raise ValueError(
                "use_native_voltage_penalty=True requires rebuilt compatible "
                "voltage-penalty CUDA operators."
            )
        if use_prepacked_nest_coefficients and (
            dynamics_mode != "nest" or not self._use_fused_state
        ):
            raise ValueError(
                "use_prepacked_nest_coefficients=True requires NEST dynamics "
                "and fused state."
            )
        if use_type_indexed_nest_coefficients and (
            dynamics_mode != "nest"
            or not self._use_fused_state
            or not fused_nest_type_indexed_coefficients_available()
        ):
            raise ValueError(
                "use_type_indexed_nest_coefficients=True requires NEST dynamics, "
                "fused state and rebuilt compatible NEST type-indexed CUDA operators."
            )
        if require_type_indexed_nest_coefficients and not use_type_indexed_nest_coefficients:
            raise ValueError(
                "require_type_indexed_nest_coefficients=True requires "
                "use_type_indexed_nest_coefficients=True."
            )
        if self._use_fused_state:
            io.log_info(
                f"DPointNet fused {dynamics_mode} state transition enabled "
                f"(use_fused_state={use_fused_state!r})."
            )
        self._use_pair_projection = _resolve_pair_projection(
            use_pair_projection,
            self._use_fused_cuda,
            batch_size,
            self._n_syn_basis,
        )
        self._use_packed_sm120_external_backward = _resolve_packed_sm120_model_option(
            use_packed_sm120_external_backward,
            self._use_fused_cuda,
            self.compute_dtype,
            batch_size,
            self._n_syn_basis,
        )
        if self._use_pair_projection:
            io.log_info(
                "DPointNet pair-projected recurrent backward enabled "
                f"(use_pair_projection={use_pair_projection!r})."
            )
        elif self._use_fused_cuda:
            io.log_info(
                "DPointNet general recurrent backward selected "
                f"(use_pair_projection={use_pair_projection!r}, "
                f"batch_size={batch_size}, n_syn_basis={self._n_syn_basis})."
            )

        # TODO: Allow option to not have recurrent connectivity (eg. in case only want to train feedforward network)
        ### Network recurrent connectivity ###
        if _compact_recurrent is not None:
            self._initialize_compact_recurrent(_compact_recurrent)
        else:
            indices = np.array(
                glif_network["synapses"]["indices"]
            )  # NOTE: These are the tf indices, not SONATA, and in the form [trg, src]
            # Read only below (each derived array is new), so no edge-sized copies.
            weights = np.asarray(glif_network["synapses"]["weights"])
            dense_shape = np.array(glif_network["synapses"]["dense_shape"])
            syn_ids = np.asarray(glif_network["synapses"]["syn_ids"])
            delays = np.asarray(glif_network["synapses"]["delays"])
            target_scale = voltage_scale[self._node_type_ids[indices[:, 0]]]
            weights = weights / target_scale  # Scale down the recurrent weights
            # Per-edge factor to invert the load-time scaling on export (recover physical syn_weight):
            # physical = internal * voltage_scale[target] * lr_scale / recurrent_weight_scale.
            self._recurrent_export_factor = (
                target_scale
                * lr_scale
                / recurrent_weight_scale
            ).astype(np.float32)
            del target_scale
            # Use the maximum delay to clip the synaptic delays
            if dynamics_mode == "nest":
                delays = time_steps(np.clip(delays, dt, self._delay_limit_ms), dt)
            else:
                delays = np.round(np.clip(delays, dt, self._delay_limit_ms) / dt).astype(np.int32)
            indices[:, 1] = indices[:, 1] + self._n_neurons * (
                delays - 1
            )  # Introduce the delays in the presynaptic neuron indices

            # the first column (presynaptic neuron) has size n_neurons and the second column (postsynaptic neuron) has size max_delay*n_neurons
            self.recurrent_dense_shape = dense_shape[0], self.max_delay * dense_shape[1]

            # Define the Tensorflow variables
            if _host_index_variables is not None and not (
                self._use_combined_current_sweep or self._compact_training
            ):
                raise ValueError("Prepared host index variables require the explicit combined sweep.")
            if not self._csr_host_lifecycle:
                self.recurrent_indices = _canonical_index_variable(
                    indices,
                    None if _host_index_variables is None else _host_index_variables["recurrent"],
                )
            self._recurrent_projection_basis_reference = self.synaptic_basis_weights
            self._unshared_recurrent_fused_connectivity = None
            if self._compact_training:
                from ..compact_training import build_compact_connectivity
                self.recurrent_fused_connectivity = build_compact_connectivity(
                    indices, syn_ids, self.recurrent_dense_shape[1], self._n_neurons,
                    self.synaptic_basis_weights.shape[0],
                )
                self.pre_ind_table = None
            elif self._use_fused_cuda:
                self.recurrent_fused_connectivity = build_csr_connectivity(
                    indices,
                    syn_ids,
                    self.recurrent_dense_shape[1],
                    self._n_neurons,
                    self.synaptic_basis_weights.shape[0],
                    build_compact_pairs=self._use_pair_projection,
                    sort_by_target=self._use_forward_run_aggregation or self._use_combined_current_sweep,
                    projection_basis=(
                        np.asarray(
                            _synaptic_basis_weights,
                            dtype=tf.as_dtype(self.compute_dtype).as_numpy_dtype,
                        )
                        if self._use_pair_projection
                        and self.temporal_gradient_precision != "float32"
                        else None
                    ),
                    host_lifecycle=self._csr_host_lifecycle,
                    uint8_types=self._uint8_synapse_types,
                )
                self.pre_ind_table = None
                self._settle_locality_row_schedule(glif_network, indices, syn_ids, batch_size)
            else:
                self.recurrent_fused_connectivity = None
                self.pre_ind_table = make_pre_ind_table(
                    indices, n_source_neurons=self.recurrent_dense_shape[1]
                )
            if self._use_locality_row_schedule == "auto":
                self._settle_locality_row_schedule(glif_network, indices, syn_ids, batch_size)

            if self._csr_master_weights:
                from ..csr_master import CsrMasterLayout, canonical_checkpoint
                from ..custom_ops.master_projection import cpu_connectivity
                self._master_recurrent_connectivity = (
                    self.recurrent_fused_connectivity if self._use_fused_cuda
                    else cpu_connectivity(
                        indices, syn_ids, self.recurrent_dense_shape[1], self._n_neurons,
                        host_lifecycle=self._csr_host_lifecycle,
                    )
                )
                self.recurrent_master_layout = CsrMasterLayout(
                    self._master_recurrent_connectivity,
                    host_lifecycle=self._csr_host_lifecycle,
                )
                weights = self.recurrent_master_layout.to_live(weights).numpy()
                if self._csr_host_lifecycle:
                    layout = self.recurrent_master_layout
                    indices = layout.host_to_live(indices)
                    syn_ids = layout.host_to_live(syn_ids)
                    self._recurrent_export_factor = layout.host_to_live(self._recurrent_export_factor)
                    with tf.device("/CPU:0"):
                        self.recurrent_indices = _canonical_index_variable(
                            indices,
                            None if _host_index_variables is None else _host_index_variables["recurrent"],
                        )
                    canonical_checkpoint(self.recurrent_indices, layout, verify_unchanged=True)
            # The compact layout keeps the per-edge sign condition in host memory.
            with tf.device("/CPU:0") if self._compact_training else nullcontext():
                recurrent_weight_positive = tf.constant(weights >= 0, dtype=tf.bool)
            if use_fused_recurrent_accumulation and (
                not self._use_fused_cuda
                or self._n_syn_basis != 4
                or self.recurrent_fused_connectivity["index_dtype"] != "uint32"
                or not self.recurrent_fused_connectivity["n_pairs"]
                or not fused_recurrent_accumulation_available()
            ):
                reason = (
                    "Fused recurrent accumulation requires compatible CUDA operators "
                    "and nonempty four-basis uint32 compact-pair connectivity."
                )
                names = ("use_fused_recurrent_accumulation", "use_javier_recurrent_vjp")
                if self.acceleration_report is None or any(
                    self.acceleration_report["requested"].get(name) is True for name in names
                ):
                    raise ValueError(reason)
                use_fused_recurrent_accumulation = False
                use_javier_recurrent_vjp = False
                self.use_fused_recurrent_accumulation = False
                self.use_javier_recurrent_vjp = False
                for name in names:
                    self.acceleration_report["selected"][name] = False
                    self.acceleration_report["reasons"][name] = reason
                io.log_warning(reason + " Automatic selection retains the generic gradient route.")

            if train_recurrent:
                if train_recurrent_per_type:
                    individual_training = False
                    per_type_training = True
                else:
                    individual_training = True
                    per_type_training = False
            else:
                individual_training = False
                per_type_training = False

            if self._use_direct_csr_recurrent_gradient and not individual_training:
                raise ValueError(
                    "use_direct_csr_recurrent_gradient=True requires individually "
                    "trainable recurrent edge weights."
                )

            self.recurrent_weight_values = self._tracked_weight(
                weights * recurrent_weight_scale / lr_scale,
                name="sparse_recurrent_weights",
                constraint=SignedConstraint(recurrent_weight_positive),
                trainable=individual_training,
                dtype=self.variable_dtype,
            )  # shape = (n_synapses,)

            if self._csr_master_weights:
                canonical_checkpoint(self.recurrent_weight_values, self.recurrent_master_layout)
                if tf.as_dtype(self.variable_dtype) != tf.float32:
                    raise ValueError("use_csr_master_weights=True requires FP32 master variables.")
                self.recurrent_weight_values_compute = self.recurrent_weight_values
                self._register_canonical_shadow_checkpoints(individual_training)
            elif self.variable_dtype != self.compute_dtype or individual_training:
                # Keep a non-trainable compute-lane shadow. Two reasons:
                #  (1) mixed precision: avoids casting the full weight table every timestep;
                #  (2) the recurrent @tf.custom_gradient reads these weights inside the RNN
                #      while_loop. If that read is the *trainable* variable (esp. a MirroredVariable
                #      under MirroredStrategy), TF requires the grad to take a `variables` kwarg and
                #      otherwise errors. Reading a non-trainable shadow avoids that. The shadow is
                #      kept in sync via refresh_recurrent_weight_shadow() after each optimizer step.
                recurrent_weight_values_compute = tf.Variable(
                    tf.cast(self.recurrent_weight_values, self.compute_dtype),
                    name="sparse_recurrent_weights_compute",
                    trainable=False,
                    dtype=self.compute_dtype,
                )
                # Keep untracked so older checkpoints remain loadable with assert_consumed().
                self.recurrent_weight_values_compute = self._untracked_variable(
                    recurrent_weight_values_compute
                )
            else:
                self.recurrent_weight_values_compute = self.recurrent_weight_values
            if self._use_fused_cuda and not self._csr_master_weights:
                recurrent_csr_weights = tf.Variable(
                    reorder_csr_values(
                        self.recurrent_weight_values_compute,
                        self.recurrent_fused_connectivity,
                    ),
                    name="sparse_recurrent_weights_csr_compute",
                    trainable=False,
                    dtype=self.compute_dtype,
                )
                self.recurrent_csr_weight_values_compute = self._untracked_variable(
                    recurrent_csr_weights
                )
            else:
                self.recurrent_csr_weight_values_compute = None
            with tf.device("/CPU:0") if self._use_combined_current_sweep or self._csr_host_lifecycle else nullcontext():
                self.syn_ids = tf.constant(syn_ids, dtype=tf.int64)
            # self.recurrent_weights_factors = tf.gather(self.synaptic_basis_weights, self.syn_ids, axis=0) # TensorShape([23525415, 5])
            io.log_debug(
                f" > Added recurrent synapses: indices = {len(indices)}; trainable = {individual_training}"
            )
            del indices, weights, dense_shape, delays, syn_ids, recurrent_weight_positive

        ### Inputs
        # TODO: Inputs needs to be a list since order is extremely important
        self.inputs_idx = np.zeros(len(inputs) + 1, dtype=int)
        self.inputs = {}
        self._input_history_size = 0

        for idx, (input_name, input_network) in enumerate(inputs.items()):
            # TODO: Use a named tuple instead of dict
            input_props = {}
            n_input_nodes = input_network["n_inputs"]
            input_dense_shape = (self._n_neurons, n_input_nodes)



            input_props["input_dim"] = n_input_nodes
            input_index_dtype = np.int64
            input_props["history_start"] = self._input_history_size
            input_props["uniform_delay_steps"] = None
            if dynamics_mode == "nest":
                input_delays = np.asarray(input_network["delays"], dtype=float)
                if not np.isfinite(input_delays).all() or (input_delays < dt).any():
                    raise ValueError(
                        "NEST input delays must be finite and at least one timestep"
                    )
                input_steps = time_steps(input_delays, dt)
                history_steps = int(input_steps.max(initial=1)) - 1
                input_index_dtype = _input_index_dtype(
                    input_network["indices"], max(self._n_neurons, n_input_nodes * (history_steps + 1)),
                )
            input_indices = np.array(input_network["indices"], dtype=input_index_dtype)
            if dynamics_mode == "nest":
                uniform_delay = (
                    input_steps.size > 0
                    and np.all(input_steps == input_steps.flat[0])
                )
                if self._use_uniform_input_delay_projection and uniform_delay:
                    input_props["uniform_delay_steps"] = int(input_steps.flat[0])
                    input_dense_shape = (self._n_neurons, n_input_nodes)
                else:
                    input_indices[:, 1] += n_input_nodes * (input_steps - 1)
                    input_dense_shape = (
                        self._n_neurons,
                        n_input_nodes * (history_steps + 1),
                    )
                self._input_history_size += n_input_nodes * history_steps
            input_props["history_stop"] = self._input_history_size
            input_props["input_dense_shape"] = input_dense_shape
            input_weights = np.array(input_network["weights"])
            input_syn_ids = np.array(input_network["syn_ids"])
            input_weights = (
                input_weights / voltage_scale[self._node_type_ids[input_indices[:, 0]]]
            )
            if not self._csr_host_lifecycle:
                input_props["input_indices"] = _canonical_index_variable(
                    input_indices,
                    None if _host_index_variables is None else _host_index_variables["inputs"][input_name],
                )

            input_options = input_network.get("options", {})
            input_type = input_options.get("input_type", input_network["input_type"])
            # Per-edge factor to invert the load-time scaling on export (recover physical syn_weight):
            # physical = internal * voltage_scale[target] * lr_scale / weight_scale.
            input_props["export_factor"] = (
                voltage_scale[self._node_type_ids[input_indices[:, 0]]]
                * lr_scale
                / input_options.get("weight_scale", 1.0)
            ).astype(np.float32)
            input_trainable = input_options.get("trainable", False)
            if self._csr_master_weights:
                if input_type == "current" and self._compact_training:
                    raise ValueError(
                        f'recurrent_layout="compact" requires spike or count inputs; input {input_name!r} '
                        "uses the continuous current projection (input_type=\"current\"). Use "
                        "recurrent_layout=\"standard\" with use_csr_master_weights=False for current inputs.")
                if input_type == "current":
                    raise ValueError("use_csr_master_weights=True requires spike or count inputs; set use_csr_master_weights=False for current inputs.")
                from ..csr_master import CsrMasterLayout, canonical_checkpoint
                from ..custom_ops.master_projection import cpu_connectivity
                if self._compact_training:
                    from ..compact_training import build_compact_connectivity
                    input_props["master_connectivity"] = build_compact_connectivity(
                        input_indices, input_syn_ids, input_dense_shape[1], self._n_neurons,
                        self.synaptic_basis_weights.shape[0],
                    )
                elif self._use_fused_cuda:
                    input_props["master_connectivity"] = build_csr_connectivity(
                        input_indices, input_syn_ids, input_dense_shape[1],
                        self._n_neurons, self.synaptic_basis_weights.shape[0],
                        build_compact_pairs=(
                            self._use_packed_sm120_external_backward is not False
                            and input_trainable
                        ) or bool(input_options.get("compact_pairs", False)),
                        build_fixed4_incoming=self._use_fixed4_input_forward,
                        sort_by_target=self._use_forward_run_aggregation or self._use_combined_current_sweep,
                        host_lifecycle=self._csr_host_lifecycle,
                        uint8_types=self._uint8_synapse_types,
                        build_scalar_target_types=self._use_scalar_input_projection,
                    )
                else:
                    input_props["master_connectivity"] = cpu_connectivity(
                        input_indices, input_syn_ids, input_dense_shape[1], self._n_neurons,
                        host_lifecycle=self._csr_host_lifecycle,
                    )
                input_props["master_layout"] = CsrMasterLayout(
                    input_props["master_connectivity"],
                    host_lifecycle=self._csr_host_lifecycle,
                )
                input_weights = input_props["master_layout"].to_live(input_weights).numpy()
                if self._csr_host_lifecycle:
                    layout = input_props["master_layout"]
                    input_indices = layout.host_to_live(input_indices)
                    input_syn_ids = layout.host_to_live(input_syn_ids)
                    input_props["export_factor"] = layout.host_to_live(input_props["export_factor"])
                    with tf.device("/CPU:0"):
                        input_props["input_indices"] = _canonical_index_variable(
                            input_indices,
                            None if _host_index_variables is None else _host_index_variables["inputs"][input_name],
                        )
                    canonical_checkpoint(input_props["input_indices"], layout, verify_unchanged=True)
            with tf.device("/CPU:0") if self._compact_training else nullcontext():
                input_weight_positive = tf.constant(input_weights >= 0, dtype=tf.bool)

            input_props["input_weight_values"] = self._tracked_weight(
                input_weights * input_options.get("weight_scale", 1.0) / lr_scale,
                name=f"{input_name}_input_weights",
                constraint=SignedConstraint(input_weight_positive),
                trainable=input_trainable,
                dtype=self.variable_dtype,
            )
            # Non-trainable compute-dtype shadow (mirrors the recurrent weights): the input-current
            # @tf.custom_gradient reads this in the forward (avoids casting in fp16 and avoids reading
            # a trainable MirroredVariable inside the RNN while_loop), while the gradient targets the
            # master above. Kept in sync via refresh_recurrent_weight_shadow() after each step.
            if self._csr_master_weights:
                canonical_checkpoint(input_props["input_weight_values"], input_props["master_layout"])
                if input_type == "current":
                    raise ValueError("use_csr_master_weights=True requires spike or count inputs.")
                input_props["input_weight_values_compute"] = input_props["input_weight_values"]
            elif self.variable_dtype != self.compute_dtype or input_trainable:
                _input_weight_compute = tf.Variable(
                    tf.cast(input_props["input_weight_values"], self.compute_dtype),
                    name=f"{input_name}_input_weights_compute",
                    trainable=False,
                    dtype=self.compute_dtype,
                )
                input_props["input_weight_values_compute"] = self._untracked_variable(
                    _input_weight_compute
                )
            else:
                input_props["input_weight_values_compute"] = input_props[
                    "input_weight_values"
                ]
            host_types = (self._use_combined_current_sweep or self._csr_host_lifecycle) and input_type != "current"
            with tf.device("/CPU:0") if host_types else nullcontext():
                input_props["input_syn_ids"] = tf.constant(input_syn_ids, dtype=tf.int64)
            input_props["input_type"] = input_type
            if input_type == "spikes":
                end_indx = self.inputs_idx[idx] + n_input_nodes
            elif input_type in ("poisson_spikes_internal", "noisy_current"):
                firing_rate = input_options.get("firing_rate", 250.0)
                input_props["spike_prob"] = tf.constant(
                    firing_rate * dt / 1000.0, dtype=self.compute_dtype
                )
                input_props["spike_prob_value"] = float(
                    np.asarray(firing_rate * dt / 1000.0, dtype=np.float64)
                )
                if self._use_device_poisson:
                    from scipy.stats import poisson

                    rate = float(
                        np.asarray(
                            input_props["spike_prob_value"],
                            dtype=tf.as_dtype(self.compute_dtype).as_numpy_dtype,
                        )
                    )
                    if not np.isfinite(rate) or rate < 0:
                        raise ValueError(
                            "Device Poisson rate must be finite and nonnegative."
                        )
                    cutoff = int(poisson.ppf(np.nextafter(1.0, 0.0), rate))
                    levels = poisson.cdf(np.arange(cutoff + 1), rate)
                    levels[-1] = 1.0
                    input_props["poisson_cdf"] = tf.constant(levels, tf.float64)
                end_indx = self.inputs_idx[idx]
            elif input_type == "current":
                end_indx = self.inputs_idx[idx] + n_input_nodes
            else:
                raise ValueError(f"Unknown input type {input_type}")
            if input_type in ("spikes", "poisson_spikes_internal", "noisy_current"):
                if self._use_fused_cuda:
                    input_props["fused_connectivity"] = input_props["master_connectivity"] if self._csr_master_weights else build_csr_connectivity(
                        input_indices,
                        input_syn_ids,
                        input_dense_shape[1],
                        self._n_neurons,
                        self.synaptic_basis_weights.shape[0],
                        build_compact_pairs=(
                            self._use_packed_sm120_external_backward is not False
                            and input_trainable
                        ) or bool(input_options.get("compact_pairs", False)),
                        build_fixed4_incoming=self._use_fixed4_input_forward,
                        sort_by_target=self._use_forward_run_aggregation or self._use_combined_current_sweep,
                    )
                    input_props["use_fixed4_forward"] = input_props[
                        "fused_connectivity"
                    ]["fixed4_incoming"]
                    input_props["use_packed_sm120_backward"] = (
                        self._use_packed_sm120_external_backward
                        if input_trainable
                        else False
                    )
                    input_props["pre_input_ind_table"] = None
                    input_csr_weights = None if self._csr_master_weights else tf.Variable(
                        reorder_csr_values(
                            input_props["input_weight_values_compute"],
                            input_props["fused_connectivity"],
                        ),
                        name=f"{input_name}_input_weights_csr_compute",
                        trainable=False,
                        dtype=self.compute_dtype,
                    )
                    input_props["csr_weight_values_compute"] = self._untracked_variable(
                        input_csr_weights
                    )
                else:
                    input_props["fused_connectivity"] = None
                    input_props["csr_weight_values_compute"] = None
                    input_props["pre_input_ind_table"] = make_pre_ind_table(
                        input_indices,
                        n_source_neurons=input_dense_shape[1],
                    )
            io.log_debug(
                f' > Added "{input_name}" input synapses: indices = {len(input_indices)}, trainble = {input_trainable}'
            )
            self.inputs_idx[idx + 1] = end_indx

            # if input_name == 'bkg':
            #     input_props['spike_prob'] = tf.constant(bkg_firing_rate * 0.001, dtype=self.compute_dtype)

            self.inputs[input_name] = input_props
        if self._use_scalar_input_projection:
            eligible = [
                (index, net["master_connectivity"]["n_edges"])
                for index, net in enumerate(self.inputs.values(), 1)
                if net["master_connectivity"].get("scalar_target_types") is not None
                and net["master_connectivity"]["n_edges"] > 0
            ]
            if not eligible and self._scalar_input_projection_auto:
                # Automatic policy keeps the ordinary projection; the built
                # scalar tables are unused.
                self._use_scalar_input_projection = False
                if self.acceleration_report is not None:
                    self.acceleration_report["reasons"]["use_scalar_input_projection"] = (
                        "ordinary projection kept; no nonempty named input has one synapse type per target"
                    )
            elif not eligible:
                raise ValueError(
                    "use_scalar_input_projection=True requires a nonempty named input "
                    "with one synapse type per postsynaptic neuron."
                )
            else:
                self._scalar_input_source = max(eligible, key=lambda item: item[1])[0]
                if self.acceleration_report is not None and self._scalar_input_projection_auto:
                    name = list(self.inputs)[self._scalar_input_source - 1]
                    self.acceleration_report["reasons"]["use_scalar_input_projection"] = (
                        f"scalar projection of named input '{name}' (largest eligible input)"
                    )
            if self.acceleration_report is not None:
                self.acceleration_report["selected"]["use_scalar_input_projection"] = (
                    self._use_scalar_input_projection
                )
        if self._use_combined_current_sweep:
            if self._n_syn_basis != 4 or any(
                net["input_type"] == "current" or net.get("fused_connectivity") is None
                for net in self.inputs.values()
            ):
                raise ValueError("Combined current sweep requires four bases and native spike-input connectivity.")
            if self.acceleration_report is not None:
                if self._adaptive_routing:
                    self.acceleration_report["adaptive_routing_plan"] = (
                        self.adaptive_routing_plan()
                    )
                self.acceleration_report["routing_geometry"] = self.combined_routing_geometry()

        self._finalize_acceleration_report(requested_execution, use_pair_projection)

        """
        lgn_inputs = inputs[0]
        # self.input_dim = inputs['lgn']['n_inputs']
        self.input_dim = lgn_inputs['n_inputs']
        self.lgn_input_dense_shape = (self._n_neurons, self.input_dim)
        input_indices = np.array(lgn_inputs['indices'])
        input_weights = np.array(lgn_inputs['weights'])
        input_syn_ids = np.array(lgn_inputs['syn_ids'])
        input_weights = input_weights / voltage_scale[self._node_type_ids[input_indices[:, 0]]]

        self.input_indices = tf.Variable(input_indices, trainable=False, dtype=tf.int64)

        input_weight_positive = tf.constant(input_weights >= 0, dtype=tf.bool)
        self.input_weight_values = tf.Variable(
            input_weights * input_weight_scale / lr_scale,
            name="sparse_input_weights",
            constraint=SignedConstraint(input_weight_positive),
            trainable=train_input,
            dtype=self.variable_dtype
        )
        self.input_syn_ids = tf.constant(input_syn_ids, dtype=tf.int64) # for efficiency this needs to be in int64
        if not self._current_input:
            self.pre_input_ind_table = make_pre_ind_table(input_indices, n_source_neurons=self.lgn_input_dense_shape[1])

        print(f"    > # LGN input synapses {len(input_indices)}")
        del input_indices, input_weights, input_syn_ids, input_weight_positive #, input_delays

        ### BKG input connectivity ###
        bkg_inputs = inputs[1]
        self.bkg_spike_prob = tf.constant(bkg_firing_rate * 0.001, dtype=self.compute_dtype)
        self.bkg_input_dense_shape = (self._n_neurons, bkg_inputs["n_inputs"],)
        bkg_input_indices = np.array(bkg_inputs['indices'])
        bkg_input_weights = np.array(bkg_inputs['weights'])
        bkg_input_syn_ids = np.array(bkg_inputs['syn_ids'])
        # Scale down the background input weights
        bkg_input_weights = (bkg_input_weights/voltage_scale[self._node_type_ids[bkg_input_indices[:, 0]]])
        # # Introduce the delays in the postsynaptic neuron indices
        # bkg_input_delays = np.array(bkg_input['delays'])
        # bkg_input_delays = np.round(np.clip(bkg_input_delays, dt, self.max_delay)/dt).astype(np.int32)
        # bkg_input_indices[:, 1] = bkg_input_indices[:, 1] + self._n_neurons * (bkg_input_delays - 1)
        self.bkg_input_indices = tf.Variable(bkg_input_indices, trainable=False, dtype=tf.int64)
        # self.bkg_input_indices = tf.Variable(bkg_input_indices, trainable=False, dtype=tf.int32)
        self.pre_bkg_ind_table = make_pre_ind_table(bkg_input_indices, n_source_neurons=self.bkg_input_dense_shape[1])

        # Define Tensorflow variables
        # bkg_input_weight_positive = tf.Variable(
        #     bkg_input_weights >= 0.0, name="bkg_input_weights_sign", trainable=False)
        # bkg_input_weight_positive = tf.constant(bkg_input_weights >= 0, dtype=tf.int8)
        bkg_input_weight_positive = tf.constant(bkg_input_weights >= 0, dtype=tf.bool)
        self.bkg_input_weights = tf.Variable(
            bkg_input_weights * input_weight_scale / lr_scale,
            name="rest_of_brain_weights",
            constraint=SignedConstraint(bkg_input_weight_positive),
            trainable=train_noise,
            dtype=self.variable_dtype
        )

        self.bkg_input_syn_ids = tf.constant(bkg_input_syn_ids, dtype=tf.int64)
        # self.bkg_input_weights_factors = tf.gather(self.synaptic_basis_weights, bkg_input_syn_ids, axis=0)

        print(f"    > # BKG input synapses {len(bkg_input_indices)}")
        del bkg_input_indices, bkg_input_weights, bkg_input_syn_ids, bkg_input_weight_positive #, bkg_input_delays
        """

    def _finalize_acceleration_report(self, requested, pair_option):
        from ..acceleration import finalize_acceleration_report, pair_projection_predicates
        from ..custom_ops.csr_spike_ops import _resolve_packed_sm120_backward

        effective = self.native_execution_options
        conn = self.recurrent_fused_connectivity
        checks = pair_projection_predicates(
            self._use_fused_cuda, self._declared_batch_size, self._n_syn_basis,
            compatibility=pair_option == "auto",
        )
        predicates = {"use_pair_projection": checks}
        # Reuse the wrapper's topology checks, without allocating spike buffers.
        spikes = tf.TensorSpec([self._declared_batch_size, 0], self.compute_dtype)
        packed_checks = dict(
            (self.acceleration_report or {}).get("predicates", {}).get("use_packed_sm120_backward", {})
        )
        packed_checks["native recurrent connectivity"] = conn is not None
        effective["use_packed_sm120_backward"] = bool(
            conn is not None and _resolve_packed_sm120_backward(
                self._use_packed_sm120_backward, spikes, conn, self.synaptic_basis_weights,
                diagnostics=packed_checks,
            )
        )
        predicates["use_packed_sm120_backward"] = packed_checks
        input_paths = {}
        external_checks = dict(
            (self.acceleration_report or {}).get("predicates", {}).get("use_packed_sm120_external_backward", {})
        )
        for index, (name, net) in enumerate(self.inputs.items(), 1):
            connectivity = net.get("fused_connectivity")
            checks = {
                "native connectivity": connectivity is not None,
                "trainable input weights": net["input_weight_values"].trainable,
            }
            input_paths[name] = {
                "scalar_projection": index == self._scalar_input_source,
                "fixed4_forward": bool(net.get("use_fixed4_forward", False)),
                "fixed4_eligible": bool(connectivity is not None and connectivity["fixed4_eligible"]),
                "packed_backward": bool(
                    connectivity is not None and _resolve_packed_sm120_backward(
                        net.get("use_packed_sm120_backward", False), spikes,
                        connectivity, self.synaptic_basis_weights,
                        diagnostics=checks,
                    )
                ),
            }
            input_paths[name]["packed_blocked_by"] = (
                [label for label, ok in checks.items() if not ok]
                if not input_paths[name]["packed_backward"] else []
            )
            policy_checks = dict(checks)
            if connectivity is not None and connectivity["n_edges"] > 0:
                # Removing the packing override builds this optional metadata.
                policy_checks.pop("compact pair metadata is unavailable", None)
            input_paths[name]["packed_eligible"] = all(policy_checks.values())
            external_checks.update({f"{name}: {label}": ok for label, ok in checks.items()})
        effective["use_fixed4_input_forward"] = any(
            value["fixed4_forward"] for value in input_paths.values()
        )
        predicates["use_fixed4_input_forward"] = {
            "at least one native input with exactly four incoming edges per target": (
                any(value["fixed4_eligible"] for value in input_paths.values())
            ),
        }
        effective["use_packed_sm120_external_backward"] = any(
            value["packed_backward"] for value in input_paths.values()
        )
        predicates["use_packed_sm120_external_backward"] = external_checks
        effective["use_prepared_cpu_poisson"] = (
            "rollout_dependent" if self._use_prepared_cpu_poisson else False
        )
        if self._use_combined_current_sweep:
            effective["combined_current_target_tile_size"] = self.combined_current_target_tile_size
        for name in ("use_fused_recurrent_accumulation", "use_javier_recurrent_vjp"):
            existing = dict((self.acceleration_report or {}).get("predicates", {}).get(name, {}))
            existing.update({
                "use_pair_projection=True": self._use_pair_projection,
                "nonempty compact-pair connectivity": conn is not None and conn["n_pairs"] > 0,
                "uint32 recurrent connectivity": conn is not None and conn["index_dtype"] == "uint32",
                "four synaptic bases": self._n_syn_basis == 4,
                "loaded fused accumulator ABI": fused_recurrent_accumulation_available(),
            })
            predicates[name] = existing
        self.acceleration_report = finalize_acceleration_report(
            self.acceleration_report, requested, effective, predicates=predicates,
            policy_predicates={
                "use_packed_sm120_external_backward": {
                    "at least one eligible trainable native input": any(
                        value["packed_eligible"] for value in input_paths.values()
                    ),
                },
            },
        )
        self.acceleration_report["input_paths"] = input_paths
        if pair_option == "auto":
            entry = self.acceleration_report["effective"]["use_pair_projection"]
            entry["policy_predicates"] = pair_projection_predicates(
                self._use_fused_cuda, self._declared_batch_size, self._n_syn_basis,
            )
            entry["current_policy"] = all(entry["policy_predicates"].values())
            if not self._use_pair_projection and entry["current_policy"]:
                message = (
                    "Pair projection OFF: compatibility_v1 auto requires batch32/four bases; "
                    "this blocks fused recurrent accumulation and Javier VJP. "
                    'Current acceleration_profile="auto" admits pairing at this batch.'
                )
                self.acceleration_report["optimization_audit"].append({
                    "option": "use_pair_projection",
                    "classification": "avoidable_execution_override", "message": message,
                })
                io.log_warning(message)
        io.log_info(f"DPointNet final cell acceleration (not kernel-execution proof): {self.acceleration_report}")

    def _resolve_compact_training_options(
        self, execution, requested, *, _compact_recurrent, dynamics_mode, train_recurrent_per_type,
        temporal_gradient_precision, canonical_gradient_boundary,
    ):
        """Settle the resolved options for ``recurrent_layout="compact"`` (in place).

        The compact layout replaces every standard-CSR projection route for the recurrent
        population and all named inputs: their automatic selections are switched off with a
        report reason and explicit requests raise. FP32 masters in (compact) row order with
        the host lifecycle are required; neuron-state options keep their resolution.
        """
        from ..compact_inference import RECURRENT_OPTIONS
        from ..compact_training import compact_training_status

        unsupported = {
            "frozen compact inference connectivity": _compact_recurrent is not None,
            'dynamics_mode="nest"': dynamics_mode != "nest",
            "individually trainable recurrent weights (train_recurrent_per_type=False)":
                bool(train_recurrent_per_type),
            'temporal_gradient_precision="compute"': temporal_gradient_precision != "compute",
            "FP32 master variables": tf.as_dtype(self.variable_dtype) != tf.float32,
            "FP32 compute": tf.as_dtype(self.compute_dtype) != tf.float32,
        }
        failed = [name for name, bad in unsupported.items() if bad]
        if failed:
            raise ValueError('recurrent_layout="compact" requires ' + "; ".join(failed) + ".")
        status = compact_training_status()
        if status is not None:
            raise RuntimeError('recurrent_layout="compact": ' + status)
        if requested.get("use_csr_master_weights") is False:
            raise ValueError('recurrent_layout="compact" keeps FP32 masters in row order; '
                             "use_csr_master_weights=False is incompatible.")
        reason = "compact training connectivity replaces the standard CSR projection routes"
        for name in RECURRENT_OPTIONS:
            if name == "use_csr_master_weights":
                continue
            if requested.get(name) not in (None, False, "auto"):
                raise ValueError(f'{name}={requested[name]!r} is incompatible with recurrent_layout="compact".')
            execution[name] = False
            if self.acceleration_report is not None:
                self.acceleration_report["selected"][name] = False
                self.acceleration_report["reasons"][name] = reason
        execution["use_csr_master_weights"] = True
        if self.acceleration_report is not None:
            self.acceleration_report["selected"]["use_csr_master_weights"] = True
            self.acceleration_report["reasons"]["use_csr_master_weights"] = (
                "compact training keeps FP32 masters in compact row order")
            self.acceleration_report["recurrent_layout"] = "compact"

    def _initialize_compact_recurrent(self, host):
        if host.neurons != self._n_neurons or host.delay_steps != self.max_delay:
            raise ValueError("Compact connectivity differs from the cell's neuron/delay layout.")
        from ..compact_inference import validate_connectivity

        validate_connectivity(
            host.row_ptr, host.targets, host.neurons, len(host.basis), host.neurons * host.delay_steps,
        )
        self.recurrent_weight_values = host.master
        self._recurrent_export_factor = host.export_factor
        self.recurrent_dense_shape = self._n_neurons, self._n_neurons * self.max_delay
        self.recurrent_indices = None
        self.syn_ids = None
        self.pre_ind_table = None
        self.recurrent_fused_connectivity = None
        self.recurrent_csr_weight_values_compute = None
        self.recurrent_master_layout = None
        self._master_recurrent_connectivity = None
        self._unshared_recurrent_fused_connectivity = None
        self._recurrent_projection_basis_reference = None
        self.compact_row_ptr = self._untracked_variable(
            tf.Variable(host.row_ptr, trainable=False, dtype=tf.int64))
        self.compact_targets = self._untracked_variable(
            tf.Variable(host.targets, trainable=False, dtype=tf.uint32))
        self.compact_basis = tf.constant(host.basis, dtype=self.compute_dtype)
        self.recurrent_weight_values_compute = self._untracked_variable(
            tf.Variable(host.initial_compute, trainable=False, dtype=self.compute_dtype))
        host.row_ptr = None
        host.targets = None
        host.initial_compute = None

    def refresh_recurrent_weight_shadow(self):
        """Sync the compute-dtype shadow of the recurrent weights with the trained master.

        Under mixed precision the forward uses ``recurrent_weight_values_compute`` (a
        non-trainable float16 copy) while the optimizer updates the float32 master
        ``recurrent_weight_values``. This must be called after each optimizer step, else the
        forward keeps using stale weights and recurrent-weight training has no effect.
        Matches the reference V1_GLIF_model.
        """
        compact = getattr(self, "_compact_recurrent", None) is not None
        if compact:
            with tf.device("/CPU:0"):
                values = tf.cast(tf.gather(
                    self.recurrent_weight_values, self._compact_recurrent.order,
                ), self.compute_dtype)
                values = tf.debugging.check_numerics(values, "Nonfinite compact inference weights")
            self.recurrent_weight_values_compute.assign(values)
        elif getattr(self, "_csr_master_weights", False):
            return
        if (
            not compact
            and self.recurrent_weight_values_compute is not self.recurrent_weight_values
            and self.recurrent_weight_values.trainable
        ):
            self.recurrent_weight_values_compute.assign(
                tf.cast(self.recurrent_weight_values, self.compute_dtype)
            )
        recurrent_csr_shadow = getattr(
            self, "recurrent_csr_weight_values_compute", None
        )
        if not compact and recurrent_csr_shadow is not None and self.recurrent_weight_values.trainable:
            recurrent_csr_shadow.assign(
                reorder_csr_values(
                    tf.cast(self.recurrent_weight_values, self.compute_dtype),
                    self.recurrent_fused_connectivity,
                )
            )

        # Also sync any trainable input-weight shadows (e.g. trainable background weights),
        # which the input-current custom gradient reads in its forward pass.
        for input_net in self.inputs.values():
            master = input_net.get("input_weight_values")
            shadow = input_net.get("input_weight_values_compute")
            if shadow is None or shadow is master or not master.trainable:
                continue
            shadow.assign(tf.cast(master, self.compute_dtype))
            csr_shadow = input_net.get("csr_weight_values_compute")
            if csr_shadow is not None:
                csr_shadow.assign(
                    reorder_csr_values(
                        tf.cast(master, self.compute_dtype),
                        input_net["fused_connectivity"],
                    )
                )

    def _combined_routing_sources(self):
        """Named connectivities in combined-sweep source order."""
        sources = {"recurrent": self._recurrent_projection_connectivity()}
        for name, input_net in self.inputs.items():
            if input_net.get("input_type") != "current" and input_net.get("fused_connectivity") is not None:
                sources[name] = input_net["fused_connectivity"]
        return sources

    def adaptive_routing_plan(self):
        """Static per-source adaptive routing selection; None when the sweep is not combined."""
        if not self._use_combined_current_sweep or self.recurrent_fused_connectivity is None:
            return None
        from ..custom_ops.csr_spike_ops import adaptive_routing_plan

        sources = self._combined_routing_sources()
        plan = adaptive_routing_plan(
            list(sources.values()), target_tile_size=self.combined_current_target_tile_size,
            gather_sources=self._use_target_gather_projection,
            scalar_source=self._scalar_input_source,
        )
        return {
            "schema": plan["schema"], "wide_tile": plan["wide_tile"],
            "narrow_tile": plan["narrow_tile"],
            "traversals": dict(zip(sources, plan["traversals"])),
        }

    def combined_routing_geometry(self):
        """Static per-source routing geometry of the combined sweep in the active schema."""
        if not self._use_combined_current_sweep or self.recurrent_fused_connectivity is None:
            return None
        from ..custom_ops.csr_spike_ops import combined_routing_geometry

        sources = self._combined_routing_sources()
        geometry = combined_routing_geometry(
            list(sources.values()), target_tile_size=self.combined_current_target_tile_size,
            cooperative_rows=self._use_cooperative_row_projection,
            fanout_rows=self._use_fanout_row_projection,
            gather_sources=self._use_target_gather_projection,
            adaptive_routing=self._adaptive_routing,
            scalar_source=self._scalar_input_source,
        )
        return dict(zip(sources, geometry))

    def adaptive_routing_report(self):
        """Per-source routing mode, static policy and exact native routing-table census.

        ``routing_table_bytes`` sums live persistent routing tables keyed by the source's
        metadata allocation (dense per-operator tile tables, shared compressed segments,
        masks and gather tables), over every live operator instance; transient per-launch
        queue bytes are reported separately. Native tables are built on first execution.
        """
        if not self._use_combined_current_sweep or self.recurrent_fused_connectivity is None:
            return {}
        from ..custom_ops.csr_spike_ops import ADAPTIVE_ROUTING_SCHEMA as schema
        from ..custom_ops.csr_spike_ops import combined_routing_census

        sources = self._combined_routing_sources()
        plan = self.adaptive_routing_plan()
        census = combined_routing_census(list(sources.values()))
        adaptive = self._adaptive_routing
        geometry = self.combined_routing_geometry()
        report = {}
        for name, item in zip(sources, census):
            report[name] = {
                "adaptive": adaptive,
                "schema": schema if adaptive else "dense_tile_starts",
                "policy_traversal": geometry[name]["traversal"],
                "wide_tile": plan["wide_tile"],
                "narrow_tile": plan["narrow_tile"] if adaptive else plan["wide_tile"],
                **item,
            }
        return report

    def _settle_locality_row_schedule(self, glif_network, indices, syn_ids, batch_size):
        """Attach the recurrent locality row schedule, or settle ``"auto"`` to False, and say which."""
        from ..acceleration import LOCALITY_SCHEDULE_L2_RATIO
        from ..row_schedule import gpu_l2_cache_bytes, locality_row_schedule

        requested = self._use_locality_row_schedule
        connectivity = self.recurrent_fused_connectivity
        if requested is False:
            self.recurrent_row_schedule = "natural order (use_locality_row_schedule=False)"
            return
        from ..custom_ops.csr_spike_ops import (
            projected_slice_width, scheduled_accumulate_backward_available,
        )

        # Rechecked here: compatibility profiles pass an explicit "auto" through
        # without the resolver's prerequisites.
        checks = {
            "native recurrent CSR connectivity": connectivity is not None,
            "use_csr_master_weights=True": bool(self._csr_master_weights),
            "use_javier_recurrent_vjp=True": bool(self.use_javier_recurrent_vjp),
            "loaded row-scheduled accumulate ABI": scheduled_accumulate_backward_available(),
        }
        if connectivity is not None:
            n_sources = int(connectivity["n_sources"])
            checks["uint32 CSR metadata"] = connectivity["index_dtype"] == "uint32"
            checks["sources are whole delay slabs"] = n_sources % self._n_neurons == 0
            if requested == "auto":
                batch = int(batch_size) if isinstance(batch_size, Integral) and not isinstance(batch_size, bool) else None
                width = projected_slice_width(batch)
                # Plus the kernel's zero sentinel pair.
                projected = (int(connectivity["n_pairs"]) + 1) * width * 2
                handles = connectivity.metadata_resource_handles
                l2 = gpu_l2_cache_bytes(handles[0].device if handles else None)
                checks[
                    f"projected operand {projected / 2**20:.1f} MiB ({width}-sample slice) > "
                    f"{LOCALITY_SCHEDULE_L2_RATIO}x L2 "
                    f"({'unknown' if l2 is None else f'{l2 / 2**20:.0f} MiB'})"
                ] = l2 is not None and projected > LOCALITY_SCHEDULE_L2_RATIO * l2
        enabled = all(checks.values())
        if requested is True and not enabled:
            raise ValueError(
                "use_locality_row_schedule=True requires "
                + "; ".join(name for name, held in checks.items() if not held)
            )
        if enabled:
            positions = None
            if all(np.size(glif_network.get(axis, ())) == self._n_neurons for axis in ("x", "z")):
                positions = np.column_stack((glif_network["x"], glif_network["z"]))
            schedule, self.recurrent_row_schedule = locality_row_schedule(
                indices, syn_ids, self._n_neurons, n_sources, positions=positions,
            )
            connectivity.attach_row_schedule(schedule, self.recurrent_row_schedule)
        else:
            self.recurrent_row_schedule = "natural order (requires " + "; ".join(
                name for name, held in checks.items() if not held
            ) + ")"
        self._use_locality_row_schedule = enabled
        if self.acceleration_report is not None:
            name = "use_locality_row_schedule"
            self.acceleration_report["reasons"][name] = self.recurrent_row_schedule
            self.acceleration_report["selected"][name] = enabled
            if requested == "auto":
                self.acceleration_report["automatic"][name] = enabled
            self.acceleration_report["predicates"].setdefault(name, {}).update(checks)
        io.log_info(f"DPointNet recurrent backward row schedule: {self.recurrent_row_schedule}")

    def close_fused_cuda(self):
        from ..compact_training import is_compact

        # Compact layouts hold only ordinary variables (and Keras may track them as plain dicts).
        connectivity = getattr(self, "recurrent_fused_connectivity", None)
        if connectivity is not None and not is_compact(connectivity):
            connectivity.close()
        connectivity = getattr(self, "_unshared_recurrent_fused_connectivity", None)
        if connectivity is not None:
            connectivity.close()
        for input_net in self.inputs.values():
            connectivity = input_net.get("fused_connectivity")
            if connectivity is not None and not is_compact(connectivity):
                connectivity.close()

    def _recurrent_projection_connectivity(self, alternate_basis=False):
        connectivity = self.recurrent_fused_connectivity
        if (
            connectivity is None
            or not connectivity.get("projection_basis_shared", False)
            or (
                not alternate_basis
                and self.synaptic_basis_weights is self._recurrent_projection_basis_reference
            )
        ):
            return connectivity
        if self._unshared_recurrent_fused_connectivity is None:
            with tf.init_scope():
                self._unshared_recurrent_fused_connectivity = build_csr_connectivity(
                    self.recurrent_indices.numpy(),
                    self.syn_ids.numpy(),
                    self.recurrent_dense_shape[1],
                    self._n_neurons,
                    connectivity["n_synapse_types"],
                    build_compact_pairs=self._use_pair_projection,
                    sort_by_target=(
                        self._use_forward_run_aggregation or self._use_combined_current_sweep
                    ),
                )
        return self._unshared_recurrent_fused_connectivity

    def calculate_i_rec_with_custom_grad(
        self, rec_z_buf, projection_values=None, recurrent_weight_carrier=None, vjp_only=False
    ):
        if self._compact_training:
            if projection_values is not None or recurrent_weight_carrier is not None or vjp_only:
                raise ValueError(
                    'recurrent_layout="compact" trains only through the direct recorded adjoint.')
            from ..compact_training import currents
            return tf.stop_gradient(currents(
                rec_z_buf, self.recurrent_fused_connectivity, self.recurrent_weight_values,
                _rollout_constant(self, "synaptic_basis_weights"),
            ))
        if getattr(self, "_compact_recurrent", None) is not None:
            if projection_values is not None or recurrent_weight_carrier is not None:
                raise ValueError("Compact inference does not support recurrent adjoints.")
            from ..custom_ops.compact_inference_ops import currents
            return currents(
                rec_z_buf, self.compact_row_ptr, self.compact_targets,
                self.recurrent_weight_values_compute,
                self.compact_basis, self._n_neurons,
            )
        basis, weight = (
            (_rollout_constant(self, "synaptic_basis_weights"),
             (self.recurrent_weight_values if self._csr_master_weights else
              self.recurrent_csr_weight_values_compute) if self._use_fused_cuda
             else self.recurrent_weight_values_compute)
            if projection_values is None else projection_values
        )
        if self._use_fused_cuda:
            connectivity = self._recurrent_projection_connectivity(
                alternate_basis=projection_values is not None
            )
            if recurrent_weight_carrier is not None:
                if projection_values is not None:
                    raise ValueError(
                        "Weight-carrier recurrent accumulation is not compatible "
                        "with alternate projection values."
                    )
                return fused_recurrent_weight_carry(
                    rec_z_buf,
                    recurrent_weight_carrier,
                    weight,
                    connectivity,
                    basis,
                    self._n_neurons,
                    _rollout_constant(self, "_recurrent_dampening"),
                    vjp_only=vjp_only,
                    **({'csr_master_weights': True} if self._csr_master_weights else {}),
                    use_javier_batch32_backward=self.use_javier_recurrent_vjp,
                    use_active_row_forward=(
                        rec_z_buf.shape[0] != 32 and self._use_active_row_forward
                    ),
                    use_forward_run_aggregation=(
                        rec_z_buf.shape[0] != 32
                        and self._use_forward_run_aggregation
                        and connectivity.get(
                            "has_repeated_targets", False
                        )
                    ),
                    use_device_active_queue_forward=(
                        rec_z_buf.shape[0] != 32
                        and self._use_device_active_queue_forward
                    ),
                )
            return fused_spike_currents(
                rec_z_buf,
                self.recurrent_weight_values,
                weight,
                connectivity,
                basis,
                self._n_neurons,
                compute_spike_gradient=True,
                compute_weight_gradient=self.recurrent_weight_values.trainable,
                spike_gradient_scale=_rollout_constant(self, "_recurrent_dampening"),
                use_packed_sm120_backward=self._use_packed_sm120_backward,
                write_csr_weight_gradient=(self._use_direct_csr_recurrent_gradient),
                use_small_batch_backward=self._use_small_batch_recurrent_backward,
                use_active_row_forward=self._use_active_row_forward,
                use_forward_run_aggregation=(
                    self._use_forward_run_aggregation
                    and connectivity.get(
                        "has_repeated_targets", False
                    )
                ),
                use_device_active_queue_forward=self._use_device_active_queue_forward,
                vjp_only=vjp_only,
                    **({'csr_master_weights': True} if self._csr_master_weights else {}),
            )
        return calculate_synaptic_currents(
            rec_z_buf,
            self.recurrent_indices,
            self.recurrent_weight_values,
            weight,
            self.recurrent_dense_shape,
            basis,
            self.syn_ids,
            self.pre_ind_table,
            _rollout_constant(self, "_recurrent_dampening"),
        )

    def restore_segmented_variable_gradients(self, variables, gradients):
        if getattr(self, "_csr_master_weights", False):
            return gradients
        master = self.recurrent_weight_values
        master_value = master.value
        master_candidates = (master, master_value)
        for value in (master, master_value):
            if isinstance(value, tf.distribute.DistributedValues):
                master_candidates += tuple(value.values)
        transformed = []
        found_recurrent = False
        for variable, gradient in zip(variables, gradients):
            if any(variable is candidate for candidate in master_candidates):
                gradient = restore_csr_values(
                    gradient, self.recurrent_fused_connectivity
                )
                found_recurrent = True
            transformed.append(gradient)
        if not found_recurrent:
            raise RuntimeError(
                "Direct CSR recurrent gradient could not locate its FP32 master."
            )
        return tuple(transformed)

    def calculate_input_current_from_firing_probabilities(
        self, x_t, input_net, projection_values=None
    ):
        """Input current when the input is firing PROBABILITIES (rate/'current' input) rather
        than discrete spikes. Computes I[:, post, r] = sum_pre w[post,pre]*basis[type,r]*prob[pre]
        via a per-receptor sparse-dense matmul. Ported from the reference V1_GLIF_model;
        uses the per-input dict (input_net) like calculate_input_current_from_spikes.
        """
        batch_size = tf.shape(x_t)[0]
        input_indices = input_net["input_indices"]
        basis, input_weight_values = (
            (_rollout_constant(self, "synaptic_basis_weights"), input_net["input_weight_values"])
            if projection_values is None else projection_values
        )
        input_syn_ids = input_net["input_syn_ids"]
        input_dense_shape = input_net["input_dense_shape"]

        i_in = tf.TensorArray(dtype=self.compute_dtype, size=self._n_syn_basis)
        for r_id in range(self._n_syn_basis):
            input_weights_factors = tf.gather(
                basis[:, r_id], input_syn_ids, axis=0
            )
            weights_syn_receptors = (
                tf.cast(input_weight_values, self.compute_dtype) * input_weights_factors
            )
            sparse_w_in = tf.sparse.SparseTensor(
                input_indices, weights_syn_receptors, input_dense_shape
            )
            i_receptor = tf.sparse.sparse_dense_matmul(
                sparse_w_in, tf.cast(x_t, self.compute_dtype), adjoint_b=True
            )
            i_in = i_in.write(r_id, i_receptor)
        i_in = i_in.stack()
        i_in = tf.transpose(i_in)  # -> [batch, n_neurons, n_syn_basis] after reshape
        i_in_flat = tf.reshape(i_in, [batch_size * self._n_neurons, self._n_syn_basis])
        return i_in_flat

    def calculate_input_current_from_spikes(
        self, x_t, input_net, initial_currents=None, projection_values=None, vjp_only=False
    ):
        if self._compact_training:
            if projection_values is not None or vjp_only:
                raise ValueError(
                    'recurrent_layout="compact" trains only through the direct recorded adjoint.')
            from ..compact_training import currents
            result = tf.stop_gradient(currents(
                tf.cast(x_t, self.compute_dtype), input_net["fused_connectivity"],
                input_net["input_weight_values"], _rollout_constant(self, "synaptic_basis_weights"),
            ))
            return result if initial_currents is None else initial_currents + result
        basis, weight = (
            (_rollout_constant(self, "synaptic_basis_weights"),
             (input_net["input_weight_values"] if self._csr_master_weights else
              input_net["csr_weight_values_compute"]) if self._use_fused_cuda
             else input_net["input_weight_values_compute"])
            if projection_values is None else projection_values
        )
        if self._use_fused_cuda:
            return fused_spike_currents(
                tf.cast(x_t, self.compute_dtype),
                input_net["input_weight_values"],
                weight,
                input_net["fused_connectivity"],
                basis,
                self._n_neurons,
                compute_spike_gradient=False,
                compute_weight_gradient=input_net["input_weight_values"].trainable,
                use_fixed4_forward=input_net.get("use_fixed4_forward", False),
                initial_currents=initial_currents,
                use_active_row_forward=self._use_active_row_forward,
                use_forward_run_aggregation=(
                    self._use_forward_run_aggregation
                    and input_net["fused_connectivity"].get(
                        "has_repeated_targets", False
                    )
                ),
                use_device_active_queue_forward=self._use_device_active_queue_forward,
                use_packed_sm120_backward=input_net.get(
                    "use_packed_sm120_backward", False
                ),
                vjp_only=vjp_only,
                **({'csr_master_weights': True} if self._csr_master_weights else {}),
            )
        # Memory-efficient input current via the @tf.custom_gradient module function: the forward
        # reads the compute-dtype shadow and the backward recomputes the cheap basis gather (instead
        # of retaining per-timestep activations), while the gradient targets the trainable master.
        return calculate_input_currents(
            x_t,
            input_net["input_indices"],
            input_net["input_weight_values"],
            weight,
            input_net["input_dense_shape"],
            basis,
            input_net["input_syn_ids"],
            input_net["pre_input_ind_table"],
        )

    def update_psc(self, psc, psc_rise, rec_inputs):
        dtype = psc.dtype
        if self.state_precision == "selective":
            psc, psc_rise, rec_inputs = (
                tf.cast(value, self.state_dtype)
                for value in (psc, psc_rise, rec_inputs)
            )
        new_psc_rise = psc_rise * self.syn_decay + rec_inputs * self.psc_initial
        new_psc = psc * self.syn_decay + self._dt * self.syn_decay * psc_rise
        return tf.cast(new_psc, dtype), tf.cast(new_psc_rise, dtype)

    def _dense_update_impl(
        self, batch_size, prev_z, v, r, asc, psc_rise, psc, rec_inputs
    ):
        # new_psc, new_psc_rise = self.update_psc(psc, psc_rise, rec_inputs)
        # new_psc_rise = psc_rise * self.syn_decay + rec_inputs * self.psc_initial
        # new_psc = psc * self.syn_decay + self._dt * self.syn_decay * psc_rise
        new_psc, new_psc_rise = self.update_psc(psc, psc_rise, rec_inputs)
        prev_z = tf.cast(prev_z, v.dtype)
        psc = tf.cast(psc, v.dtype)

        # Calculate the ASC variables
        asc = tf.reshape(asc, (batch_size, self._n_neurons, 2))
        # new_asc = self.asc_decay * asc + tf.expand_dims(prev_z, axis=-1) * self.asc_amps
        new_asc = (
            self.asc_decay * asc
            + tf.expand_dims(
                tf.stop_gradient(prev_z) if self.detach_asc_reset else prev_z, axis=-1
            )
            * self.asc_amps
        )
        new_asc = tf.reshape(new_asc, (batch_size, self._n_neurons * 2))
        # Calculate the postsynaptic current
        input_current = tf.reshape(
            psc, (batch_size, self._n_neurons, self._n_syn_basis)
        )
        input_current = tf.reduce_sum(input_current, -1)
        # Add all the postsynaptic current sources
        c1 = input_current + tf.reduce_sum(asc, axis=-1)  # + self.gathered_g
        # Compute membrane update in variable_dtype (fp32 under mixed policy) for
        # more stable threshold crossings, then store state in compute_dtype.
        # decayed_v = self.decay * v
        # reset_current = prev_z * self.v_gap
        # new_v = decayed_v + self.current_factor * c1 + reset_current
        # new_v = self.decay * v + self.current_factor * c1 - prev_z
        # new_v = self.decay * v + self.current_factor * c1 - tf.stop_gradient(prev_z)
        # Damp only the voltage self-loop. We intentionally leave
        # current_factor * c1 untouched so recurrent/input pathways keep full credit.
        dampened_v = straight_through_dampen(v, self._voltage_gradient_dampening)
        new_v = (
            self.decay * dampened_v
            + self.current_factor * c1
            - (tf.stop_gradient(prev_z) if self.detach_reset else prev_z)
        )
        # new_v = self.decay * dampened_v + self.current_factor * c1 - prev_z
        # Update the voltage according to the LIF equation and the refractory period
        # New r is a variable that accounts for the refractory period in which a neuron cannot spike
        refractory_dtype = r.dtype
        prev_spike = tf.cast(prev_z, dtype=refractory_dtype)
        t_ref_steps = tf.cast(self.t_ref_steps, dtype=refractory_dtype)
        new_r = tf.stop_gradient(
            tf.maximum(
                r + prev_spike * t_ref_steps - tf.cast(1, refractory_dtype),
                tf.cast(0, refractory_dtype),
            )
        )  # prevent gradients from flowing through the refractory state

        if self._hard_reset:
            # Here we keep the voltage at the reset value during the refractory period
            refractory_mask = tf.greater(new_r, 0)
            new_v = tf.where(refractory_mask, self.v_reset, new_v)
            # Here we make a hard reset and let the voltage freely evolve but we do not let the
            # neuron spike during the refractory period

        # new_v_state = tf.cast(new_v, self.compute_dtype)
        return new_v, new_r, new_asc, new_psc_rise, new_psc

    def advance_noise_seed(self):
        """Select a fresh logical-rollout stream outside recomputed chunks."""
        stream_id = self.noise_stream.assign_add(tf.constant(1, dtype=tf.int64))
        self.noise_seed.assign(self._noise_seed_base + stream_id)

    def reset_voltage_penalty_state(self, state):
        if self._online_voltage_losses:
            return tuple(state[:-1]) + (tf.zeros_like(state[-1]),)
        return tuple(state)

    def calculate_noise_current(
        self, batch_size, noise_step, input_net, initial_currents=None, noise_seed=None,
        projection_values=None,
    ):
        rest_of_brain = GLIF3Cell.sample_noise_spikes(
            self, batch_size, noise_step, input_net, noise_seed=noise_seed
        )
        return self.calculate_input_current_from_spikes(
            rest_of_brain, input_net, initial_currents=initial_currents,
            **({} if projection_values is None else {"projection_values": projection_values}),
        )

    def sample_noise_spikes(self, batch_size, noise_step, input_net, noise_seed=None):
        if getattr(self, "_use_prepared_cpu_poisson", False):
            from .state_rnn import _prepared_noise_for

            prepared = _prepared_noise_for(self, input_net)
            if prepared is not None:
                if noise_seed is not None:
                    raise ValueError("Prepared CPU Poisson does not accept an overridden step seed.")
                return prepared
        if getattr(self, "_use_device_poisson", False):
            rollout_seed = getattr(self, "_rollout_noise_seed", None)
            base_seed = tf.cast(
                (
                    noise_seed
                    if noise_seed is not None
                    else rollout_seed if rollout_seed is not None else self.noise_seed
                ),
                tf.int32,
            )
            replica_id = data_parallel_replica_id()
            seed = tf.stack(
                [
                    base_seed + tf.cast(replica_id, tf.int32) * 1000003,
                    tf.cast(noise_step[0], tf.int32),
                ]
            )
            shape = [
                batch_size,
                input_net.get("input_dim", input_net["input_dense_shape"][1]),
            ]
            uniform = tf.random.stateless_uniform(shape, seed=seed, dtype=tf.float64)
            counts = tf.searchsorted(
                input_net["poisson_cdf"], tf.reshape(uniform, [-1]), side="right"
            )
            return tf.reshape(counts, shape)
        # StatelessRandomPoisson only has a CPU kernel. Building every input on
        # the host keeps the sampler off the device stream: a device-resident
        # seed, rate or shape costs an in-order round trip every time step.
        with tf.device("/CPU:0"):
            step_seed = tf.cast(noise_step[0], tf.int32)
            rollout_seed = getattr(self, "_rollout_noise_seed", None)
            base_seed = tf.cast(
                noise_seed if noise_seed is not None
                else rollout_seed if rollout_seed is not None
                else self.noise_seed,
                tf.int32,
            )
            replica_id = data_parallel_replica_id()
            noise_seed = tf.stack(
                [base_seed + replica_id * tf.constant(1000003, dtype=tf.int32), step_seed],
                axis=0,
            )
            static_batch = tf.get_static_value(batch_size)
            poisson_shape = tf.stack(
                [
                    (tf.constant(int(static_batch), tf.int32)
                     if static_batch is not None
                     else tf.cast(batch_size, tf.int32)),
                    tf.cast(
                        input_net.get("input_dim", input_net["input_dense_shape"][1]),
                        tf.int32,
                    ),
                ],
                axis=0,
            )
            rest_of_brain = tf.random.stateless_poisson(
                shape=poisson_shape,
                seed=noise_seed,
                lam=(
                    tf.constant(input_net["spike_prob_value"], dtype=self.compute_dtype)
                    if "spike_prob_value" in input_net
                    else input_net["spike_prob"]
                ),
                dtype=tf.int32,
            )
        return rest_of_brain

    def validate_state_precision(self, states):
        if self.state_precision == "selective" and (
            states[1].dtype != tf.float32
            or states[3].dtype != tf.float32
            or any(states[i].dtype != tf.float16 for i in (0, 4, 5))
            or (self._input_history_size and states[7].dtype != tf.float16)
        ):
            raise ValueError(
                "Selective precision requires FP32 voltage/ASC and FP16 "
                "synaptic/history initial state; explicitly convert a "
                "compute-policy state before continuing."
            )

    def _capture_adjoint_projection_values(self):
        values = [
            self.recurrent_csr_weight_values_compute
            if self._use_fused_cuda else self.recurrent_weight_values_compute
        ]
        for net in self.inputs.values():
            if net["input_type"] == "current":
                value = tf.cast(net["input_weight_values"], self.compute_dtype)
            else:
                value = (
                    net["csr_weight_values_compute"]
                    if self._use_fused_cuda else net["input_weight_values_compute"]
                )
            values.append(value)
        return tf.identity(self.synaptic_basis_weights), tuple(tf.identity(v) for v in values)

    def _prepare_adjoint_projection_context(self, saved_values=None):
        basis = tf.cast(
            self.synaptic_basis_weights if saved_values is None else saved_values[0],
            tf.float32,
        )

        def frame(index, master, shadow, csr, continuous=False):
            saved_weight = None if saved_values is None else saved_values[1][index]
            if continuous:
                weight = _primal_with_vjp(
                    tf.cast(
                        tf.cast(master, self.compute_dtype) if saved_weight is None else saved_weight,
                        tf.float32,
                    ),
                    tf.cast(master, tf.float32),
                )
                return basis, None, None, weight
            if saved_weight is not None:
                if self._use_fused_cuda:
                    csr = saved_weight
                else:
                    shadow = saved_weight
            return (
                basis,
                tf.cast(shadow, tf.float32) if not self._use_fused_cuda else None,
                tf.cast(csr, tf.float32) if self._use_fused_cuda else None,
                None,
            )

        return (
            frame(
                0,
                self.recurrent_weight_values,
                self.recurrent_weight_values_compute,
                getattr(self, "recurrent_csr_weight_values_compute", None),
            ),
            *(
                frame(
                    index + 1,
                    net["input_weight_values"],
                    net["input_weight_values_compute"],
                    net.get("csr_weight_values_compute"),
                    net["input_type"] == "current",
                )
                for index, net in enumerate(self.inputs.values())
            ),
        )

    def _adjoint_projection(
        self,
        spikes,
        input_net=None,
        continuous=False,
        context=None,
        vjp_only=False,
        recurrent_weight_carrier=None,
    ):
        """FP32 linear VJP at the quantized projection weights and spike values."""
        basis = tf.cast(self.synaptic_basis_weights, tf.float32)
        recurrent = input_net is None
        if recurrent:
            master = self.recurrent_weight_values
            shadow = self.recurrent_weight_values_compute
            indices, syn_ids, shape = (
                self.recurrent_indices,
                self.syn_ids,
                self.recurrent_dense_shape,
            )
            table = self.pre_ind_table if not self._use_fused_cuda else None
            connectivity = (
                self._recurrent_projection_connectivity(alternate_basis=context is not None)
                if self._use_fused_cuda else None
            )
            csr = (
                self.recurrent_csr_weight_values_compute
                if self._use_fused_cuda
                else None
            )
        else:
            master = input_net["input_weight_values"]
            shadow = input_net["input_weight_values_compute"]
            indices, syn_ids, shape = (
                input_net["input_indices"],
                input_net["input_syn_ids"],
                input_net["input_dense_shape"],
            )
            table = input_net.get("pre_input_ind_table")
            connectivity = input_net.get("fused_connectivity")
            csr = input_net.get("csr_weight_values_compute")
        if context is not None:
            basis, shadow, csr, weight = context
        elif continuous:
            weight = _primal_with_vjp(
                tf.cast(tf.cast(master, self.compute_dtype), tf.float32),
                tf.cast(master, tf.float32),
            )
        if continuous:
            receptors = []
            for receptor in range(self._n_syn_basis):
                values = weight * tf.gather(basis[:, receptor], syn_ids)
                matrix = tf.sparse.SparseTensor(indices, values, shape)
                receptors.append(
                    tf.transpose(
                        tf.sparse.sparse_dense_matmul(matrix, spikes, adjoint_b=True)
                    )
                )
            return tf.reshape(tf.stack(receptors, axis=-1), (-1, self._n_syn_basis))
        if self._use_fused_cuda:
            if recurrent_weight_carrier is not None:
                if not recurrent or not vjp_only:
                    raise ValueError(
                        "The weight carrier is for recurrent VJP-only replay."
                    )
                return fused_recurrent_weight_carry(
                    spikes,
                    recurrent_weight_carrier,
                    tf.cast(csr, tf.float32),
                    connectivity,
                    basis,
                    self._n_neurons,
                    self._recurrent_dampening,
                )
            return fused_spike_currents(
                spikes,
                master,
                tf.cast(csr, tf.float32),
                connectivity,
                basis,
                self._n_neurons,
                compute_spike_gradient=recurrent,
                compute_weight_gradient=master.trainable,
                spike_gradient_scale=(
                    tf.cast(self._recurrent_dampening, tf.float32) if recurrent else 1.0
                ),
                use_packed_sm120_backward=False,
                vjp_only=vjp_only,
                write_csr_weight_gradient=recurrent
                and self._use_direct_csr_recurrent_gradient,
            )
        if recurrent:
            return calculate_synaptic_currents(
                spikes,
                indices,
                master,
                tf.cast(shadow, tf.float32),
                shape,
                basis,
                syn_ids,
                table,
                tf.cast(self._recurrent_dampening, tf.float32),
            )
        return calculate_input_currents(
            spikes,
            indices,
            master,
            tf.cast(shadow, tf.float32),
            shape,
            basis,
            syn_ids,
            table,
        )

    def _adjoint_currents(
        self,
        inputs,
        states,
        projection_context=None,
        noise_seed=None,
        vjp_only=False,
        recurrent_weight_carrier=None,
    ):
        recurrent = self._adjoint_projection(
            states[0],
            context=None if projection_context is None else projection_context[0],
            vjp_only=vjp_only,
            recurrent_weight_carrier=recurrent_weight_carrier,
        )
        if recurrent_weight_carrier is not None:
            recurrent, recurrent_weight_carrier = recurrent
        currents = [recurrent]
        history = []
        batch = tf.shape(inputs)[0]
        for index, net in enumerate(self.inputs.values()):
            internal = net["input_type"] in ("poisson_spikes_internal", "noisy_current")
            spikes = (
                tf.cast(
                    self.sample_noise_spikes(
                        batch, states[6], net, noise_seed=noise_seed
                    ),
                    tf.float32,
                )
                if internal
                else quantized_fp32(
                    inputs[:, self.inputs_idx[index] : self.inputs_idx[index + 1]]
                )
            )
            if self.dynamics_mode == "nest":
                start, stop = net["history_start"], net["history_stop"]
                if stop > start:
                    current_spikes = spikes
                    prior_history = states[7][:, start:stop]
                    updated_history = tf.concat([current_spikes, prior_history], axis=1)
                    history.append(updated_history[:, : stop - start])
                    uniform_delay_steps = net.get("uniform_delay_steps")
                    if uniform_delay_steps is None:
                        spikes = updated_history
                    elif uniform_delay_steps > 1:
                        offset = (uniform_delay_steps - 2) * net["input_dim"]
                        spikes = prior_history[:, offset : offset + net["input_dim"]]
            currents.append(
                self._adjoint_projection(
                    spikes,
                    net,
                    continuous=net["input_type"] == "current",
                    vjp_only=vjp_only,
                    context=(
                        None
                        if projection_context is None
                        else projection_context[index + 1]
                    ),
                )
            )
        values = tf.reshape(
            tf.add_n(currents), (batch, self._n_neurons * self._n_syn_basis)
        )
        result = values * tf.cast(self._lr_scale, tf.float32), history
        return (
            result + (recurrent_weight_carrier,)
            if recurrent_weight_carrier is not None
            else result
        )

    def prepare_rollout_constants(self):
        from ..distribution import data_parallel_worker_devices

        devices = data_parallel_worker_devices() or ()
        if len(devices) < 2:
            return {}
        context = tf.distribute.get_replica_context()
        replica = (
            0 if context is None
            else tf.get_static_value(context.replica_id_in_sync_group)
        )
        if replica is None:
            raise ValueError("Rollout constants require a statically resolved local replica.")
        names = (
            "synaptic_basis_weights", "_nest_type_indices", "t_ref_steps",
            "_dt", "v_th", "_dampening_factor", "_gauss_std",
            "_voltage_gradient_dampening", "_recurrent_dampening", "_lr_scale",
            "_nest_type_first_indices", "syn_decay", "psc_initial", "asc_decay",
            "v_reset",
        )
        if self.dynamics_mode == "nest":
            names += ("asc_mean", "asc_refractory_decay", "psc_voltage", "rise_voltage")
        values = {name: getattr(self, name) for name in names}
        # Lift immutable captures out of checkpoint graphs, not just timestep loops.
        with tf.init_scope(), tf.device(devices[int(replica)]):
            return {
                name: value if isinstance(value, tf.Variable) else tf.identity(value)
                for name, value in values.items()
            }

    def prepare_rollout_nest_coefficients(self):
        if not (
            self._use_prepacked_nest_coefficients
            and self.dynamics_mode == "nest"
            and self._use_fused_state
        ):
            return None
        coefficients = pack_nest_state_coefficients(
            tf.constant(self._n_neurons, dtype=tf.int32),
            self.state_dtype,
            syn_decay=_rollout_constant(self, "syn_decay"),
            psc_initial=_rollout_constant(self, "psc_initial"),
            asc_decay=_rollout_constant(self, "asc_decay"),
            asc_amps=self.asc_amps,
            decay=self.decay,
            current_factor=self.current_factor,
            asc_mean=_rollout_constant(self, "asc_mean"),
            asc_refractory_decay=_rollout_constant(self, "asc_refractory_decay"),
            psc_voltage=_rollout_constant(self, "psc_voltage"),
            rise_voltage=_rollout_constant(self, "rise_voltage"),
            v_reset=_rollout_constant(self, "v_reset"),
            voltage_gradient_dampening=_rollout_constant(
                self, "_voltage_gradient_dampening"
            ),
        )
        kernel_coefficients = (
            tf.transpose(coefficients)
            if tf.as_dtype(self.state_dtype) == tf.float32
            else coefficients
        )
        if self._use_type_indexed_nest_coefficients:
            type_table_bytes = (
                self._nest_type_count
                * 28
                * np.dtype(tf.as_dtype(self.state_dtype).as_numpy_dtype).itemsize
            )
            if self._use_static_type_indexed_nest_dispatch:
                if type_table_bytes > 48 * 1024:
                    raise ValueError(
                        "Static type-indexed NEST dispatch requires the compact "
                        "coefficient table to fit in CUDA shared memory."
                    )
                type_coefficients = tf.gather(
                    coefficients, _rollout_constant(self, "_nest_type_first_indices")
                )
                type_indices = _rollout_constant(self, "_nest_type_indices")
                type_identity = tf.constant(True)
            else:
                type_coefficients, type_indices, type_identity = (
                    pack_type_indexed_nest_state_coefficients(
                        coefficients,
                        _rollout_constant(self, "_nest_type_indices"),
                        _rollout_constant(self, "_nest_type_first_indices"),
                    )
                )
                type_identity = tf.logical_and(
                    type_identity, tf.constant(type_table_bytes <= 48 * 1024)
                )
            guard_device = (
                self.recurrent_weight_values_compute.handle.device
                if self._guarded_type_indexed_dispatch else "/CPU:0"
            )
            with tf.device(guard_device):
                type_identity = tf.identity(type_identity)
            return (
                coefficients,
                kernel_coefficients,
                type_coefficients,
                type_indices,
                type_identity,
                self._require_type_indexed_nest_coefficients,
            )
        return coefficients, kernel_coefficients

    def call(self, inputs, states):
        self._validate_direct_temporal_gradients()
        return self._call_impl(inputs, states)

    def _validate_direct_temporal_gradients(self):
        if self.temporal_gradient_precision == "float32":
            raise ValueError(
                "FP32 temporal gradients require TemporalAdjointRunner or ExplicitStateRNN; "
                "a direct cell tape cannot carry FP32 gradients through FP16 state."
            )

    def advance_with_currents(self, inputs, states, currents, *, noise_seed=None):
        """Advance the base GLIF transition with already-summed synaptic currents.

        ``currents`` has shape ``[batch, n_neurons * n_syn_basis]`` and includes
        the normal learning-rate scaling. Pass the complete base carry, without
        subclass release state. Inputs remain necessary to advance external
        delay history, including replay-safe Poisson history.
        ``noise_seed`` is the optional scalar base seed, not a stateless RNG pair.

        Current and floating-state credit stay live under ordinary tapes and
        segmented recomputation. This does not implement FP32 temporal adjoints,
        a carrier restoration boundary or a subclass's release-state update.
        """
        self._validate_direct_temporal_gradients()
        if currents is None:
            raise ValueError("advance_with_currents requires explicit synaptic currents.")
        # Bypass a subclass projection override while retaining the base transition.
        return GLIF3Cell._call_impl(
            self, inputs, states, recorded_currents=currents, noise_seed=noise_seed
        )

    _supports_recorded_currents = True

    def _project_step_currents(
        self,
        inputs,
        states,
        noise_seed=None,
        projection_values=None,
        recurrent_weight_carrier=None,
        vjp_only=False,
    ):
        """Original compute-dtype math, optionally at immutable rollout weights."""

        def frame(index):
            return (
                {} if projection_values is None else
                {"projection_values": (projection_values[0], projection_values[1][index])}
            )

        # A static batch keeps reshape shapes host constants; a device int64
        # shape forces a device-to-host copy every time step.
        batch_size = (
            int(inputs.shape[0])
            if inputs.shape[0] is not None
            else tf.cast(tf.shape(inputs)[0], dtype=tf.int64)
        )
        z_buf, noise_step = states[0], states[6]
        new_input_history = []
        direct_master = self._csr_master_weights and not self._use_fused_cuda
        optimized_master = self._csr_master_weights and self._use_fused_cuda
        if optimized_master and projection_values is not None:
            raise ValueError("CSR master weights do not support alternate saved projection values.")
        if direct_master and (projection_values is not None or recurrent_weight_carrier is not None):
            raise ValueError("The CPU CSR-master reference does not support alternate values or CSR carriers.")
        combined = self._use_combined_current_sweep or direct_master
        if vjp_only and (not self._use_combined_current_sweep or direct_master):
            raise ValueError("Projection-only VJPs require the native joint-current route.")
        if combined:
            combined_spikes = [tf.cast(z_buf, self.compute_dtype)]
            combined_weights = [
                self.recurrent_weight_values if optimized_master else
                self.recurrent_csr_weight_values_compute if projection_values is None
                else projection_values[1][0]
            ]
            combined_connections = [self._recurrent_projection_connectivity(
                alternate_basis=projection_values is not None
            )]
        i_rec = None if direct_master else self.calculate_i_rec_with_custom_grad(
            tf.cast(z_buf, self.compute_dtype),
            recurrent_weight_carrier=recurrent_weight_carrier,
            vjp_only=combined,
            **frame(0),
        )
        if recurrent_weight_carrier is not None:
            i_rec, recurrent_weight_carrier = i_rec

        rec_inputs = i_rec
        extern_currents = []
        for idx, input_net in enumerate(self.inputs.values()):
            if self.dynamics_mode == "legacy" and input_net["input_type"] in (
                "poisson_spikes_internal",
                "noisy_current",
            ):
                if self._use_fused_current_accumulation:
                    rec_inputs = self.calculate_noise_current(
                        batch_size,
                        noise_step,
                        input_net,
                        initial_currents=rec_inputs,
                        noise_seed=noise_seed,
                        **frame(idx + 1),
                    )
                else:
                    extern_currents.append(
                        self.calculate_noise_current(
                            batch_size, noise_step, input_net, noise_seed=noise_seed,
                            **frame(idx + 1),
                        )
                    )
                continue

            input_spikes = inputs[:, self.inputs_idx[idx] : self.inputs_idx[idx + 1]]
            if self.dynamics_mode == "nest":
                if input_net["input_type"] in (
                    "poisson_spikes_internal",
                    "noisy_current",
                ):
                    input_spikes = self.sample_noise_spikes(
                        batch_size, noise_step, input_net, noise_seed=noise_seed
                    )
                input_spikes = tf.cast(input_spikes, self.compute_dtype)
                history_start, history_stop = (
                    input_net["history_start"],
                    input_net["history_stop"],
                )
                if history_stop > history_start:
                    current_input_spikes = input_spikes
                    prior_history = tf.cast(
                        states[7][:, history_start:history_stop],
                        self.compute_dtype,
                    )
                    updated_history = tf.concat(
                        [current_input_spikes, prior_history], axis=1
                    )
                    new_input_history.append(
                        updated_history[:, : history_stop - history_start]
                    )
                    uniform_delay_steps = input_net.get("uniform_delay_steps")
                    if uniform_delay_steps is None:
                        input_spikes = updated_history
                    elif uniform_delay_steps > 1:
                        offset = (uniform_delay_steps - 2) * input_net["input_dim"]
                        input_spikes = prior_history[
                            :, offset : offset + input_net["input_dim"]
                        ]
            if input_net["input_type"] == "current":
                extern_currents.append(
                    self.calculate_input_current_from_firing_probabilities(
                        input_spikes, input_net, **frame(idx + 1)
                    )
                )
            else:
                if combined:
                    combined_spikes.append(tf.cast(input_spikes, self.compute_dtype))
                    combined_weights.append(
                        input_net["input_weight_values"] if optimized_master else
                        input_net["csr_weight_values_compute"] if projection_values is None
                        else projection_values[1][idx + 1]
                    )
                    combined_connections.append(input_net["fused_connectivity"])
                    extern_currents.append(None if direct_master else self.calculate_input_current_from_spikes(
                        input_spikes, input_net, vjp_only=True, **frame(idx + 1)
                    ))
                elif self._use_fused_current_accumulation:
                    rec_inputs = self.calculate_input_current_from_spikes(
                        input_spikes,
                        input_net,
                        initial_currents=rec_inputs,
                        **frame(idx + 1),
                    )
                else:
                    extern_currents.append(
                        self.calculate_input_current_from_spikes(
                            input_spikes, input_net, **frame(idx + 1)
                        )
                    )

        if direct_master:
            from ..custom_ops.master_projection import connected_project
            basis = _rollout_constant(self, "synaptic_basis_weights")
            rec_inputs = tf.cast(tf.add_n([
                connected_project(
                    combined_spikes[0], self.recurrent_master_layout.to_canonical(self.recurrent_weight_values),
                    self._master_recurrent_connectivity, basis,
                    _rollout_constant(self, "_recurrent_dampening"),
                ),
                *[
                    connected_project(
                        z, net["master_layout"].to_canonical(net["input_weight_values"]),
                        net["master_connectivity"], basis
                    )
                    for z, net in zip(combined_spikes[1:], self.inputs.values())
                ],
            ]), self.compute_dtype)
        elif combined and vjp_only:
            rec_inputs = tf.add_n([i_rec] + extern_currents)
        elif combined:
            rec_inputs = fused_combined_currents(
                combined_spikes, combined_weights, combined_connections,
                _rollout_constant(self, "synaptic_basis_weights") if projection_values is None
                else projection_values[0],
                [i_rec] + extern_currents,
                target_tile_size=self.combined_current_target_tile_size,
                cooperative_rows=self._use_cooperative_row_projection,
                fanout_rows=self._use_fanout_row_projection,
                gather_sources=self._use_target_gather_projection,
                **({"csr_master_weights": True} if optimized_master else {}),
                **({"adaptive_routing": True} if self._adaptive_routing else {}),
                **({"scalar_source": self._scalar_input_source}
                   if self._use_scalar_input_projection else {}),
            )
        elif extern_currents:
            rec_inputs = rec_inputs + tf.add_n(extern_currents)
        # Reshape i_rec_flat back to [batch_size, num_neurons]
        rec_inputs = tf.reshape(
            rec_inputs, [batch_size, self._n_neurons * self._n_syn_basis]
        )
        # Scale with the learning rate
        rec_inputs = rec_inputs * _rollout_constant(self, "_lr_scale")
        if recurrent_weight_carrier is not None:
            return rec_inputs, new_input_history, recurrent_weight_carrier
        return rec_inputs, new_input_history

    def _replay_input_history(self, inputs, states, noise_seed=None):
        history = []
        if self.dynamics_mode != "nest":
            return history
        for idx, net in enumerate(self.inputs.values()):
            start, stop = net["history_start"], net["history_stop"]
            if stop <= start:
                continue
            spikes = (
                self.sample_noise_spikes(tf.shape(inputs)[0], states[6], net, noise_seed=noise_seed)
                if net["input_type"] in ("poisson_spikes_internal", "noisy_current")
                else inputs[:, self.inputs_idx[idx]:self.inputs_idx[idx + 1]]
            )
            spikes = tf.concat(
                [tf.cast(spikes, self.compute_dtype),
                 tf.cast(states[7][:, start:stop], self.compute_dtype)], axis=1
            )
            history.append(spikes[:, :stop - start])
        return history

    def _call_impl(
        self,
        inputs,
        states,
        adjoint_replay=False,
        projection_context=None,
        noise_seed=None,
        recorded_currents=None,
        capture_currents=False,
        projection_values=None,
        recurrent_weight_carrier=None,
        capture_nest_record=False,
        recorded_nest_outputs=None,
    ):
        if (capture_nest_record or recorded_nest_outputs is not None) and (
            self.dynamics_mode != "nest" or not self._use_fused_state
            or not self._use_fused_state_history or not self._hard_reset
            or not self._use_combined_current_sweep
            or self.temporal_gradient_precision != "compute"
        ):
            raise ValueError("Recorded NEST steps require hard-forward compute-temporal fused state/history and joint projection.")
        if self._online_voltage_losses and not adjoint_replay:
            self.validate_state_precision(states)
            inputs = tf.cast(inputs, self.compute_dtype)
            # Keep selective voltage/ASC and the online accumulator in FP32.
            states = tuple(
                tf.cast(value, self.state_dtype if index in (1, 3) else self.compute_dtype)
                if value.dtype.is_floating else value
                for index, value in enumerate(states[:-1])
            ) + (tf.cast(states[-1], tf.float32),)
        if self.temporal_gradient_precision == "float32" and not adjoint_replay:
            inputs = tf.stop_gradient(inputs)
            states = tuple(tf.stop_gradient(value) for value in states)
        # A static batch keeps reshape shapes host constants; a device int64
        # shape forces a device-to-host copy every time step.
        batch_size = (
            int(inputs.shape[0])
            if inputs.shape[0] is not None
            else tf.cast(tf.shape(inputs)[0], dtype=tf.int64)
        )
        expected_states = 8 if self._input_history_size else 7
        expected_states += bool(self._online_voltage_losses)
        if len(states) != expected_states:
            raise ValueError(
                f"Expected {expected_states} states including external delay history, got {len(states)}"
            )
        if not adjoint_replay:
            self.validate_state_precision(states)
        z_buf, v, r, asc, psc_rise, psc, noise_step = states[:7]
        prev_z = z_buf[:, :self._n_neurons]
        if recorded_currents is None:
            primal_weight_carrier = (
                None if adjoint_replay else recurrent_weight_carrier
            )
            projected = self._project_step_currents(
                inputs,
                states,
                noise_seed,
                **({"vjp_only": True} if recorded_nest_outputs is not None else {}),
                **(
                    {}
                    if primal_weight_carrier is None
                    else {"recurrent_weight_carrier": primal_weight_carrier}
                ),
                **(
                    {}
                    if projection_values is None
                    else {"projection_values": projection_values}
                ),
            )
            if primal_weight_carrier is None:
                rec_inputs, new_input_history = projected
            else:
                rec_inputs, new_input_history, recurrent_weight_carrier = projected
        else:
            rec_inputs = tf.ensure_shape(
                tf.cast(recorded_currents, self.compute_dtype),
                [inputs.shape[0], self._n_neurons * self._n_syn_basis],
            )
            new_input_history = (
                [] if adjoint_replay else self._replay_input_history(inputs, states, noise_seed)
            )
        forward_currents = rec_inputs
        if self.temporal_gradient_precision == "float32" and not adjoint_replay:
            rec_inputs = tf.stop_gradient(rec_inputs)
        if adjoint_replay:
            reference = self._adjoint_currents(
                inputs,
                states,
                projection_context,
                noise_seed,
                vjp_only=True,
                recurrent_weight_carrier=recurrent_weight_carrier,
            )
            reference_currents, reference_history = reference[:2]
            if recurrent_weight_carrier is not None:
                recurrent_weight_carrier = reference[2]
            rec_inputs = _primal_with_vjp(
                tf.stop_gradient(tf.cast(rec_inputs, tf.float32)), reference_currents
            )
            new_input_history = reference_history

        if self.dynamics_mode == "nest" and self._use_fused_state:
            rollout_coefficients = (
                self._rollout_nest_coefficients
                if self._use_prepacked_nest_coefficients
                else None
            )
            if self._use_prepacked_nest_coefficients and rollout_coefficients is None:
                rollout_coefficients = self.prepare_rollout_nest_coefficients()
            coefficient_kwargs = {}
            if rollout_coefficients is not None:
                coefficient_kwargs = {
                    "packed_coefficients": rollout_coefficients[0],
                    "packed_kernel_coefficients": rollout_coefficients[1],
                }
                if len(rollout_coefficients) > 2:
                    coefficient_kwargs.update(
                        {
                            "packed_type_coefficients": rollout_coefficients[2],
                            "type_indices": rollout_coefficients[3],
                            "type_indexed_identity": rollout_coefficients[4],
                            "require_type_indexed_coefficients": rollout_coefficients[5],
                        }
                    )
            fused_result = fused_nest_state(
                v,
                r,
                asc,
                psc_rise,
                psc,
                rec_inputs,
                z_buf,
                syn_decay=self.syn_decay,
                psc_initial=self.psc_initial,
                asc_decay=self.asc_decay,
                asc_amps=self.asc_amps,
                decay=self.decay,
                current_factor=self.current_factor,
                asc_mean=self.asc_mean,
                asc_refractory_decay=self.asc_refractory_decay,
                psc_voltage=self.psc_voltage,
                rise_voltage=self.rise_voltage,
                t_ref_steps=_rollout_constant(self, "t_ref_steps"),
                dt=_rollout_constant(self, "_dt"),
                v_reset=self.v_reset,
                v_th=_rollout_constant(self, "v_th"),
                dampening=_rollout_constant(self, "_dampening_factor"),
                voltage_gradient_dampening=_rollout_constant(
                    self, "_voltage_gradient_dampening"
                ),
                hard_reset=self._hard_reset,
                hard_reset_gradient_mode=self.hard_reset_gradient_mode,
                detach_reset=self.detach_reset,
                detach_asc_reset=self.detach_asc_reset,
                pseudo_gauss=self._pseudo_gauss,
                gauss_std=_rollout_constant(self, "_gauss_std"),
                return_pre_reset_voltage=bool(self._online_voltage_losses) or capture_nest_record or recorded_nest_outputs is not None,
                use_fused_event_vjp=self.use_fused_nest_event_vjp,
                fuse_history=self._use_fused_state_history,
                hoist_type_indexed_guard=self._guarded_type_indexed_dispatch,
                **({"recorded_outputs": recorded_nest_outputs} if recorded_nest_outputs is not None else {}),
                **coefficient_kwargs,
            )
            new_z, new_v, new_r, new_asc, new_psc_rise, new_psc, new_z_buf = fused_result[:7]
            if self._online_voltage_losses:
                floor_voltage, floor_active = fused_result[7], r <= 0
        elif self.dynamics_mode == "nest":
            new_psc, new_psc_rise = self.update_psc(psc, psc_rise, rec_inputs)
            new_v, new_r, adaptation, active = active_update(
                straight_through_dampen(v, self._voltage_gradient_dampening),
                r,
                tf.reshape(asc, [batch_size, self._n_neurons, 2]),
                tf.reshape(
                    tf.cast(psc, v.dtype),
                    [batch_size, self._n_neurons, self._n_syn_basis],
                ),
                tf.reshape(
                    tf.cast(psc_rise, v.dtype),
                    [batch_size, self._n_neurons, self._n_syn_basis],
                ),
                decay=self.decay,
                current_factor=self.current_factor,
                asc_decay=self.asc_decay,
                asc_mean=self.asc_mean,
                psc_voltage=self.psc_voltage,
                rise_voltage=self.rise_voltage,
                reset_voltage=self.v_reset,
                hard_reset=self._hard_reset,
                hard_reset_gradient_mode=self.hard_reset_gradient_mode,
            )
            new_z = (
                spike_gauss(new_v - self.v_th, self._gauss_std, self._dampening_factor)
                if self._pseudo_gauss
                else spike_function(new_v - self.v_th, self._dampening_factor)
            )
            new_z = tf.where(active, new_z, tf.zeros_like(new_z))
            if self._online_voltage_losses:
                floor_voltage, floor_active = new_v, active
            new_v, new_r, adaptation = spike_reset(
                new_v,
                new_r,
                adaptation,
                new_z,
                reset_voltage=self.v_reset,
                refractory_steps=self.t_ref_steps,
                asc_amplitudes=self.asc_amps,
                asc_refractory_decay=self.asc_refractory_decay,
                hard_reset=self._hard_reset,
                detach_reset=self.detach_reset,
                detach_asc_reset=self.detach_asc_reset,
                hard_reset_gradient_mode=self.hard_reset_gradient_mode,
            )
            new_asc = tf.reshape(adaptation, [batch_size, self._n_neurons * 2])
            new_z = tf.cast(new_z, z_buf.dtype)
            new_z_buf = tf.concat([new_z, z_buf[:, : -self._n_neurons]], axis=1)
        elif self._use_fused_state:
            new_v, new_r, new_asc, new_psc_rise, new_psc = fused_dense_state(
                prev_z,
                v,
                r,
                asc,
                psc_rise,
                psc,
                rec_inputs,
                syn_decay=self.syn_decay,
                psc_initial=self.psc_initial,
                asc_decay=self.asc_decay,
                asc_amps=self.asc_amps,
                decay=self.decay,
                current_factor=self.current_factor,
                t_ref_steps=self.t_ref_steps,
                dt=self._dt,
                v_reset=self.v_reset,
                voltage_gradient_dampening=self._voltage_gradient_dampening,
                hard_reset=self._hard_reset,
                detach_reset=self.detach_reset,
                detach_asc_reset=self.detach_asc_reset,
            )
            new_z, new_z_buf = fused_spike_shift(
                new_v - self.v_th,
                new_r > 0,
                z_buf,
                self._dampening_factor,
                pseudo_gauss=self._pseudo_gauss,
                gauss_std=self._gauss_std,
            )
        else:
            new_v, new_r, new_asc, new_psc_rise, new_psc = self._dense_update_impl(
                batch_size, prev_z, v, r, asc, psc_rise, psc, rec_inputs
            )
            v_sc = new_v - self.v_th
            if self._pseudo_gauss:
                new_z = spike_gauss(v_sc, self._gauss_std, self._dampening_factor)
            else:
                new_z = spike_function(v_sc, self._dampening_factor)
            refractory_active = tf.greater(new_r, 0)
            new_z = tf.where(refractory_active, tf.zeros_like(new_z), new_z)
            new_z = tf.cast(new_z, z_buf.dtype)
            new_z_buf = tf.concat([new_z, z_buf[:, : -self._n_neurons]], axis=1)

        if adjoint_replay:
            new_psc_rise = quantized_fp32(new_psc_rise)
            new_psc = quantized_fp32(new_psc)
        if self._online_voltage_losses and self.dynamics_mode == "legacy":
            floor_voltage, floor_active = new_v, new_r <= 0
        if self._return_voltage_sequences:
            outputs = tf.concat([tf.cast(new_z, new_v.dtype), new_v], axis=-1)
        else:
            voltage_penalty = (
                fused_voltage_penalty_mean_step(new_v, self._voltage_penalty_mode)
                if self._use_native_voltage_penalty
                else voltage_penalty_mean_step(
                    new_v, self._n_neurons, self._voltage_penalty_mode
                )
            )
            outputs = (
                (new_z, voltage_penalty)
                if self.dynamics_mode == "nest" or self.state_precision == "selective" or self._online_voltage_losses
                else tf.concat(
                    [tf.cast(new_z, tf.float32), voltage_penalty[:, None]], axis=-1
                )
            )
        new_state = (
            new_z_buf,
            new_v,
            new_r,
            new_asc,
            new_psc_rise,
            new_psc,
            noise_step + 1,
        )
        if self._input_history_size:
            new_state = new_state + (tf.concat(new_input_history, axis=1),)
        if self._online_voltage_losses:
            penalties = tf.stack(
                [loss.step(floor_voltage, floor_active) for loss in self._online_voltage_losses],
                axis=-1,
            )
            new_state += (tf.cast(states[-1], tf.float32) + penalties,)
        if capture_nest_record:
            record = (
                tf.stop_gradient(fused_result[7]), tf.stop_gradient(asc),
            )
            if recurrent_weight_carrier is not None:
                return outputs, new_state, recurrent_weight_carrier, record
            return outputs, new_state, record
        if capture_currents:
            return outputs, new_state, tf.stop_gradient(forward_currents)
        if recurrent_weight_carrier is not None:
            return outputs, new_state, recurrent_weight_carrier
        return outputs, new_state

    @property
    def output_size(self):
        if (
            self.dynamics_mode == "nest" or self.state_precision == "selective" or self._online_voltage_losses
        ) and not self._return_voltage_sequences:
            return (tf.TensorShape([self._n_neurons]), tf.TensorShape([]))
        return (
            self._n_neurons * 2
            if self._return_voltage_sequences
            else self._n_neurons + 1
        )

    @property
    def state_size(self):
        state_size = (
            self._n_neurons * self.max_delay,  # z buffer
            self._n_neurons,  # v
            self._n_neurons,  # r
            self._n_neurons * 2,  # asc
            self._n_neurons * self._n_syn_basis,  # psc rise
            self._n_neurons * self._n_syn_basis,  # psc
            tf.TensorShape([]),  # noise timestep
        )
        if getattr(self, "_input_history_size", 0):
            state_size = state_size + (self._input_history_size,)
        if self._online_voltage_losses:
            state_size += (len(self._online_voltage_losses),)
        return state_size

    def zero_state(self, batch_size, dtype, with_names=False):
        selective = getattr(self, "state_precision", "compute") == "selective"
        if selective:
            dtype = self.compute_dtype
        z0_buf = tf.zeros((batch_size, self._n_neurons * self.max_delay), dtype)
        state_dtype = self.state_dtype if selective else dtype
        v0 = tf.zeros((batch_size, self._n_neurons), state_dtype)
        r0 = tf.zeros((batch_size, self._n_neurons), self._refractory_state_dtype)
        asc = tf.zeros((batch_size, self._n_neurons * 2), state_dtype)
        if getattr(self, "dynamics_mode", "legacy") == "nest":
            v0 = v0 + tf.cast(self.initial_voltage, state_dtype)
            asc = asc + tf.cast(self.initial_asc, state_dtype)
        psc_rise0 = tf.zeros((batch_size, self._n_neurons * self._n_syn_basis), dtype)
        psc0 = tf.zeros((batch_size, self._n_neurons * self._n_syn_basis), dtype)
        noise_step0 = tf.zeros((batch_size,), dtype=tf.int32)
        state = (z0_buf, v0, r0, asc, psc_rise0, psc0, noise_step0)
        state_names = (
            "z0_buf",
            "v0",
            "r0",
            "asc",
            "psc_rise0",
            "psc0",
            "noise_step0",
        )
        if getattr(self, "_input_history_size", 0):
            state = state + (tf.zeros((batch_size, self._input_history_size), dtype),)
            state_names = state_names + ("input_history0",)
        if getattr(self, "_online_voltage_losses", ()):
            state += (tf.zeros((batch_size, len(self._online_voltage_losses)), tf.float32),)
            state_names += ("online_voltage_penalty0",)
        if with_names:
            return state, state_names
        return state
