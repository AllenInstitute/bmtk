import numpy as np
import tensorflow as tf
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

from . import loss_utils
from .streaming import StreamingSpikeLoss
from ..host_sort import host_threads, stable_argsort, take, unique_inverse


_weight_regularization_scope = ContextVar("weight_regularization_scope", default=None)


@contextmanager
def weight_regularization_scope():
    """Share weight losses only within one training loss/gradient evaluation."""
    cache = {}
    token = _weight_regularization_scope.set(cache)
    try:
        yield
    finally:
        cache.clear()
        _weight_regularization_scope.reset(token)


GROUP_BY_PARTS = ("target", "source", "edge")


def _normalize_group_by(group_by):
    """``{"target": [...], "source": [...], "edge": [...]}`` with only known parts."""
    if group_by is None:
        return None
    if not isinstance(group_by, dict) or set(group_by) - set(GROUP_BY_PARTS):
        raise ValueError('group_by must map "target", "source" and/or "edge" to attribute lists.')
    result = {part: [str(column) for column in group_by.get(part, ())] for part in GROUP_BY_PARTS}
    if not any(result.values()):
        raise ValueError("group_by must name at least one attribute.")
    return result


def _codes(values):
    import pandas as pd

    code, unique = pd.factorize(np.asarray(values).astype(str))
    return code.astype(np.int64), len(unique)


def _edge_type_column_codes(adaptor, columns):
    """``(codes_by_type_id, radix)`` per edge-types column across the network's edge files."""
    tables = [pop.types_table.to_dataframe() for pop in adaptor._sonata_edge_pops]
    result = []
    for column in columns:
        values = {}
        for table in tables:
            if column not in table.columns:
                raise ValueError(f"Edge attribute {column!r} is not an edge-types column.")
            for type_id, value in table[column].items():
                if values.setdefault(int(type_id), str(value)) != str(value):
                    raise ValueError(f"Edge type {type_id} has conflicting {column!r} values.")
        type_ids = np.array(sorted(values), dtype=np.int64)
        codes, radix = _codes([values[t] for t in type_ids])
        lookup = np.full(int(type_ids.max()) + 1, -1, dtype=np.int64)
        lookup[type_ids] = codes
        result.append((lookup, radix))
    return result


def attribute_group_keys(adaptor, group_by, edges):
    """Integer connection-group key of each edge from node and edge-type attributes.

    ``edges`` maps master names to ``(targets, sources, edge_type_ids)`` (TF ids). Keys
    combine the codes of the target and source node attributes and edge-type columns
    named in ``group_by``; equal keys form one weight-distribution group.
    """
    node_columns = sorted(set(group_by["target"]) | set(group_by["source"]))
    node_codes = {column: _codes(values)
                  for column, values in adaptor.node_attribute_values(node_columns).items()}

    def combine(columns):
        table, radix = np.zeros(int(adaptor.n_nodes), dtype=np.int64), 1
        for column in columns:
            codes, size = node_codes[column]
            table = table * size + codes
            radix *= size
        return table, radix

    target_table, target_radix = combine(group_by["target"])
    source_table, source_radix = combine(group_by["source"])
    edge_columns = _edge_type_column_codes(adaptor, group_by["edge"]) if group_by["edge"] else []
    edge_radix = int(np.prod([size for _, size in edge_columns], dtype=np.int64))
    if float(target_radix) * source_radix * edge_radix >= 2.0**62:
        raise ValueError("Too many attribute combinations for weight-distribution group keys.")
    keys = {}
    for name, (targets, sources, edge_types) in edges.items():
        key = take(target_table, np.asarray(targets))
        key *= source_radix
        key += take(source_table, np.asarray(sources))
        for lookup, size in edge_columns:
            key *= size
            key += take(lookup, np.asarray(edge_types))
        keys[name] = key
    return keys


def _connection_type_ids(network, data_dir='', endpoints=None):
    """Per-synapse connection-type id, replicating other_v1_utils.connection_type_ids.

    A connection type is the (pre cell type, post cell type) pair. The returned array is
    aligned with ``network['synapses']['weights']`` ordering.
    """
    pop_names = loss_utils.get_pop_names(network, data_dir=data_dir)
    cell_types = np.array([loss_utils.pop_name_to_cell_type(p) for p in pop_names])
    _, pop_ids_cells = np.unique(cell_types, return_inverse=True)

    if endpoints is None:
        indices = np.asarray(network['synapses']['indices'])
        pre_cells = indices[:, 0]
        post_cells = indices[:, 1] % network['n_nodes']
    else:
        # (target, source) of each canonical edge, as the compact layout's network adaptor keeps them.
        pre_cells, post_cells = (np.asarray(ids, dtype=np.int64) for ids in endpoints)

    pop_ids_synapses = pop_ids_cells[pre_cells] * 1000 + pop_ids_cells[post_cells]
    _, connection_type_ids = unique_inverse(pop_ids_synapses)
    return connection_type_ids


def _build_group_order(group_ids, n_groups):
    """Stable bucket ordering by group id with CSR row_splits."""
    order = stable_argsort(group_ids)
    counts = np.bincount(group_ids, minlength=n_groups)
    row_splits = np.empty(n_groups + 1, dtype=np.int64)
    row_splits[0] = 0
    np.cumsum(counts, dtype=np.int64, out=row_splits[1:])
    return order.astype(np.int64, copy=False), row_splits


def _sort_initial_values_by_group(initial_values, order, row_splits):
    """Sort initial values independently inside each group segment."""
    out = np.empty(initial_values.shape[0], dtype=initial_values.dtype)

    def sort_group(g):
        start, end = row_splits[g], row_splits[g + 1]
        out[start:end] = np.sort(initial_values[order[start:end]])

    with ThreadPoolExecutor(host_threads()) as pool:
        list(pool.map(sort_group, range(row_splits.shape[0] - 1)))
    return out


class _CheckpointCompatibleGroupOrder(tf.Module):
    """GPU-resident unsigned indices with the original signed checkpoint value."""

    def __init__(self, values, layout=None):
        super().__init__(name="emd_group_order")
        self._value = self._no_dependency(tf.Variable(
            values, dtype=tf.uint32, trainable=False, name="emd_group_order",
        ))
        # CSR-ordered masters: entries are the live rows of the canonical group sequence
        # (canonical rows ascending within each group, as canonical-order models store).
        # Checkpoints map rows elementwise and keep that sequence, which fixes the EMD
        # tie-break to canonical edge order in both layouts.
        self._layout = self._no_dependency(layout)

    @property
    def dtype(self):
        return self._value.dtype

    @property
    def shape(self):
        return self._value.shape

    @property
    def device(self):
        return self._value.device

    @property
    def trainable(self):
        return False

    def read_value(self):
        return self._value.read_value()

    def numpy(self):
        return self._value.numpy()

    def __array__(self, dtype=None, copy=None):
        values = np.asarray(self.numpy(), dtype=dtype)
        return values.copy() if copy else values

    def assign(self, value, **kwargs):
        return self._value.assign(value, **kwargs)

    def _remap(self, value, mapping):
        if not tf.executing_eagerly():
            raise NotImplementedError(
                "Save or restore CSR-ordered EMD group orders eagerly (host conversion)."
            )
        rows = np.asarray(mapping)[np.asarray(value.numpy(), dtype=np.int64)]
        with tf.device("/CPU:0"):
            return tf.constant(rows.astype(np.uint32))

    def _serialize_to_tensors(self):
        value = self.read_value()
        if self._layout is not None:
            value = self._remap(value, self._layout.csr_to_canonical)
        return {"VARIABLE_VALUE": tf.bitcast(value, tf.int32)}

    def _restore_from_tensors(self, restored_tensors):
        value = tf.bitcast(restored_tensors["VARIABLE_VALUE"], tf.uint32)
        if self._layout is not None:
            value = self._remap(value, self._layout.canonical_to_csr)
        return self.assign(value)


def _group_order_to_tensor(value, dtype=None, name=None, as_ref=False):
    if as_ref:
        raise ValueError("Group-order conversion does not expose a mutable tensor reference.")
    return tf.convert_to_tensor(value.read_value(), dtype=dtype, name=name)


tf.register_tensor_conversion_function(_CheckpointCompatibleGroupOrder, _group_order_to_tensor)


@tf.function(jit_compile=True)
def _emd_group_keys(value_order, group_starts):
    boundaries = tf.scatter_nd(
        group_starts[1:, None],
        tf.ones_like(group_starts[1:]),
        tf.shape(value_order),
    )
    groups = tf.cumsum(boundaries)
    return -tf.gather(groups, value_order), groups


def _grouped_emd_custom_gradient(
    values, group_order, sorted_initial_values, group_slices, sensitivity_denominators,
    sort_strategy="per_group",
):
    """Mean per-group Wasserstein-1 distance with a stable canonical scatter VJP.

    Adapted from Javier's ``v1_model_utils/loss_functions.py`` ``_grouped_emd``
    at commit 2c52ec10; credited to Javier.
    """
    # Reshape compact unsigned storage before casting: integer element operations
    # on int32 indices otherwise move the edge-sized permutation through the host.
    compact_indices = (
        group_order.dtype != tf.int64
        and group_order.shape[0] is not None
        and group_order.shape[0] <= np.iinfo(np.int32).max
    )
    index_dtype = tf.int32 if compact_indices else tf.int64
    group_indices = tf.cast(tf.reshape(group_order, [-1, 1]), index_dtype)
    if sort_strategy == "batched" and (
        values.shape[0] is None or values.shape[0] > np.iinfo(np.int32).max
    ):
        raise ValueError("Batched EMD requires a static edge count below 2**31.")

    @tf.custom_gradient
    def emd(x):
        grouped_x = tf.reshape(tf.gather(x, group_indices), [-1])
        group_losses = []
        if sort_strategy == "batched":
            size = int(x.shape[0])
            value_order = tf.math.top_k(-grouped_x, k=size, sorted=True).indices
            keys, groups = _emd_group_keys(
                value_order, tf.constant([start for start, _ in group_slices], tf.int32)
            )
            group_order = tf.math.top_k(keys, k=size, sorted=True).indices
            positions = tf.gather(tf.cast(value_order, tf.int64), group_order)
            deviation = tf.gather(grouped_x, positions) - sorted_initial_values
            denominators = tf.gather(
                tf.constant(sensitivity_denominators, dtype=x.dtype), groups
            )
            derivative = tf.sign(deviation) / denominators
            distances = tf.abs(deviation)
            group_losses = [
                tf.reduce_mean(distances[start:end]) for start, end in group_slices
            ]
        else:
            positions, sensitivities = [], []
            for start, end in group_slices:
                x_i = grouped_x[start:end]
                order = tf.math.top_k(-x_i, k=end - start, sorted=True).indices
                deviation = tf.gather(x_i, order) - sorted_initial_values[start:end]
                group_losses.append(tf.reduce_mean(tf.abs(deviation)))
                positions.append(tf.cast(order, tf.int64) + start)
                denominator = tf.constant(
                    sensitivity_denominators[len(sensitivities)], dtype=x.dtype
                )
                sensitivities.append(tf.sign(deviation) / denominator)
            positions = tf.concat(positions, axis=0)
            derivative = tf.concat(sensitivities, axis=0)
        loss = tf.reduce_mean(tf.stack(group_losses))
        targets = tf.gather(group_indices, positions)

        def grad(upstream):
            return tf.scatter_nd(
                targets,
                derivative * tf.cast(upstream, derivative.dtype),
                tf.shape(x, out_type=index_dtype),
            )

        return loss, grad

    return emd(values)


class EMDWeightRegularization(StreamingSpikeLoss):
    """Earth Mover's Distance (Wasserstein-1) regularizer on the recurrent weights.

    Penalizes the per-connection-type EMD between the current and initial recurrent
    synaptic weight distributions, averaged over all connection types. Because the
    initial distribution is captured at construction, the loss is exactly 0 at init.
    Ported from V1_GLIF_model loss_functions.EarthMoversDistanceRegularizer.
    """

    streaming_plan_kinds = ()  # reads recurrent weights, never spikes

    _deduplicate_within_graph = False
    supports_neuron_partition = True

    def __init__(
        self,
        rnn,
        cost=10.0,
        data_dir='',
        dtype=None,
        deduplicate_within_graph=False,
        sort_strategy="per_group",
        group_by=None,
        **kwargs
    ):
        for option in ("use_grouped_custom_gradient", "use_javier_grouped_emd"):
            if option in kwargs:
                raise TypeError(f"{option} was removed; grouped EMD is automatic.")
        if sort_strategy not in ("per_group", "batched"):
            raise ValueError('sort_strategy must be "per_group" or "batched".')
        self.sort_strategy = sort_strategy
        self._group_by = _normalize_group_by(group_by)
        self._rnn = rnn
        self._network = rnn.recurrent_network
        # The trainable recurrent weights (kept in the master/fp32 dtype under mixed precision).
        self._weights = rnn.cell.recurrent_weight_values
        self._dtype = dtype or self._weights.dtype
        self._cost = tf.constant(cost, dtype=self._dtype)
        self._deduplicate_within_graph = bool(deduplicate_within_graph)
        self._partitioned = None
        partition = getattr(rnn, "neuron_partition", None)
        if partition is not None:
            self._partitioned = self._partitioned_emd(rnn, partition, data_dir)
            self._n_groups = self._partitioned.n_groups
            self.num_unique = tf.constant(self._n_groups, dtype=tf.int32)
            return

        # Capture the initial weights directly from the cell variable. These are already in the
        # normalized (weights / voltage_scale) space the reference EMD uses, and guarantee the
        # loss is 0 at init regardless of any weight/lr scaling applied in the cell.
        if getattr(rnn.cell, "_compact_training", False):
            from ..compact_training import host_values

            initial_value_np = host_values(self._weights)
        else:
            initial_value_np = self._weights.numpy().astype(np.float32).copy()

        if self._group_by is None:
            arguments = {}
            if "synapses" not in self._network and getattr(rnn, "_recurrent_networks", None):
                # The compact layout drops the cached edge arrays once the cell is built.
                from .grouped_rate_cdf import recurrent_network_adaptor

                adaptor = recurrent_network_adaptor(rnn)
                arguments["endpoints"] = (adaptor._target_tf_ids, adaptor._source_tf_ids)
            group_ids = _connection_type_ids(
                self._network, data_dir=data_dir, **arguments
            ).astype(np.int64, copy=False)
        else:
            from .grouped_rate_cdf import recurrent_network_adaptor

            adaptor = recurrent_network_adaptor(rnn)
            keys = attribute_group_keys(adaptor, self._group_by, {"<recurrent>": (
                adaptor._target_tf_ids, adaptor._source_tf_ids, adaptor._edge_type_ids,
            )})["<recurrent>"]
            group_ids = unique_inverse(np.asarray(keys).reshape(-1))[1].astype(np.int64, copy=False)
        layout = None
        if getattr(rnn.cell, "_csr_master_weights", False):
            layout = rnn.cell.recurrent_master_layout
        n_groups = int(np.max(group_ids) + 1) if group_ids.size else 0

        # Presort the initial values per group so the call only needs to sort the current weights.
        if group_ids.size == 0:
            order_np = np.empty((0,), dtype=np.int64)
            row_splits_np = np.zeros((1,), dtype=np.int64)
            sorted_initial_np = np.empty((0,), dtype=np.float32)
        else:
            # Group in canonical edge order, then address live rows: the grouped
            # sequence (and so the EMD tie-break among equal weights) is layout-free.
            order_np, row_splits_np = _build_group_order(group_ids, n_groups)
            if layout is not None:
                order_np = take(np.asarray(layout.canonical_to_csr), order_np).astype(np.int64, copy=False)
            sorted_initial_np = _sort_initial_values_by_group(
                initial_value_np, order_np, row_splits_np
            )

        self._n_groups = n_groups
        self.num_unique = tf.constant(n_groups, dtype=tf.int32)
        self._compact = bool(getattr(rnn.cell, "_compact_training", False))
        if self._compact:
            self._init_compact(order_np, row_splits_np, sorted_initial_np, layout)
            return
        self._group_order = (
            _CheckpointCompatibleGroupOrder(order_np, layout)
            if order_np.size <= np.iinfo(np.int32).max else tf.Variable(
                order_np, dtype=tf.int64, trainable=False, name="emd_group_order",
            )
        )
        self._sorted_initial_values = tf.Variable(
            sorted_initial_np,
            dtype=self._dtype,
            trainable=False,
            name="emd_sorted_initial_values",
        )
        self._group_slices = tuple(
            (int(row_splits_np[i]), int(row_splits_np[i + 1]))
            for i in range(n_groups)
        )
        self._group_sensitivity_denominators = tuple(
            int((end - start) * n_groups)
            for start, end in self._group_slices
        )

    def _init_compact(self, live_rows, row_splits, sorted_initial, layout):
        """Host tables of the compact layout's memory-bounded EMD.

        The grouped live rows and the per-group sorted initial values stay in host memory; each
        group is gathered, sorted and (for the gradient) scatter-added on the device in turn, so
        device memory holds one group's temporaries instead of several edge-sized arrays. The
        value and the per-edge derivative equal the default ``per_group`` EMD; the gradient is
        written in place into the direct recorded adjoint's weight-gradient variable
        (:meth:`compact_weight_gradient`), so the loss itself is not differentiated by the tape.
        """
        if self.sort_strategy != "per_group":
            raise ValueError('The compact training layout supports sort_strategy="per_group".')
        with tf.device("/CPU:0"):
            self._group_order = tf.Variable(
                np.asarray(live_rows, np.int64), trainable=False, name="emd_live_rows")
            self._host_sorted_initial = tf.Variable(
                np.asarray(sorted_initial, np.float32), trainable=False, name="emd_sorted_initial_values")
            self._host_splits = tf.constant(np.asarray(row_splits, np.int64))
        self._group_order._layout = layout
        sizes = np.diff(np.asarray(row_splits, np.int64))
        self._group_denominators = tf.constant(
            (sizes * max(self._n_groups, 1)).astype(np.float32))
        self._n_edges = int(self._weights.shape[0])
        self._compact_registered = False

    def _compact_groups(self, body, initial):
        """``tf.while_loop`` of ``body(group, rows, sorted_x, order, deviation, *state)`` over groups."""
        from ..custom_ops.compact_inference_ops import resource_gather

        splits, n_groups = self._host_splits, self._n_groups

        def step(group, *state):
            with tf.device("/CPU:0"):
                start, stop = splits[group], splits[group + 1]
                rows = self._group_order[start:stop]
                initial_values = self._host_sorted_initial[start:stop]
            x = resource_gather(self._weights, rows, self._n_edges)
            order = tf.math.top_k(-x, k=tf.cast(stop - start, tf.int32), sorted=True).indices
            deviation = tf.gather(x, order) - initial_values
            return (group + 1,) + tuple(body(group, rows, order, deviation, *state))

        return tf.while_loop(
            lambda group, *_: group < n_groups, step, (tf.constant(0, tf.int64),) + tuple(initial),
            parallel_iterations=1,
        )[1:]

    def _compact_value(self):
        if self._n_groups == 0:
            return tf.constant(0.0, self._dtype)
        total, = self._compact_groups(
            lambda group, rows, order, deviation, total: (total + tf.reduce_mean(tf.abs(deviation)),),
            (tf.constant(0.0, tf.float32),),
        )
        return tf.cast(tf.stop_gradient(total / self._n_groups), self._dtype) * self._cost

    def compact_add_gradient(self, gradient):
        """Add ``d(cost * EMD) / d(weights)`` into the FP32 ``gradient`` variable in place."""
        from ..compact_training import scatter_add

        if self._n_groups == 0:
            return None
        cost = tf.cast(self._cost, tf.float32)

        def body(group, rows, order, deviation, marker):
            derivative = tf.sign(deviation) * (cost / self._group_denominators[group])
            done = scatter_add(gradient, tf.gather(rows, order), derivative, self._n_edges)
            with tf.control_dependencies([done]):
                return (marker + 1,)

        return self._compact_groups(body, (tf.constant(0, tf.int64),))[0]

    def compact_weight_gradient(self):
        """``(variable, add)`` in-place gradient addend on the compact layout, else ``None``."""
        if not getattr(self, "_compact", False):
            return None
        return self._weights, self.compact_add_gradient

    def register_compact_gradient(self, runner):
        """Check that the direct recorded adjoint ``runner`` can add this loss's gradient in place.

        The training engine passes the addend to each runner call (or computes it alone) whose
        objective includes this loss.
        """
        addend = self.compact_weight_gradient()
        if addend is None:
            return False
        runner.check_weight_gradients((addend,))
        self._compact_registered = True
        return True

    def _partitioned_emd(self, rnn, partition, data_dir):
        """The exact grouped EMD over the rank-split recurrent masters (see neuron_partition)."""
        from ..neuron_partition import PARTITION_INPUT, PartitionedGroupedEMD

        if self._group_by is None:
            # Connection type of each edge exactly as _connection_type_ids: (target, source) cell types.
            pop_names = loss_utils.get_pop_names(self._network, data_dir=data_dir)
            cell_types = np.array([loss_utils.pop_name_to_cell_type(p) for p in pop_names])
            _, pop_ids = np.unique(cell_types, return_inverse=True)
        else:
            from .grouped_rate_cdf import recurrent_network_adaptor

            adaptor = recurrent_network_adaptor(rnn)
            attribute_keys = attribute_group_keys(adaptor, self._group_by, {
                name: (*partition.endpoints[name], adaptor._partition_edge_types[name])
                for name in ("<recurrent>", PARTITION_INPUT)
            })
        cell = rnn.cell
        masters, keys = {}, {}
        for name in ("<recurrent>", PARTITION_INPUT):
            if name == "<recurrent>":
                variable = cell.recurrent_weight_values
                layout = getattr(cell, "recurrent_master_layout", None)
            else:
                variable = cell.inputs[name]["input_weight_values"]
                layout = cell.inputs[name].get("master_layout")
            if not getattr(cell, "_csr_master_weights", False):
                layout = None
            target, source = partition.endpoints[name]
            masters[name] = (variable, layout)
            keys[name] = (pop_ids[target].astype(np.int64) * 1000 + pop_ids[source]
                          if self._group_by is None else attribute_keys[name])
        return PartitionedGroupedEMD(partition, masters, keys, dtype=self._dtype)

    @staticmethod
    def module():
        return "EMDWeightRegularization"

    def canonical_group_order(self):
        """Host int64 canonical edge rows in grouped order, identical in both layouts.

        ``_group_order`` already addresses the live weight rows (CSR-ordered masters
        included); do not map it again with ``cell.weight_loss_indices``.
        """
        rows = np.asarray(self._group_order.numpy(), dtype=np.int64)
        layout = getattr(self._group_order, "_layout", None)
        if layout is None:
            return rows
        return np.asarray(layout.csr_to_canonical, dtype=np.int64)[rows]

    @tf.function(jit_compile=False)  # jit_compile=True uses a lot of memory.
    def _compute(self, x):
        if x.dtype != self._dtype:
            x = tf.cast(x, self._dtype)
        if len(x.shape) > 1 and x.shape[1] == 1:
            x = tf.squeeze(x, axis=1)

        if self._n_groups == 0:
            return tf.reduce_sum(x) * tf.cast(0.0, self._dtype)

        reg_loss = _grouped_emd_custom_gradient(
            x,
            tf.convert_to_tensor(self._group_order),
            tf.convert_to_tensor(self._sorted_initial_values),
            self._group_slices,
            self._group_sensitivity_denominators,
            self.sort_strategy,
        )
        return reg_loss * self._cost

    def __call__(self, **kwargs):
        # Weight regularizer: independent of activity (spikes/voltages). Reads the current
        # trainable recurrent weights so gradients flow back to them.
        if self._partitioned is not None:
            return self._partitioned() * self._cost
        if getattr(self, "_compact", False):
            if not self._compact_registered:
                raise RuntimeError(
                    "EMDWeightRegularization on the compact layout differentiates through the direct "
                    "recorded adjoint; train with the direct route (it registers the gradient).")
            return self._compact_value()
        scope = _weight_regularization_scope.get()
        if self._deduplicate_within_graph and scope is not None and tf.inside_function():
            graph = tf.compat.v1.get_default_graph()
            cache_key = (self, graph)
            cached = scope.get(cache_key)
            if cached is None:
                cached = self._compute(tf.convert_to_tensor(self._weights))
                scope[cache_key] = cached
            return cached
        return self._compute(tf.convert_to_tensor(self._weights))
