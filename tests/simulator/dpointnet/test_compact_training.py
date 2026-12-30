import numpy as np
import pytest
import tensorflow as tf

from bmtk.simulator.dpointnet.custom_ops import compact_inference_ops as ops


pytestmark = pytest.mark.skipif(not ops.resource_training_available(), reason=ops.status())


def _layout(rng, neurons=7, steps=3, types=3, edges=90, empty_rows=(0, 5), rows=None):
    rows = neurons * steps if rows is None else rows
    row_of_edge = rng.integers(0, rows, edges)
    row_of_edge = row_of_edge[~np.isin(row_of_edge, empty_rows)]
    row_of_edge.sort(kind="stable")
    row_ptr = np.zeros(rows + 1, np.int64)
    np.cumsum(np.bincount(row_of_edge, minlength=rows), out=row_ptr[1:])
    target = rng.integers(0, neurons, len(row_of_edge))
    kind = rng.integers(0, types, len(row_of_edge))
    packed = (target * types + kind).astype(np.uint32)
    return row_ptr, packed, row_of_edge, target, kind


def _oracle(spikes, row_of_edge, target, kind, weights, basis, grad, scale, accumulator, neurons):
    batch = spikes.shape[0]
    grad = grad.astype(np.float64).reshape(batch, neurons, -1)
    projected = np.einsum("btr,kr->btk", grad, basis.astype(np.float64))
    value = projected[:, target, kind]
    credit = np.zeros(spikes.shape, np.float64)
    for b in range(batch):
        np.add.at(credit[b], row_of_edge, weights.astype(np.float64) * value[b])
    source = spikes[:, row_of_edge].astype(np.float64)
    delta = np.sum(np.where(source > 0, source * value, 0.0), axis=0)
    return scale * credit, accumulator.astype(np.float64) + delta


def _case(rng, batch, dtype, neurons=7, steps=3, types=3, bases=4, rows=None):
    """``rows`` defaults to recurrent rows; named inputs have ``n_inputs * history`` rows."""
    row_ptr, packed, row_of_edge, target, kind = _layout(rng, neurons, steps, types, rows=rows)
    rows = neurons * steps if rows is None else rows
    spikes = (rng.random((batch, rows)) < 0.35).astype(np.float32)
    spikes[:, 3] = 0.0
    weights = rng.normal(size=len(packed)).astype(np.float32)
    basis = rng.normal(size=(types, bases)).astype(np.float32)
    grad = rng.normal(size=(batch * neurons, bases)).astype(np.float32)
    accumulator = rng.normal(size=len(packed)).astype(np.float32)
    np_dtype = tf.as_dtype(dtype).as_numpy_dtype
    spikes, basis, grad = spikes.astype(np_dtype), basis.astype(np_dtype), grad.astype(np_dtype)
    return dict(spikes=spikes, row_ptr=row_ptr, packed=packed, row_of_edge=row_of_edge, target=target,
                kind=kind, weights=weights, basis=basis, grad=grad, accumulator=accumulator,
                neurons=neurons, rows=rows)


def _run(case, scale, device):
    with tf.device(device):
        spike_grad, accumulated = ops.training_reverse(
            tf.constant(case["spikes"]), tf.constant(case["row_ptr"]), tf.constant(case["packed"]),
            tf.constant(case["weights"]), tf.constant(case["basis"]), tf.constant(case["grad"]),
            tf.constant(scale, case["spikes"].dtype), tf.constant(case["accumulator"]), case["neurons"],
        )
    return spike_grad.numpy().astype(np.float64), accumulated.numpy().astype(np.float64)


def _devices():
    return ["/CPU:0"] + (["/GPU:0"] if tf.config.list_logical_devices("GPU") else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("batch", [1, 3, 9, 16, 33])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_reverse_matches_fp64_oracle(device, batch, scale):
    case = _case(np.random.default_rng(batch), batch, tf.float32)
    expected_credit, expected_weights = _oracle(
        case["spikes"], case["row_of_edge"], case["target"], case["kind"], case["weights"], case["basis"],
        case["grad"], scale, case["accumulator"], case["neurons"])
    credit, weights = _run(case, scale, device)
    np.testing.assert_allclose(credit, expected_credit, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(weights, expected_weights, rtol=2e-5, atol=2e-5)
    # Empty rows get zero credit; silent rows keep their accumulator bit for bit.
    assert np.all(credit[:, [0, 5]] == 0)
    silent = ~np.any(case["spikes"][:, case["row_of_edge"]] > 0, axis=0)
    assert silent.any()
    np.testing.assert_array_equal(weights[silent], case["accumulator"][silent])


@pytest.mark.parametrize("device", _devices())
def test_reverse_half_spikes_match_fp64_oracle(device):
    case = _case(np.random.default_rng(11), 2, tf.float16)
    expected_credit, expected_weights = _oracle(
        case["spikes"], case["row_of_edge"], case["target"], case["kind"], case["weights"], case["basis"],
        case["grad"], 1.0, case["accumulator"], case["neurons"])
    credit, weights = _run(case, 1.0, device)
    np.testing.assert_allclose(credit, expected_credit, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(weights, expected_weights, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_reverse_is_the_adjoint_of_the_compact_forward(device):
    """<G, forward(s, w)> = <reverse_s(G), s> and its weight derivative is the accumulator change."""
    case = _case(np.random.default_rng(5), 2, tf.float32)
    with tf.device(device):
        currents = ops.training_currents(
            tf.constant(case["spikes"]), tf.constant(case["row_ptr"]), tf.constant(case["packed"]),
            tf.constant(case["weights"]), tf.constant(case["basis"]), case["neurons"]).numpy()
    credit, weights = _run(case, 1.0, device)
    pairing = np.sum(currents.astype(np.float64) * case["grad"])
    np.testing.assert_allclose(np.sum(credit * case["spikes"]), pairing, rtol=1e-5)
    np.testing.assert_allclose(np.sum((weights - case["accumulator"]) * case["weights"]), pairing, rtol=1e-5)


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_gpu_reverse_accumulates_in_place_across_steps():
    case = _case(np.random.default_rng(3), 4, tf.float32)
    with tf.device("/GPU:0"):
        constants = [tf.constant(case[key]) for key in ("row_ptr", "packed", "weights", "basis")]

        @tf.function
        def two_steps(spikes, grad, accumulator):
            for _ in range(2):
                _, accumulator = ops.training_reverse(
                    spikes, *constants[:3], constants[3], grad, tf.constant(1.0), accumulator, case["neurons"])
            return accumulator

        result = two_steps(tf.constant(case["spikes"]), tf.constant(case["grad"]),
                           tf.constant(case["accumulator"])).numpy().astype(np.float64)
    _, once = _oracle(case["spikes"], case["row_of_edge"], case["target"], case["kind"], case["weights"],
                      case["basis"], case["grad"], 1.0, case["accumulator"], case["neurons"])
    np.testing.assert_allclose(result, 2 * once - case["accumulator"], rtol=2e-5, atol=2e-5)


def _forward_oracle(case):
    batch = case["spikes"].shape[0]
    out = np.zeros((batch, case["neurons"], case["basis"].shape[1]))
    for b in range(batch):
        contribution = (case["spikes"][b, case["row_of_edge"]].astype(np.float64) * case["weights"])[:, None] \
            * case["basis"][case["kind"]].astype(np.float64)
        np.add.at(out[b], case["target"], contribution)
    return out.reshape(batch * case["neurons"], -1)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("batch", [1, 3, 8, 9, 16, 32, 33])
@pytest.mark.parametrize("rows", [None, 23])
def test_resource_ops_match_tensor_ops_and_oracle(device, batch, rows):
    from bmtk.simulator.dpointnet import compact_training

    case = _case(np.random.default_rng(20 + batch), batch, tf.float32, rows=rows)
    connectivity = {"row_ptr": tf.constant(case["row_ptr"]), "targets": tf.constant(case["packed"]),
                    "n_post": case["neurons"], "n_edges": len(case["packed"])}
    expected_credit, expected_weights = _oracle(
        case["spikes"], case["row_of_edge"], case["target"], case["kind"], case["weights"], case["basis"],
        case["grad"], 0.5, case["accumulator"], case["neurons"])
    with tf.device(device):
        weights = tf.Variable(case["weights"])
        gradient = compact_training.new_gradient_variable("g")
        compact_training.zero(gradient, len(case["packed"]))
        assert np.all(gradient.numpy() == 0) and gradient.numpy().shape == (len(case["packed"]),)
        rows = np.arange(len(case["packed"]))
        compact_training.scatter_add(gradient, rows, case["accumulator"], len(case["packed"]))
        currents = compact_training.currents(tf.constant(case["spikes"]), connectivity, weights, case["basis"])
        credit = compact_training.reverse(tf.constant(case["spikes"]), tf.constant(case["grad"]), connectivity,
                                          weights, case["basis"], tf.constant(0.5), gradient)
        credit_only = compact_training.reverse(tf.constant(case["spikes"]), tf.constant(case["grad"]),
                                               connectivity, weights, case["basis"], tf.constant(0.5))
    np.testing.assert_allclose(currents.numpy(), _forward_oracle(case), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(credit.numpy(), expected_credit, rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(credit_only.numpy(), credit.numpy())
    np.testing.assert_allclose(gradient.numpy(), expected_weights, rtol=2e-5, atol=2e-5)
    silent = ~np.any(case["spikes"][:, case["row_of_edge"]] > 0, axis=0)
    np.testing.assert_array_equal(gradient.numpy()[silent], case["accumulator"][silent])
    np.testing.assert_array_equal(weights.numpy(), case["weights"])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("batch", [1, 3, 17])
def test_long_spiking_rows_match_oracle(device, batch):
    """Rows of thousands of edges (a background input's fan-out) are split into queued chunks
    on the GPU; currents, credit and weight gradients still equal the FP64 oracle."""
    from bmtk.simulator.dpointnet import compact_training

    rng = np.random.default_rng(31)
    neurons, types, bases, rows = 300, 3, 4, 6
    lengths = np.array([0, 4500, 1024, 1025, 2049, 17])
    row_of_edge = np.repeat(np.arange(rows), lengths)
    row_ptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    target = rng.integers(0, neurons, len(row_of_edge))
    kind = rng.integers(0, types, len(row_of_edge))
    case = dict(spikes=(rng.random((batch, rows)) < 0.8).astype(np.float32), row_of_edge=row_of_edge,
                target=target, kind=kind, weights=rng.normal(size=len(row_of_edge)).astype(np.float32),
                basis=rng.normal(size=(types, bases)).astype(np.float32), neurons=neurons)
    case["spikes"][:, 1:5] = 1.0
    grad = rng.normal(size=(batch * neurons, bases)).astype(np.float32)
    connectivity = {"row_ptr": tf.constant(row_ptr), "targets": tf.constant((target * types + kind).astype(np.uint32)),
                    "n_post": neurons, "n_edges": len(row_of_edge)}
    with tf.device(device):
        weights = tf.Variable(case["weights"])
        gradient = compact_training.new_gradient_variable("g")
        compact_training.zero(gradient, len(row_of_edge))
        currents = compact_training.currents(tf.constant(case["spikes"]), connectivity, weights, case["basis"])
        credit = compact_training.reverse(tf.constant(case["spikes"]), tf.constant(grad), connectivity, weights,
                                          case["basis"], tf.constant(1.0), gradient)
    np.testing.assert_allclose(currents.numpy(), _forward_oracle(case), rtol=2e-5, atol=2e-4)
    expected_credit, expected_weights = _oracle(case["spikes"], row_of_edge, target, kind, case["weights"],
                                                case["basis"], grad, 1.0, np.zeros(len(row_of_edge), np.float32),
                                                neurons)
    np.testing.assert_allclose(credit.numpy(), expected_credit, rtol=2e-5, atol=2e-4)
    np.testing.assert_allclose(gradient.numpy(), expected_weights, rtol=2e-5, atol=2e-4)


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_gpu_long_row_queue_stays_bounded_for_overlapping_rows():
    """Directly supplied rows that overlap can reserve more chunks than the queue holds: the
    partly fitting and the fully rejected rows are still walked completely, and only once."""
    from bmtk.simulator.dpointnet import compact_training

    rng = np.random.default_rng(5)
    neurons, types, edges = 50, 2, 2049
    row_ptr = np.array([0, 1025, 0, 2049, 0, 2049], np.int64)  # capacity 2; rows 1 and 3 are skipped
    target, kind = rng.integers(0, neurons, edges), rng.integers(0, types, edges)
    weights = rng.normal(size=edges).astype(np.float32)
    basis = rng.normal(size=(types, 3)).astype(np.float32)
    connectivity = {"row_ptr": tf.constant(row_ptr), "targets": tf.constant((target * types + kind).astype(np.uint32)),
                    "n_post": neurons, "n_edges": edges}
    expected = np.zeros((neurons, 3))
    for start, stop in ((0, 1025), (0, 2049), (0, 2049)):
        np.add.at(expected, target[start:stop], weights[start:stop, None].astype(np.float64) * basis[kind[start:stop]])
    with tf.device("/GPU:0"):
        variable = tf.Variable(weights)
        for _ in range(5):
            currents = compact_training.currents(tf.ones([1, 5]), connectivity, variable, basis)
            np.testing.assert_allclose(currents.numpy(), expected, rtol=2e-5, atol=2e-4)


def test_resource_scatter_add_accumulates_repeated_rows():
    from bmtk.simulator.dpointnet import compact_training

    for device in _devices():
        with tf.device(device):
            gradient = compact_training.new_gradient_variable("g")
            compact_training.zero(gradient, 4)
            compact_training.scatter_add(gradient, [1, 1, 3], [0.5, 0.25, -1.0], 4)
        np.testing.assert_array_equal(gradient.numpy(), [0.0, 0.75, 0.0, -1.0])


def test_compact_currents_report_plain_tf_variables_to_the_tape():
    """``tf.Variable.value`` is a method: the tape must see the variable, not a bound method."""
    from bmtk.simulator.dpointnet import compact_training

    case = _case(np.random.default_rng(3), 2, tf.float32)
    connectivity = {"row_ptr": tf.constant(case["row_ptr"]), "targets": tf.constant(case["packed"]),
                    "n_post": case["neurons"], "n_edges": len(case["packed"])}
    with tf.device("/CPU:0"):
        weights = tf.Variable(case["weights"])
        with tf.GradientTape() as tape:
            compact_training.currents(tf.constant(case["spikes"]), connectivity, weights, case["basis"])
    assert [variable.ref() for variable in tape.watched_variables()] == [weights.ref()]
    assert compact_training._storage(weights) is weights


@pytest.mark.parametrize("row_ptr", [[-1, 1], [0, 2], [1, 1], [0, 1, 0, 1]])
def test_cpu_resource_ops_reject_invalid_row_offsets(row_ptr):
    """Malformed offsets fail instead of reading or writing outside the edge buffers."""
    from bmtk.simulator.dpointnet import compact_training

    row_ptr = np.asarray(row_ptr, np.int64)
    rows = len(row_ptr) - 1
    connectivity = {"row_ptr": tf.constant(row_ptr), "targets": tf.constant([0], tf.uint32),
                    "n_post": 1, "n_edges": 1}
    with tf.device("/CPU:0"):
        weights = tf.Variable([1.0])
        gradient = compact_training.new_gradient_variable("g")
        compact_training.zero(gradient, 1)
        spikes, basis = tf.ones([1, rows]), tf.ones([1, 1])
        with pytest.raises(tf.errors.InvalidArgumentError, match="compact row"):
            compact_training.currents(spikes, connectivity, weights, basis)
        with pytest.raises(tf.errors.InvalidArgumentError, match="compact row"):
            compact_training.reverse(spikes, tf.ones([1, 1]), connectivity, weights, basis,
                                     tf.constant(1.0), gradient)
    np.testing.assert_array_equal(gradient.numpy(), [0.0])


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_gpu_resource_reverse_updates_in_place_in_a_loop():
    """Five reverse steps on a 1 GiB gradient variable inside a while loop allocate no edge-sized copy."""
    from bmtk.simulator.dpointnet import compact_training

    n, rows = 1 << 28, 1024
    with tf.device("/GPU:0"):
        # Variables, as build_compact_connectivity makes them: a captured uint32 tensor is
        # copied into every function call.
        connectivity = {"row_ptr": tf.Variable(np.linspace(0, n, rows + 1).astype(np.int64)),
                        "targets": tf.Variable(tf.zeros([n], tf.uint32)), "n_post": rows, "n_edges": n}
        weights = tf.Variable(tf.fill([n], 1.0))
        gradient = compact_training.new_gradient_variable("g")
        spikes, grad = tf.ones([1, rows]), tf.ones([rows, 4])
        basis = tf.constant([[1.0, 0.0, 0.0, 0.0]])

        @tf.function
        def run():
            compact_training.zero(gradient, n)

            def body(i):
                compact_training.reverse(spikes, grad, connectivity, weights, basis, tf.constant(1.0), gradient)
                return (i + 1,)

            tf.while_loop(lambda i: i < 5, body, (tf.constant(0),), parallel_iterations=1)
            return gradient.read_value()[:2]

        run()  # trace and size the variable
        tf.config.experimental.reset_memory_stats("GPU:0")
        base = tf.config.experimental.get_memory_info("GPU:0")["current"]
        head = run().numpy()
        peak = tf.config.experimental.get_memory_info("GPU:0")["peak"]
    np.testing.assert_array_equal(head, [5.0, 5.0])
    assert peak - base < 0.05 * n * 4, (peak - base) / (n * 4)


# -- cell and direct-route integration --------------------------------------------------

STATE_OPTIONS = dict(
    fused=True, noise=True, two_inputs=True, hard_reset=True, temporal_gradient_precision="compute",
    use_fused_cuda=True, use_fused_state_history=True, use_direct_state_rnn_loop=True,
    use_fused_nest_event_vjp=True, use_prepacked_nest_coefficients=True, use_native_voltage_penalty=True,
)


def _direct_available():
    from bmtk.simulator.dpointnet.custom_ops import fused_cuda_available

    return fused_cuda_available() and ops.training_available() and bool(tf.config.list_logical_devices("GPU"))


@pytest.fixture
def float32_policy():
    previous = tf.keras.mixed_precision.global_policy()
    yield
    tf.keras.mixed_precision.set_global_policy(previous)


def test_compact_layout_rejects_explicit_standard_projection_routes(float32_policy):
    from test_precision_credit import make_cell

    if not _direct_available():
        pytest.skip("Authorized GPU and rebuilt CUDA operators required.")
    with pytest.raises(ValueError, match="incompatible with recurrent_layout"):
        make_cell("nest", selective=False, batch_size=32, recurrent_layout="compact",
                  use_combined_current_sweep=True, **STATE_OPTIONS)


def _canonical(cell, variable):
    layouts = {id(cell.recurrent_weight_values): cell.recurrent_master_layout}
    layouts.update({id(net["input_weight_values"]): net["master_layout"] for net in cell.inputs.values()})
    return cell, layouts[id(variable)].host_to_canonical(variable.numpy())


@pytest.mark.parametrize("frozen_input", [False, True])
def test_compact_direct_update_matches_standard_layout(float32_policy, monkeypatch, frozen_input):
    """One FP32 direct-route update: compact and standard layouts give the same losses and masters.

    ``frozen_input`` makes one named input non-trainable (as the background is in V1/cortex recipes).
    """
    import test_precision_credit

    if frozen_input:
        original = test_precision_credit.GLIF3Cell

        def make(network, inputs, **arguments):
            inputs["background"]["options"] = dict(inputs["background"]["options"], trainable=False)
            return original(network, inputs, **arguments)

        monkeypatch.setattr(test_precision_credit, "GLIF3Cell", make)
    from test_direct_recorded_adjoint import DIRECT_OPTIONS, _engine_for, _model, _rate_losses
    from test_precision_credit import make_cell

    if not _direct_available():
        pytest.skip("Authorized GPU and rebuilt CUDA operators required.")
    standard = dict(DIRECT_OPTIONS)
    compact = dict(STATE_OPTIONS, use_csr_master_weights=True, recurrent_layout="compact")
    results = []
    for options in (standard, compact):
        tf.keras.utils.set_random_seed(17)
        cell = make_cell("nest", selective=False, batch_size=32, hard_reset_gradient_mode="soft_surrogate",
                         **options)
        try:
            assert cell._compact_training == ("recurrent_layout" in options)
            states = list(cell.zero_state(32, cell.compute_dtype))
            states[1] = tf.tile(tf.cast([[0.9, 1.1]], states[1].dtype), [32, 1])
            model = _model(cell, tuple(states))
            engine = _engine_for(cell, states, model, _rate_losses)
            engine.prepare_gradient_checkpointing()
            assert engine.recorded_adjoint == "direct", engine.training_route_report
            values = tf.zeros((32, 7, 0), cell.compute_dtype)
            losses, gradients, _ = tf.function(lambda: engine._single_gradients((values,), {}, tuple(states)))()
            assert all(np.any(gradient.numpy() != 0) for gradient in gradients)
            engine._apply_gradients(gradients)
            masters = [_canonical(cell, variable)[1] for variable in model.trainable_variables]
            results.append((tf.nest.map_structure(lambda x: x.numpy(), losses), masters))
        finally:
            cell.close_fused_cuda()
    (standard_losses, standard_masters), (compact_losses, compact_masters) = results
    for expected, actual in zip(tf.nest.flatten(standard_losses), tf.nest.flatten(compact_losses)):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
    assert len(standard_masters) == len(compact_masters)
    for expected, actual in zip(standard_masters, compact_masters):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


def _sum_weight_loss(variable, cost):
    """``cost * sum(w)`` on a compact master: its in-place gradient is ``cost`` on every edge."""
    from bmtk.simulator.dpointnet.loss_functions import StreamingSpikeLoss

    class SumWeightLoss(_SumWeightLoss, StreamingSpikeLoss):
        pass

    return SumWeightLoss(variable, cost)


class _SumWeightLoss:
    def __init__(self, variable, cost):
        self.variable, self.cost = variable, cost

    def compact_weight_gradient(self):
        return self.variable, self.add

    def add(self, gradient):
        from bmtk.simulator.dpointnet import compact_training

        n = int(self.variable.shape[0])
        return compact_training.scatter_add(gradient, tf.range(n, dtype=tf.int64), tf.fill([n], self.cost), n)

    def __call__(self, **kwargs):
        return tf.constant(0.0)


def _compact_engine(loss_groups, approach="single", batch_size=32, **engine_options):
    """A compact cell and a training engine with one parameter group per ``loss_groups`` entry."""
    from types import SimpleNamespace

    from bmtk.simulator.dpointnet.training import TrainingEngine
    from test_direct_recorded_adjoint import _model
    from test_precision_credit import make_cell

    tf.keras.utils.set_random_seed(17)
    cell = make_cell("nest", selective=False, batch_size=32, hard_reset_gradient_mode="soft_surrogate",
                     **dict(STATE_OPTIONS, use_csr_master_weights=True, recurrent_layout="compact"))
    states = list(cell.zero_state(32, cell.compute_dtype))
    states[1] = tf.tile(tf.cast([[0.9, 1.1]], states[1].dtype), [32, 1])
    model = _model(cell, tuple(states))
    rnn = SimpleNamespace(
        cell=cell, extractor_model=model, model=model, dt=1.0, seq_len=7, _cell=cell,
        strategy=tf.distribute.get_strategy(),
        _unpack_extractor_output=lambda flat: ((flat[0], flat[1]), *flat[2:]),
    )
    engine = TrainingEngine(rnn, 1, 1, training_approach=approach, gradient_checkpoint_chunk_size=3,
                            **engine_options)
    for index, losses in enumerate(loss_groups):
        parameter = engine.add_parameters(f"p{index}", batch_size=batch_size, seq_len=7)
        for name, loss in losses(rnn).items():
            parameter.add_loss_function(name, loss)
    engine._inputs_sig_factory = SimpleNamespace(build=lambda ys: ys, lu_tables=[{} for _ in loss_groups])
    engine.set_optimizer(tf.keras.optimizers.Adam(0.001, epsilon=1e-11))
    return cell, tuple(states), engine


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_compact_build_frees_the_edges_handed_out_before_it(float32_policy, monkeypatch):
    """A loss created before the build keeps ``rnn.recurrent_network``, and the adaptor caches
    its edges: neither may keep the canonical edge arrays alive during training."""
    from test_compact_inference import FixtureNetwork, NetworkAdaptor, RNN, SimulationConfig
    from test_precision_credit import make_cell

    network, inputs, params = make_cell("nest", selective=False, return_spec=True,
                                        hard_reset_gradient_mode="soft_surrogate", **STATE_OPTIONS)
    for name in [name for name in params if name.startswith("use_")] + ["acceleration_profile", "batch_size"]:
        params.pop(name, None)
    inputs["drive"]["input_type"] = "spikes"
    released = []

    class Recurrent(FixtureNetwork):
        def release_edge_cache(self):
            released.append(True)

    recurrent = Recurrent(network, "recurrent", "recurrent")
    external = FixtureNetwork(inputs["drive"], "drive", "input")
    monkeypatch.setattr(NetworkAdaptor, "from_dict", lambda _: ([recurrent], [external]))
    rnn = RNN.from_config(SimulationConfig({
        "run": {"batch_size": 2, "seq_len": 3, "dtype": "float32"},
        "rnn_cell_params": dict(params, cell_model="GLIF3", recurrent_layout="compact"),
        "networks": {}, "components": {}, "inputs": {}, "inference": {"inputs": []},
    }))
    held = rnn.recurrent_network
    assert "synapses" in held
    rnn.build(training=True)
    assert rnn.cell._compact_training
    assert "synapses" not in held and "synapses" not in rnn.recurrent_network
    assert held["n_nodes"] == rnn.recurrent_network["n_nodes"]
    assert released == [True]
    # The adaptor's own dict is untouched, so the network can be built again.
    assert "synapses" in network
    rnn.build(training=True, rebuild=True)
    assert rnn.cell._compact_training and released == [True, True]


def _recurrent_index(cell, engine):
    same = engine._extractor_forward._same_variable
    return next(i for i, variable in enumerate(engine.rnn.model.trainable_variables)
                if same(variable, cell.recurrent_weight_values))


def test_compact_layout_rejects_non_direct_training_routes(float32_policy):
    """Compact projections have no tape gradient: other routes must raise, not train without credit."""
    from test_direct_recorded_adjoint import _rate_losses

    if not _direct_available():
        pytest.skip("Authorized GPU and rebuilt CUDA operators required.")
    cell, _, engine = _compact_engine([_rate_losses], recorded_adjoint=False)
    try:
        assert cell.direct_route_gradients_only
        with pytest.raises(ValueError, match="exact gradients only on the direct recorded adjoint"):
            engine.prepare_gradient_checkpointing()
    finally:
        cell.close_fused_cuda()


def test_compact_weight_loss_alone_still_gets_its_gradient(float32_policy):
    """An objective of in-place weight losses alone never runs the rollout's reverse."""
    if not _direct_available():
        pytest.skip("Authorized GPU and rebuilt CUDA operators required.")
    cell, states, engine = _compact_engine(
        [lambda rnn: {"sum": _sum_weight_loss(rnn.cell.recurrent_weight_values, 0.25)}])
    try:
        engine.prepare_gradient_checkpointing()
        assert engine.recorded_adjoint == "direct"
        values = tf.zeros((32, 7, 0), cell.compute_dtype)
        _, gradients, _ = tf.function(lambda: engine._single_gradients((values,), {}, states))()
        index = _recurrent_index(cell, engine)
        np.testing.assert_array_equal(gradients[index].numpy(), 0.25)
        assert all(gradient is None for i, gradient in enumerate(gradients) if i != index)
    finally:
        cell.close_fused_cuda()


def test_compact_series_weight_losses_reach_only_their_parameter_group(float32_policy):
    """``series`` evaluates each group's objective alone; its weight losses must not leak into others."""
    from test_direct_recorded_adjoint import _rate_losses

    if not _direct_available():
        pytest.skip("Authorized GPU and rebuilt CUDA operators required.")

    def with_sum(rnn):
        return dict(_rate_losses(rnn), sum=_sum_weight_loss(rnn.cell.recurrent_weight_values, 0.25))

    results = []
    for groups in ([with_sum, _rate_losses], [_rate_losses, _rate_losses]):
        cell, states, engine = _compact_engine(groups, approach="series")
        try:
            engine.prepare_gradient_checkpointing()
            values = tf.zeros((32, 7, 0), cell.compute_dtype)
            index = _recurrent_index(cell, engine)
            gradients = []
            for parameter_index in range(2):
                _, grads = tf.function(
                    lambda: engine._train_step_parameter_gradients(values, {}, states, parameter_index))()
                gradients.append([None if g is None else g.numpy() for g in grads])
            results.append(gradients)
        finally:
            cell.close_fused_cuda()
    (with_first, with_second), (plain_first, plain_second) = results
    for a, b in zip(with_second, plain_second):
        np.testing.assert_array_equal(a, b)
    for i, (a, b) in enumerate(zip(with_first, plain_first)):
        np.testing.assert_allclose(a - b, 0.25 if i == index else 0.0, rtol=0, atol=1e-6)


def test_compact_parallel_validation_streams_statistics(float32_policy):
    """``parallel`` validation uses the streaming runner, not the dense full-sequence extractor."""
    from test_direct_recorded_adjoint import _rate_losses

    if not _direct_available():
        pytest.skip("Authorized GPU and rebuilt CUDA operators required.")
    cell, states, engine = _compact_engine([_rate_losses, _rate_losses], approach="parallel", batch_size=16)
    try:
        engine.prepare_gradient_checkpointing()
        assert engine._streaming_validation()
        assert not hasattr(engine.rnn, "run_extractor")  # the dense path would fail here
        values = tf.zeros((16, 7, 0), cell.compute_dtype)
        losses = tf.function(
            lambda: engine._validation_step((values, values), ({}, {}), states, "parallel"))()
        assert np.isfinite(losses["__total_loss"].numpy())
    finally:
        cell.close_fused_cuda()


# -- memory-bounded EMD on the compact layout ----------------------------------------------

def _compact_emd(weights, live_rows, row_splits, sorted_initial, cost):
    from bmtk.simulator.dpointnet.loss_functions.weight_regularization import EMDWeightRegularization

    emd = object.__new__(EMDWeightRegularization)
    emd.sort_strategy = "per_group"
    emd._weights = weights
    emd._dtype = tf.float32
    emd._cost = tf.constant(cost, tf.float32)
    emd._n_groups = len(row_splits) - 1
    emd._compact = True
    emd._partitioned = None
    emd._init_compact(live_rows, row_splits, sorted_initial, None)
    emd._compact_registered = True
    return emd


@pytest.mark.parametrize("device", _devices())
def test_compact_emd_matches_per_group_emd_value_and_gradient(device):
    from bmtk.simulator.dpointnet import compact_training
    from bmtk.simulator.dpointnet.loss_functions.weight_regularization import (
        _build_group_order, _grouped_emd_custom_gradient, _sort_initial_values_by_group,
    )

    rng = np.random.default_rng(7)
    n, groups, cost = 500, 6, 0.3
    group_ids = rng.integers(0, groups, n)
    initial = rng.normal(size=n).astype(np.float32)
    initial[:40] = initial[0]  # ties
    current = (initial + rng.normal(scale=0.2, size=n)).astype(np.float32)
    order, splits = _build_group_order(group_ids, groups)
    sorted_initial = _sort_initial_values_by_group(initial, order, splits)
    slices = tuple((int(splits[i]), int(splits[i + 1])) for i in range(groups))
    denominators = tuple(int((end - start) * groups) for start, end in slices)
    with tf.device(device):
        x = tf.Variable(current)
        with tf.GradientTape() as tape:
            reference = cost * _grouped_emd_custom_gradient(
                x, tf.constant(order), tf.constant(sorted_initial), slices, denominators)
        reference_gradient = tape.gradient(reference, x).numpy()
        emd = _compact_emd(x, order, splits, sorted_initial, cost)
        value = emd._compact_value()
        gradient = compact_training.new_gradient_variable("g")
        compact_training.zero(gradient, n)
        compact_training.scatter_add(gradient, np.arange(n), np.full(n, 0.25, np.float32), n)
        emd.compact_add_gradient(gradient)
    np.testing.assert_allclose(value.numpy(), reference.numpy(), rtol=1e-6)
    np.testing.assert_allclose(gradient.numpy(), reference_gradient + 0.25, rtol=1e-6, atol=1e-7)


def test_host_values_reads_masters_in_chunks():
    from bmtk.simulator.dpointnet import compact_training

    values = np.random.default_rng(1).normal(size=1001).astype(np.float32)
    for device in _devices():
        with tf.device(device):
            variable = tf.Variable(values)
            tf.raw_ops.ResourceGather(resource=variable.handle, indices=[0, 3], dtype=tf.float32)  # copy-on-read
        np.testing.assert_array_equal(compact_training.host_values(variable, chunk=97), values)


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_compact_connectivity_tables_are_device_variables_built_without_device_copies():
    from bmtk.simulator.dpointnet.compact_training import build_compact_connectivity

    n = 1 << 26
    rng = np.random.default_rng(2)
    indices = np.stack([rng.integers(0, 1000, n), rng.integers(0, 4000, n)], axis=1)
    syn_ids = rng.integers(0, 4, n)
    tf.config.experimental.reset_memory_stats("GPU:0")
    base = tf.config.experimental.get_memory_info("GPU:0")["current"]
    connectivity = build_compact_connectivity(indices, syn_ids, 4000, 1000, 4)
    peak = tf.config.experimental.get_memory_info("GPU:0")["peak"]
    assert "GPU" in connectivity["targets"].device
    assert peak - base < 1.25 * n * 4, (peak - base) / (n * 4)
    order = connectivity["host_edge_order"]
    assert np.all(np.diff(indices[order, 1]) >= 0)
    packed = connectivity["targets"].numpy()
    np.testing.assert_array_equal(packed, (indices[order, 0] * 4 + syn_ids[order]).astype(np.uint32))


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_copy_free_reads_keep_dense_reads_from_copying_the_master():
    """ResourceGather makes a variable copy-on-read, so a later dense read (tf.custom_gradient reads
    its variables) copies it whole; the compact gather, host reads and ChunkedAdam do not."""
    from bmtk.simulator.dpointnet import compact_training
    from bmtk.simulator.dpointnet.optimizers import ChunkedAdam

    n = 1 << 28

    def dense_read_extra(variable):
        read = tf.function(lambda: variable.read_value()[:2] * 1.0)
        read()
        tf.config.experimental.reset_memory_stats("GPU:0")
        base = tf.config.experimental.get_memory_info("GPU:0")["current"]
        read()
        return (tf.config.experimental.get_memory_info("GPU:0")["peak"] - base) / (n * 4)

    with tf.device("/GPU:0"):
        gathered = tf.Variable(tf.fill([n], 1.0))
        tf.raw_ops.ResourceGather(resource=gathered.handle, indices=[0, 1], dtype=tf.float32)
        assert dense_read_extra(gathered) > 0.9  # the hazard the copy-free reads avoid
        del gathered
        master = tf.keras.Variable(tf.fill([n], 1.0), name="big")
        gradient = tf.fill([n], 0.5)
    ops.resource_gather(master, [0, 5])
    np.testing.assert_array_equal(compact_training.host_values(master, chunk=1 << 26)[:3], [1.0, 1.0, 1.0])
    for host_slots in (True, False):
        optimizer = ChunkedAdam(learning_rate=0.1, update_chunk_size=1 << 24, host_slots=host_slots)
        tf.function(lambda: optimizer.apply_gradients([(gradient, master)]))()
        assert dense_read_extra(master.value) < 0.05, host_slots
