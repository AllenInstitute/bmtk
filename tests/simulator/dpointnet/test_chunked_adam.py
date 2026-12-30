"""ChunkedAdam equals Keras Adam bit for bit while updating in bounded chunks."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from bmtk.simulator.dpointnet.cell_models.glif3_cell import SignedConstraint
from bmtk.simulator.dpointnet.optimizers import ChunkedAdam, _keras_major_version, create_optimizer

pytestmark = pytest.mark.skipif(_keras_major_version() < 3, reason="chunked_adam requires Keras 3")


def _setup(seed, constrained):
    rng = np.random.default_rng(seed)
    big = rng.normal(size=1003).astype(np.float32)
    small = rng.normal(size=5).astype(np.float32)
    condition = tf.constant(big >= 0) if constrained else None
    def make(value, name, constraint=None):
        variable = tf.keras.Variable(value, name=name)
        variable.constraint = constraint
        return variable

    variables = [make(big, "big", SignedConstraint(condition) if constrained else None),
                 make(small, "small")]
    gradients = [[rng.normal(size=v.shape[0]).astype(np.float32) * 5 for v in variables] for _ in range(4)]
    return variables, gradients


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_chunked_adam_matches_adam(constrained, compiled):
    results = []
    for chunked in (False, True):
        variables, gradients = _setup(3, constrained)
        optimizer = (ChunkedAdam(learning_rate=0.05, epsilon=1e-7, update_chunk_size=128)
                     if chunked else tf.keras.optimizers.Adam(learning_rate=0.05, epsilon=1e-7))

        def step(grads):
            optimizer.apply_gradients(zip(grads, variables))

        step = tf.function(step) if compiled else step
        for grads in gradients:
            step([tf.constant(g) for g in grads])
        slots = [np.asarray(v.numpy()) for v in optimizer.variables[1:]]
        results.append(([v.numpy() for v in variables], slots, int(optimizer.iterations.numpy())))
    (plain, plain_slots, plain_it), (chunk, chunk_slots, chunk_it) = results
    assert plain_it == chunk_it == 4
    for a, b in zip(plain, chunk):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(plain_slots, chunk_slots):
        np.testing.assert_array_equal(a, b)
    if constrained:
        variables, _ = _setup(3, True)
        positive = variables[0].constraint.condition.numpy()
        assert np.all(chunk[0][positive] >= 0) and np.all(chunk[0][~positive] <= 0)


def test_chunked_adam_keeps_constraint_after_apply():
    variables, gradients = _setup(4, True)
    optimizer = ChunkedAdam(learning_rate=0.05, update_chunk_size=100)
    constraint = variables[0].constraint
    optimizer.apply_gradients(zip([tf.constant(g) for g in gradients[0]], variables))
    assert variables[0].constraint is constraint


def test_chunked_adam_matches_adam_under_mirrored_strategy():
    # The strategy hands update_step per-replica components, not the Keras variables.
    strategy = tf.distribute.MirroredStrategy(["/cpu:0"])
    rng = np.random.default_rng(5)
    initial = rng.normal(size=1003).astype(np.float32)
    gradients = [tf.constant(rng.normal(size=1003).astype(np.float32) * 5) for _ in range(4)]

    class Weights(tf.keras.layers.Layer):
        def build(self):
            self.w = self.add_weight(shape=(1003,), initializer=tf.keras.initializers.Constant(initial),
                                     constraint=SignedConstraint(tf.constant(initial >= 0)))

    results = []
    for chunked in (False, True):
        with strategy.scope():
            layer = Weights()
            layer.build()
            optimizer = (ChunkedAdam(learning_rate=0.05, epsilon=1e-7, update_chunk_size=128)
                         if chunked else tf.keras.optimizers.Adam(learning_rate=0.05, epsilon=1e-7))

        for gradient in gradients:
            tf.function(lambda: strategy.run(lambda: optimizer.apply_gradients([(gradient, layer.w)])))()
        results.append(layer.w.numpy())
    np.testing.assert_array_equal(results[0], results[1])
    positive = initial >= 0
    assert np.all(results[1][positive] >= 0) and np.all(results[1][~positive] <= 0)
    assert np.any(results[1] == 0)


def test_create_optimizer_builds_chunked_adam():
    optimizer = create_optimizer("chunked_adam", 0.01, {"name": "chunked_adam", "update_chunk_size": 64})
    assert isinstance(optimizer, ChunkedAdam)
    assert optimizer.update_chunk_size == 64
    assert optimizer.epsilon == pytest.approx(1e-11)
    with pytest.raises(ValueError, match="update_chunk_size"):
        ChunkedAdam(update_chunk_size=0)
    with pytest.raises(ValueError, match="amsgrad"):
        ChunkedAdam(amsgrad=True)


def test_chunked_adam_config_round_trip_keeps_chunk_size():
    optimizer = ChunkedAdam(learning_rate=0.05, update_chunk_size=96)
    restored = ChunkedAdam.from_config(optimizer.get_config())
    assert restored.update_chunk_size == 96


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_chunked_adam_host_slots_match_device_slots(constrained, compiled):
    """Host-resident slots of chunked variables give the same updates and slot values."""
    results = []
    for host_slots in (False, True):
        variables, gradients = _setup(5, constrained)
        optimizer = ChunkedAdam(learning_rate=0.05, epsilon=1e-7, update_chunk_size=128, host_slots=host_slots)

        def step(grads):
            optimizer.apply_gradients(zip(grads, variables))

        step = tf.function(step) if compiled else step
        for grads in gradients:
            step([tf.constant(g) for g in grads])
        slots = {v.name: (np.asarray(v.numpy()), v.value.device if hasattr(v, "value") else v.device)
                 for v in optimizer.variables[1:]}
        results.append(([v.numpy() for v in variables], slots))
    (device, device_slots), (host, host_slots) = results
    for a, b in zip(device, host):
        np.testing.assert_array_equal(a, b)
    assert device_slots.keys() == host_slots.keys()
    for name, (value, placement) in host_slots.items():
        np.testing.assert_array_equal(value, device_slots[name][0])
        if "big" in name:
            assert "CPU" in placement, (name, placement)


def test_chunked_adam_host_slots_config_round_trip():
    optimizer = create_optimizer("chunked_adam", 0.01, {"name": "chunked_adam", "host_slots": True})
    assert optimizer.host_slots is True
    assert ChunkedAdam.from_config(optimizer.get_config()).host_slots is True
    with pytest.raises(ValueError, match="host_slots"):
        ChunkedAdam(host_slots="yes")


_TWO_REPLICAS = """
import numpy as np, tensorflow as tf
cpu = tf.config.list_physical_devices("CPU")[0]
tf.config.set_logical_device_configuration(cpu, [tf.config.LogicalDeviceConfiguration()] * 2)
from bmtk.simulator.dpointnet.optimizers import ChunkedAdam
strategy = tf.distribute.MirroredStrategy(["/CPU:0", "/CPU:1"])
with strategy.scope():
    variable = tf.keras.Variable(np.zeros(300, np.float32), name="big")
    optimizer = ChunkedAdam(learning_rate=0.1, update_chunk_size=128, host_slots=True)
try:
    strategy.run(tf.function(lambda: optimizer.apply_gradients([(tf.ones([300]), variable)])))
except ValueError as error:
    print("REJECTED", error)
"""


def test_chunked_adam_host_slots_reject_multiple_replicas():
    """Replicas would update one set of shared host slots in turn; refuse instead."""
    import os
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-c", _TWO_REPLICAS], capture_output=True, text=True,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=300)
    assert "REJECTED" in result.stdout and "one replica" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_chunked_adam_host_condition_and_slots_stay_on_host():
    """A host sign condition is sliced per chunk: device memory never holds it (or the slots) whole."""
    n = 1 << 28
    with tf.device("/CPU:0"):
        positive = tf.constant(np.arange(n) % 3 != 0)
    with tf.device("/GPU:0"):
        variable = tf.keras.Variable(tf.where(positive, 1.0, -1.0), name="big")
        variable.constraint = SignedConstraint(positive)
        gradient = tf.fill([n], 0.5)
    optimizer = ChunkedAdam(learning_rate=0.1, update_chunk_size=1 << 20, host_slots=True)
    step = tf.function(lambda: optimizer.apply_gradients([(gradient, variable)]))
    step()
    tf.config.experimental.reset_memory_stats("GPU:0")
    base = tf.config.experimental.get_memory_info("GPU:0")["current"]
    step()
    peak = tf.config.experimental.get_memory_info("GPU:0")["peak"]
    assert peak - base < n // 2, (peak - base) / n
    values = variable.numpy()
    assert np.all(values[positive.numpy()] >= 0) and np.all(values[~positive.numpy()] <= 0)


@pytest.mark.skipif(not tf.config.list_logical_devices("GPU"), reason="needs a GPU")
def test_chunked_adam_host_slots_under_one_gpu_mirrored_strategy():
    """BMTK builds models and optimizers inside a one-GPU MirroredStrategy, whose variable creator
    ignores device scopes: host slots must still be host variables with unchanged updates."""
    strategy = tf.distribute.MirroredStrategy(["/gpu:0"])
    rng = np.random.default_rng(9)
    initial = rng.normal(size=1003).astype(np.float32)
    gradients = [tf.constant(rng.normal(size=1003).astype(np.float32) * 5) for _ in range(3)]

    class Weights(tf.keras.layers.Layer):
        def build(self):
            self.w = self.add_weight(shape=(1003,), initializer=tf.keras.initializers.Constant(initial),
                                     constraint=SignedConstraint(tf.constant(initial >= 0)))

    results = []
    for host_slots in (False, True):
        with strategy.scope():
            layer = Weights()
            layer.build()
            optimizer = ChunkedAdam(learning_rate=0.05, epsilon=1e-7, update_chunk_size=128, host_slots=host_slots)
            optimizer.build([layer.w])
        for gradient in gradients:
            tf.function(lambda: strategy.run(lambda: optimizer.apply_gradients([(gradient, layer.w)])))()
        slots = [v for v in optimizer.variables if tuple(v.shape) == (1003,)]
        assert len(slots) == 2
        devices = [getattr(v, "value", v).device for v in slots]
        results.append((layer.w.numpy(), [v.numpy() for v in slots], devices))
    (device_w, device_slots, device_places), (host_w, host_slots, host_places) = results
    np.testing.assert_array_equal(device_w, host_w)
    for a, b in zip(device_slots, host_slots):
        np.testing.assert_array_equal(a, b)
    assert all("GPU" in place for place in device_places), device_places
    assert all("CPU" in place for place in host_places), host_places


def test_chunked_adam_avoids_loaded_but_incompatible_operators(monkeypatch):
    """A library built for another GPU, or disabled by the environment, must not be used."""
    from types import SimpleNamespace
    from bmtk.simulator.dpointnet.custom_ops import compact_inference_ops

    def unusable(*args, **kwargs):
        raise AssertionError("An unusable operator was called.")

    monkeypatch.setattr(compact_inference_ops, "_OPS", SimpleNamespace(
        compact_resource_gather=unusable, compact_resource_assign_slice=unusable))
    monkeypatch.setattr(compact_inference_ops, "_compatibility_error", lambda: "incompatible")
    assert not compact_inference_ops.resource_gather_available()
    variables, gradients = _setup(3, False)
    reference, _ = _setup(3, False)
    chunked, adam = ChunkedAdam(0.01, update_chunk_size=100), tf.keras.optimizers.Adam(0.01)
    for step in gradients:
        chunked.apply_gradients(zip(step, variables))
        adam.apply_gradients(zip(step, reference))
    for actual, expected in zip(variables, reference):
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
