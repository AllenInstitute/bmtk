import os

import numpy as np
import pytest
import tensorflow as tf

from bmtk.simulator.dpointnet import large_tensors


@pytest.fixture
def small_limits(monkeypatch):
    """Limits small enough that tiny tensors take the chunked and grouped paths."""
    monkeypatch.setattr(large_tensors, "MAX_ELEMENTS", 10)
    monkeypatch.setattr(large_tensors, "MAX_INPUTS", 3)


def _rows(steps, shape=(2, 3)):
    return [tf.constant(np.arange(np.prod(shape)).reshape(shape) + 100.0 * t, tf.float32) for t in range(steps)]


def _tensor_list(rows):
    shape = tf.constant(rows[0].shape.as_list(), tf.int32)
    handle = tf.raw_ops.EmptyTensorList(element_shape=shape, max_num_elements=-1, element_dtype=tf.float32)
    for row in rows:
        handle = tf.raw_ops.TensorListPushBack(input_handle=handle, tensor=row)
    return handle, shape


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("count", [1, 3, 4, 10, 31])
def test_concat_matches_tf_concat_in_bounded_groups(small_limits, monkeypatch, axis, count):
    values = [tf.fill([2, 2, 3], float(index)) for index in range(count)]
    seen = []
    original = tf.concat
    monkeypatch.setattr(tf, "concat", lambda parts, axis: seen.append(len(parts)) or original(parts, axis))
    result = large_tensors.concat(values, axis)
    assert max(seen, default=1) <= large_tensors.MAX_INPUTS
    np.testing.assert_array_equal(result.numpy(), original(values, axis).numpy())


def test_large_int32_joins_use_exact_float32_bit_views(small_limits, monkeypatch):
    # int32 values whose bits are float32 NaNs, infinities, negative zero and denormals.
    special = np.array([0x7FC00001, 0x7F800000, -0x80000000, -1, 1, 0x00000001, 0x7FFFFFFF], np.int64)
    values = [tf.constant(np.roll(special, shift).astype(np.int32).reshape(1, 7)) for shift in range(5)]
    joined = []
    original = tf.concat
    monkeypatch.setattr(tf, "concat", lambda parts, axis: joined.append(parts[0].dtype) or original(parts, axis))
    result = large_tensors.concat(values)
    assert result.dtype == tf.int32 and set(joined) == {tf.float32}
    np.testing.assert_array_equal(result.numpy(), np.concatenate([value.numpy() for value in values]))


def test_keras_recording_guard_counts_packed_outputs(small_limits):
    from bmtk.simulator.dpointnet.cell_models.state_rnn import _require_recording_fits

    # Spikes (5 values) and a scalar penalty per step, as GLIF3Cell.output_size reports them,
    # fit separately for 2 steps but not packed together.
    output_size = (tf.TensorShape([5]), tf.TensorShape([]))
    _require_recording_fits(output_size, (1, 2, 3), time_major=False, packed=False)
    with pytest.raises(ValueError, match="Keras RNN loop would stack 12 elements"):
        _require_recording_fits(output_size, (1, 2, 3), time_major=False, packed=True)
    with pytest.raises(ValueError, match="would stack 12 elements"):
        _require_recording_fits((4,), (3, 1, 2), time_major=True, packed=False)
    _require_recording_fits((4,), (None, 3, 2), time_major=False, packed=True)


def test_concat_keeps_one_op_when_the_result_fits():
    values = [tf.ones([2, 2]) for _ in range(20)]
    assert large_tensors.concat(values).shape == (40, 2)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("steps", [1, 2, 7])
def test_stack_list_matches_tensor_list_stack(small_limits, compiled, steps):
    rows = _rows(steps)

    def run():
        handle, shape = _tensor_list(rows)
        return large_tensors.stack_list(handle, (2, 3), tf.float32, length=steps, list_shape=shape)

    result = tf.function(run)() if compiled else run()
    np.testing.assert_array_equal(result.numpy(), np.stack([row.numpy() for row in rows]))


def test_stack_list_gradient_matches_unchunked(small_limits):
    x = tf.Variable(tf.range(6, dtype=tf.float32))
    weights = tf.constant(np.random.default_rng(0).normal(size=(5, 6)), tf.float32)

    def loss(stack):
        with tf.GradientTape() as tape:
            shape = tf.constant([6], tf.int32)
            handle = tf.raw_ops.EmptyTensorList(element_shape=shape, max_num_elements=-1, element_dtype=tf.float32)
            for t in range(5):
                handle = tf.raw_ops.TensorListPushBack(input_handle=handle, tensor=x * (t + 1.0) + x**2)
            value = tf.reduce_sum(stack(handle, shape) * weights)
        return tape.gradient(value, x)

    chunked = loss(lambda handle, shape: large_tensors.stack_list(handle, (6,), tf.float32, length=5, list_shape=shape))
    plain = loss(lambda handle, shape: tf.raw_ops.TensorListStack(
        input_handle=handle, element_shape=shape, element_dtype=tf.float32, num_elements=-1))
    np.testing.assert_allclose(chunked.numpy(), plain.numpy(), rtol=1e-6)


@pytest.mark.parametrize("compiled", [False, True])
def test_stack_array_static_and_override(small_limits, compiled):
    rows = _rows(6)

    def run():
        shaped = tf.TensorArray(tf.float32, size=6, element_shape=(2, 3))
        unshaped = tf.TensorArray(tf.float32, size=6, infer_shape=False)
        for index, row in enumerate(rows):
            shaped, unshaped = shaped.write(index, row), unshaped.write(index, row)
        return (large_tensors.stack_array(shaped),
                large_tensors.stack_array(unshaped, length=6, element_shape=(2, 3)))

    for result in (tf.function(run)() if compiled else run()):
        np.testing.assert_array_equal(result.numpy(), np.stack([row.numpy() for row in rows]))


def test_dynamic_sizes_raise_instead_of_returning_partial_results(small_limits):
    @tf.function(input_signature=[tf.TensorSpec([None, 3], tf.float32)])
    def stack_dynamic(rows):
        array = tf.TensorArray(tf.float32, size=tf.shape(rows)[0], infer_shape=False)
        for index in tf.range(tf.shape(rows)[0]):
            array = array.write(index, rows[index])
        return large_tensors.stack_array(array)

    np.testing.assert_array_equal(stack_dynamic(tf.ones([3, 3])).numpy(), np.ones([3, 3]))
    with pytest.raises(tf.errors.InvalidArgumentError, match="2\\*\\*31"):
        stack_dynamic(tf.ones([4, 3]))


@pytest.mark.parametrize("compiled", [False, True])
def test_concat_array_static_count_and_dynamic_check(small_limits, compiled):
    def run():
        array = tf.TensorArray(tf.float32, size=5, infer_shape=False)
        for index in range(5):
            array = array.write(index, tf.fill([index + 1], float(index)))
        return large_tensors.concat_array(array, count=5)

    expected = np.concatenate([np.full(index + 1, float(index)) for index in range(5)])
    np.testing.assert_array_equal((tf.function(run)() if compiled else run()).numpy(), expected)

    @tf.function
    def dynamic(size):
        array = tf.TensorArray(tf.float32, size=0, dynamic_size=True, infer_shape=False)
        for index in tf.range(size):
            array = array.write(index, tf.ones([4]))
        return large_tensors.concat_array(array)

    assert dynamic(tf.constant(2)).shape == (8,)
    with pytest.raises(tf.errors.InvalidArgumentError, match="2\\*\\*31"):
        dynamic(tf.constant(3))


def test_time_segments(small_limits):
    assert large_tensors.time_segments(None, [3]) == [(0, None)]
    assert large_tensors.time_segments(5, [3, None]) == [(0, None)]
    assert large_tensors.time_segments(3, [3, 2]) == [(0, 3)]
    assert large_tensors.time_segments(7, [3, 2]) == [(0, 3), (3, 6), (6, 7)]
    with pytest.raises(ValueError, match="single step"):
        large_tensors.time_segments(2, [11])


@pytest.mark.parametrize("compiled", [False, True])
def test_concat_array_of_an_empty_array_is_empty(compiled):
    def run():
        array = tf.TensorArray(tf.float32, size=0, dynamic_size=True, infer_shape=False,
                               element_shape=tf.TensorShape([None]))
        return large_tensors.concat_array(array)

    result = tf.function(run)() if compiled else run()
    assert result.shape == (0,) and result.dtype == tf.float32


def test_single_element_beyond_the_limit_is_rejected(small_limits):
    with pytest.raises(ValueError, match="single element"):
        large_tensors._chunk_bounds(2, 11)
    with pytest.raises(ValueError, match="would stack 12 elements"):
        large_tensors.require_stackable(4, 3, "A loop")
    large_tensors.require_stackable(None, 3, "A loop")


def _rollout(route):
    from test_precision_credit import make_cell
    from bmtk.simulator.dpointnet.cell_models.state_rnn import ExplicitStateRNN
    from bmtk.simulator.dpointnet.temporal_adjoint import TemporalAdjointRunner

    if route == "temporal_adjoint":
        cell = make_cell("nest", temporal_gradient_precision="float32", return_voltage_sequences=True)
        layer = TemporalAdjointRunner(cell, chunk_size=3)
    else:
        cell = make_cell("nest", selective=False, use_direct_state_rnn_loop=True)
        rnn = ExplicitStateRNN(cell, return_sequences=True, return_state=True)
        layer = lambda x, state: (rnn(x, initial_state=list(state))[0], None)
    state = cell.zero_state(2, cell.compute_dtype)
    x = tf.ones((2, 30, 2), tf.float32) * 0.7
    weights = cell.inputs["drive"]["input_weight_values"]

    @tf.function
    def evaluate():
        with tf.GradientTape() as tape:
            tape.watch(x)
            output, _ = layer(x, state)
            flat = [tf.cast(value, tf.float32) for value in tf.nest.flatten(output)]
            loss = tf.add_n([tf.reduce_sum(tf.square(value - 0.25)) for value in flat])
        return flat, tape.gradient(loss, [x, weights])

    return evaluate()


# Limits below the full-sequence results (30 steps x 2 batch x 2 neurons and wider) but,
# for the temporal adjoint, above its dynamically sized 3-step chunk records.
@pytest.mark.parametrize("route, limit", [("direct_state_loop", 8), ("temporal_adjoint", 100)])
def test_rollout_values_and_gradients_unchanged_by_chunked_assembly(monkeypatch, route, limit):
    expected = _rollout(route)
    monkeypatch.setattr(large_tensors, "MAX_ELEMENTS", limit)
    monkeypatch.setattr(large_tensors, "MAX_INPUTS", 3)
    calls = []
    chunk_bounds, time_segments = large_tensors._chunk_bounds, large_tensors.time_segments
    monkeypatch.setattr(large_tensors, "_chunk_bounds", lambda *a: calls.append(a) or chunk_bounds(*a))

    def recorded_segments(*args):
        bounds = time_segments(*args)
        if len(bounds) > 1:
            calls.append(bounds)
        return bounds

    monkeypatch.setattr(large_tensors, "time_segments", recorded_segments)
    actual = _rollout(route)
    assert calls, "neither segmented loops nor chunked stacks were used"
    for got, want in zip(actual[0], expected[0]):
        np.testing.assert_array_equal(got.numpy(), want.numpy())
    # Separate segment loops may sum per-step weight-gradient contributions in another order.
    for got, want in zip(actual[1], expected[1]):
        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-6, atol=0)


@pytest.mark.skipif(
    os.environ.get("BMTK_RUN_LARGE_GPU_TESTS") != "1" or not tf.config.list_physical_devices("GPU"),
    reason="Needs BMTK_RUN_LARGE_GPU_TESTS=1 and a GPU with about 14 GB free.",
)
def test_stack_list_beyond_two_to_the_31_on_gpu():
    """TensorFlow's own TensorListStack loses this result on the GPU (TF 2.21); the helper must not."""
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:  # already initialized by an earlier test
            pass
    steps, neurons = 480, 4_659_589  # 2,236,602,720 float16 elements
    hot = (np.arange(steps) * 7919) % neurons
    with tf.device("/GPU:0"):
        shape = tf.constant([1, neurons], tf.int32)
        handle = tf.raw_ops.EmptyTensorList(element_shape=shape, max_num_elements=-1, element_dtype=tf.float16)
        for t in range(steps):
            row = tf.scatter_nd([[0, int(hot[t])]], tf.ones([1], tf.float16), [1, neurons])
            handle = tf.raw_ops.TensorListPushBack(input_handle=handle, tensor=row)
        stacked = large_tensors.stack_list(handle, (1, neurons), tf.float16, length=steps, list_shape=shape)
        del handle
        assert "GPU" in stacked.device
        for t in (0, 1, steps // 2, steps - 2, steps - 1):
            nonzero = np.flatnonzero(stacked[t].numpy())
            assert nonzero.tolist() == [hot[t]], t
