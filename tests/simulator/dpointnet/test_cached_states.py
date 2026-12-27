import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

from bmtk.simulator.dpointnet.state_modules.cached_states import CachedInitState


def test_load_pkl_reads_state_without_modifying_cache(tmp_path):
    cache_path = tmp_path / "initial_state.pkl"
    expected = (np.array([[1.0, 2.0]], dtype=np.float32),)
    cache_path.write_bytes(pickle.dumps(expected))
    original_bytes = cache_path.read_bytes()

    actual = CachedInitState._load_pkl(cache_path, rnn=None)

    np.testing.assert_array_equal(actual[0], expected[0])
    assert cache_path.read_bytes() == original_bytes


class TwoStateCell:
    def zero_state(self, batch_size, dtype, with_names=False):
        state = (tf.zeros((batch_size, 3), dtype), tf.zeros((batch_size,), tf.int32))
        return (state, ["v0", "noise_step0"]) if with_names else state


@pytest.mark.parametrize("file_type", ["npz", "pkl"])
def test_get_state_returns_tensors(tmp_path, file_type):
    voltage = np.arange(6, dtype=np.float32).reshape(2, 3)
    noise_step = np.array([4, 5], dtype=np.int32)
    cache_path = tmp_path / f"initial_state.{file_type}"
    if file_type == "npz":
        np.savez(cache_path, v0=voltage, noise_step0=noise_step)
    else:
        cache_path.write_bytes(pickle.dumps((voltage, noise_step)))
    rnn = SimpleNamespace(cell=TwoStateCell(), batch_size=2, dtype=tf.float32)

    state = CachedInitState(str(cache_path), file_type=file_type).get_state(rnn=rnn)

    assert all(isinstance(value, tf.Tensor) for value in state)
    assert [value.dtype for value in state] == [tf.float32, tf.int32]
    np.testing.assert_array_equal(state[0], voltage)
    np.testing.assert_array_equal(state[1], noise_step)
