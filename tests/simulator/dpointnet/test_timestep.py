"""``run.dt`` is the one timestep: the cell and every generated input use it."""

import copy
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from bmtk.simulator import dpointnet
from bmtk.simulator.dpointnet.data_iterator import DataIterator
from bmtk.simulator.dpointnet.input_modules import InputsGeneratorMod
from test_nest_dynamics import make_cell
from test_precision_credit import make_cell as make_cell_spec

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "dpointnet_all2all"


@pytest.fixture
def build(tmp_path):
    if not (EXAMPLE / "network" / "glifs_nodes.h5").exists():
        pytest.skip("dpointnet_all2all example network not available")
    base = json.loads((EXAMPLE / "config.inference.json").read_text())
    base["manifest"].update({"$BASE_DIR": str(EXAMPLE), "$OUTPUT_DIR": str(tmp_path / "output")})
    base["rnn_cell_params"].pop("hard_reset", None)
    policy = tf.keras.mixed_precision.global_policy()

    def make(dt, mode="nest", duration=100.0, batch=2, module="poisson_spikes", cell=(), inputs=()):
        config = copy.deepcopy(base)
        config["run"].update(dt=dt, seq_len=int(round(duration / dt)), batch_size=batch)
        config["rnn_cell_params"].update(dict(cell), dynamics_mode=mode)
        config["inputs"]["rand_inputs"].update(dict(inputs), module=module)
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        dpointnet.reset()
        rnn = dpointnet.RNN.from_config(dpointnet.Config.from_json(str(path)))
        rnn.build()
        return rnn

    yield make
    dpointnet.reset()
    tf.keras.mixed_precision.set_global_policy(policy)


@pytest.mark.parametrize("mode", ["nest", "legacy"])
def test_response_in_milliseconds_does_not_depend_on_the_timestep(build, mode):
    """Sample 0 gets no input, sample 1 one spike at 10 ms, the others a 15-Hz drive."""
    rng = np.random.default_rng(3)
    duration, batch, events = 120.0, 6, [(1, 0, 10.0)]
    peaks, times, counts = [], [], []
    for dt in (1.0, 0.25):
        rnn = build(dt, mode, duration, batch)
        assert float(rnn.cell._dt) == dt
        n_inputs = rnn.get_network("virts").n_nodes
        if dt == 1.0:
            events += [(b, i, t) for b in range(2, batch) for i in range(n_inputs)
                       for t in rng.uniform(0, duration, rng.poisson(0.015 * duration))]
        spikes = np.zeros((batch, int(round(duration / dt)), n_inputs), np.float32)
        for sample, source, time in events:
            spikes[sample, int(time / dt), source] += 1
        outputs = rnn.run_inference(spikes=tf.constant(spikes))._extractor_results[0]
        fired, voltages = np.asarray(outputs[0]), np.asarray(outputs[1])
        response = voltages[1] - voltages[0]
        neuron = np.abs(response).max(axis=0).argmax()
        step = np.abs(response[:, neuron]).argmax()
        peaks.append(response[step, neuron])
        times.append((step + 1) * dt - 10.0)
        counts.append(fired[2:].sum())
    np.testing.assert_allclose(peaks, peaks[0], rtol=0.05)
    np.testing.assert_allclose(times, times[0], atol=1.5)
    assert counts[0] > 200
    np.testing.assert_allclose(counts, counts[0], rtol=0.15)


@pytest.mark.parametrize("module", ["poisson_spikes", "bernoulli_spikes"])
@pytest.mark.parametrize("dt", [1.0, 0.25])
def test_generated_inputs_have_the_configured_rate(build, module, dt):
    duration, batch = 400.0, 8
    rnn = build(dt, duration=duration, batch=batch, module=module, inputs={"firing_rate": 20.0})
    spikes = np.asarray(rnn._inferences[0].data_itr.next_spikes()[0])
    expected = 20.0 * duration / 1000 * batch * spikes.shape[-1]
    assert abs(spikes.sum() - expected) < 5 * np.sqrt(expected)


def test_conflicting_timesteps_raise(build):
    assert float(build(0.5, cell={"dt": 0.5}).cell._dt) == 0.5
    with pytest.raises(ValueError, match="rnn_cell_params dt=1.0 ms differs from run.dt=0.5"):
        build(0.5, cell={"dt": 1.0})
    with pytest.raises(ValueError, match='Input "rand_inputs" dt=1.0 ms differs from run.dt=0.5'):
        build(0.5, inputs={"dt": 1.0})
    with pytest.raises(ValueError, match="run.dt must be finite and positive"):
        build(-1.0, duration=-10.0)


def test_custom_generators_receive_the_timestep_they_accept():
    seen = []

    class WithDt(InputsGeneratorMod):
        def create_generator(self, seq_len, dt=1.0):
            seen.append(dt)

    class WithoutDt(InputsGeneratorMod):
        def create_generator(self, seq_len):
            seen.append(None)

    def iterate(cls, dt):
        mod = cls(SimpleNamespace(dt=dt), "custom", SimpleNamespace(name="source"))
        DataIterator([mod], batch_size=1, seq_len=4).build()

    iterate(WithDt, 0.25)
    iterate(WithoutDt, 1.0)
    with pytest.warns(RuntimeWarning, match="takes no dt argument"):
        iterate(WithoutDt, 0.25)
    assert seen == [0.25, None, None]


@pytest.mark.parametrize("dt", [0.1, 0.25, 0.5, 0.8, 1.0, 2.0])
@pytest.mark.parametrize("delay, limit", [(1.3, 5), (2.4, 0), (2.5, 5), (4.6, 3), (0.3, 5)])
def test_legacy_delays_fit_the_spike_history(dt, delay, limit):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cell = make_cell(mode="legacy", dt=dt, recurrent_delay=delay, max_delay=limit)
    longest = max(delay, dt) if limit <= 0 else min(max(delay, dt), limit)
    expected = max(1, int(np.round(longest / dt)))
    sources = cell.recurrent_indices.numpy()[:, 1] // cell._n_neurons
    assert cell.max_delay == expected
    assert sources.max() == expected - 1
    if dt == 1.0:  # the result of the previous whole-millisecond rounding
        assert cell.max_delay == max(1, int(np.round(longest)))


@pytest.mark.parametrize("dt, delay, limit", [
    (0.1, 0.35, 0), (0.1, 0.95, 5), (0.1, 1.15, 0),  # halves that round apart in float32
    (1.0, 1.0, 0.4), (1.0, 1.0, 0.5), (1.0, 1.0, 0.6), (0.25, 1.0, 0.1),  # caps near half a step
    (0.1, 4.0, 0.15), (0.1, 4.0, 0.85), (0.1, 4.0, 1.45), (0.1, 4.0, 1.85),  # caps that are halves
    (1.0, 4.0, 1.49999999), (1.0, 4.0, 2.50000001),
])
def test_legacy_float32_delays_stay_inside_the_history(dt, delay, limit):
    import warnings
    from bmtk.simulator.dpointnet.cell_models.glif3_cell import GLIF3Cell
    from bmtk.simulator.dpointnet.compact_inference import prepare_recurrent

    network, inputs, params = make_cell_spec(mode="legacy", return_spec=True)
    delays = np.full(len(network["synapses"]["delays"]), delay, np.float32)
    network["synapses"]["delays"] = delays
    params = {key: value for key, value in params.items() if not key.startswith("use_")}
    params.update(dt=dt, max_delay=limit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cell = GLIF3Cell(network, inputs, **params)
    steps = cell.recurrent_indices.numpy()[:, 1] // cell._n_neurons
    assert steps.min() >= 0 and steps.max() == cell.max_delay - 1
    if dt == 1.0 and limit >= 0.5001:  # the previous result: the cap rounded to whole milliseconds
        assert cell.max_delay == int(np.round(limit))
    assert prepare_recurrent(network, params, dt, tf.float32, tf.float32).delay_steps == cell.max_delay


def test_float32_timestep_equals_its_decimal_value(build):
    from bmtk.simulator.dpointnet._options import require_run_timestep, timestep_ms

    assert timestep_ms(np.float32(0.1)) == 0.1 and timestep_ms(np.float64(0.1)) == 0.1
    assert timestep_ms(1) == 1 and timestep_ms(0.25) == 0.25
    require_run_timestep(0.1, np.float32(0.1), "x")
    assert dpointnet.RNN(seq_len=1, batch_size=1, dt=np.float32(0.1)).dt == 0.1


def test_conflict_is_found_for_modules_that_take_dt_themselves(build):
    from bmtk.simulator.dpointnet.input_modules import InputModules

    class TakesDt(InputsGeneratorMod):
        def __init__(self, rnn, name, input_network, dt=None, **kwargs):
            super().__init__(rnn, name, input_network, **kwargs)

        @staticmethod
        def module():
            return "takes_dt"

        @staticmethod
        def input_type():
            return "spikes"

    InputModules().add_module(TakesDt, module_name="takes_dt", overwrite=True)
    with pytest.raises(ValueError, match="differs from run.dt=0.5"):
        build(0.5, module="takes_dt", inputs={"dt": 1.0})


@pytest.mark.parametrize("dt", [0.25, 1.0])
def test_legacy_compact_inference_sizes_its_history_in_steps(dt):
    from bmtk.simulator.dpointnet.compact_inference import prepare_recurrent

    network, _, params = make_cell_spec(mode="legacy", return_spec=True)
    network["synapses"]["delays"] = np.full_like(network["synapses"]["delays"], 2.0)
    compact = prepare_recurrent(network, params, dt, tf.float32, tf.float32)
    assert compact.delay_steps == int(2.0 / dt)


def test_components_bound_to_one_millisecond_say_so():
    from bmtk.simulator.dpointnet.input_modules.lgn_generator import LGNGenerator
    from bmtk.simulator.dpointnet.loss_functions.orientation_selectivity_loss import OrientationSelectivityLoss
    from bmtk.simulator.dpointnet.loss_functions.spike_rate_distribution_target import SpikeRateDistributionTarget
    from bmtk.simulator.dpointnet.loss_functions.synchronization_loss import SynchronizationLoss

    rnn = SimpleNamespace(dt=0.5)
    for loss in (OrientationSelectivityLoss, SpikeRateDistributionTarget, SynchronizationLoss):
        with pytest.raises(ValueError, match=f"{loss.__name__} supports only run.dt=1.0 ms"):
            loss(rnn)
    with pytest.raises(ValueError, match="LGN generator supports only run.dt=1.0 ms"):
        LGNGenerator(rnn, "lgn", SimpleNamespace(name="lgn", population_name="lgn"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dt", [0.1, 0.25, 0.3, 1.0])
def test_spike_times_keep_their_timestep(dt, dtype):
    from bmtk.simulator.dpointnet.input_modules.spikes_files_generator import timestamp_steps

    steps = np.arange(30000)
    np.testing.assert_array_equal(timestamp_steps((steps * dt).astype(dtype), dt), steps)
    inside = ((steps[:3000] + 0.99) * dt).astype(dtype)
    np.testing.assert_array_equal(timestamp_steps(inside, dt), steps[:3000])


def test_off_grid_spike_times_are_not_moved():
    from bmtk.simulator.dpointnet.input_modules.spikes_files_generator import timestamp_steps

    np.testing.assert_array_equal(timestamp_steps(np.array([9.9999995, 10.0]), 1.0), [9, 10])
    np.testing.assert_array_equal(timestamp_steps(np.array([0.9999995, 1.0]), 0.1), [9, 10])


def test_representable_times_just_below_a_boundary_stay_in_their_step():
    from bmtk.simulator.dpointnet.input_modules.spikes_files_generator import timestamp_steps

    for dtype in (np.float32, np.float64):
        below = np.nextafter(np.asarray([100.0], dtype), dtype(0))
        np.testing.assert_array_equal(timestamp_steps(below, 1.0), [99])
        np.testing.assert_array_equal(timestamp_steps(below, 0.25), [399])


@pytest.mark.parametrize("dt", [0.05, 0.1, 0.3, 0.7, 1 / 3, 1 / 9, 1 / 60])
def test_float64_times_just_below_a_boundary_stay_in_their_step(dt):
    from bmtk.simulator.dpointnet.input_modules.spikes_files_generator import timestamp_steps

    steps = np.arange(1, 5000)
    exact = np.array([float(step * Fraction(dt).limit_denominator(10000)) for step in steps.tolist()])
    np.testing.assert_array_equal(timestamp_steps(exact, dt), steps)
    np.testing.assert_array_equal(timestamp_steps(steps * dt, dt), steps)
    below = np.nextafter(np.minimum(exact, steps * dt), 0.0)
    np.testing.assert_array_equal(timestamp_steps(below, dt), steps - 1)


def test_times_near_a_boundary_of_a_fractional_timestep_keep_their_step():
    from bmtk.simulator.dpointnet.input_modules.spikes_files_generator import timestamp_steps

    np.testing.assert_array_equal(timestamp_steps(np.array([0.1111111111]), 1 / 9), [0])
    np.testing.assert_array_equal(timestamp_steps(np.array([0.01666666668]), 1 / 60), [1])


def test_boundary_steps_keep_grid_and_off_grid_boundaries():
    from bmtk.simulator.dpointnet.tf_utils import boundary_step

    def first(milliseconds, dt):
        return boundary_step(tf.constant(milliseconds), dt).numpy()

    np.testing.assert_array_equal(first([21.0, 21.003, 10000.0, 10000.003], 1.0), [21, 22, 10000, 10001])
    for dt in (0.1, 0.25, 0.3, 0.7, 1.0):
        steps = np.arange(20000)
        np.testing.assert_array_equal(first((steps * dt).astype(np.float32), dt), steps)
        np.testing.assert_array_equal(first((steps * dt).astype(np.float64), dt), steps)
        np.testing.assert_array_equal(first(((steps + 0.5) * dt).astype(np.float32), dt), steps + 1)


def test_learning_rule_windows_use_the_run_timestep_under_float16():
    from bmtk.simulator.dpointnet.learning_rules.neuron_local import NeuronLocalThreeFactorLearningRule

    rule = object.__new__(NeuronLocalThreeFactorLearningRule)
    rule.rnn = SimpleNamespace(dt=0.1, _cell=SimpleNamespace(_dt=tf.constant(0.1, tf.float16)))
    assert rule._dt_ms == 0.1
    rule.rnn = SimpleNamespace(_cell=SimpleNamespace(_dt=0.25))
    assert rule._dt_ms == 0.25


@pytest.mark.parametrize("mode", ["nest", "legacy"])
def test_refractory_periods_longer_than_int16_raise(mode):
    dt = 0.001
    network, inputs, params = make_cell_spec(mode=mode, return_spec=True)
    params = {key: value for key, value in params.items() if not key.startswith("use_")}
    params["dt"] = dt
    network["node_params"] = dict(network["node_params"])
    t_ref = np.asarray(network["node_params"]["t_ref"], dtype=float)
    from bmtk.simulator.dpointnet.cell_models.glif3_cell import GLIF3Cell

    network["node_params"]["t_ref"] = np.full_like(t_ref, 40.0)
    with pytest.raises(ValueError, match="refractory period is 40000 steps"):
        GLIF3Cell(network, inputs, **params)
    network["node_params"]["t_ref"] = np.full_like(t_ref, 5.5)
    assert GLIF3Cell(network, inputs, **params).t_ref_steps.numpy().max() == 5500


def test_one_step_float32_input_delay_is_accepted_in_nest_mode():
    from bmtk.simulator.dpointnet.cell_models.glif3_cell import GLIF3Cell

    network, inputs, params = make_cell_spec(mode="nest", return_spec=True)
    params = {key: value for key, value in params.items() if not key.startswith("use_")}
    params["dt"] = 0.7
    source = next(iter(inputs.values()))
    source["delays"] = np.full(len(source["indices"]), 0.7, np.float32)
    assert float(source["delays"][0]) < 0.7
    GLIF3Cell(network, inputs, **params)
    source["delays"] = np.full(len(source["indices"]), 0.6, np.float32)
    with pytest.raises(ValueError, match="at least one timestep"):
        GLIF3Cell(network, inputs, **params)


def test_bernoulli_rate_above_one_spike_per_step_raises(build):
    with pytest.raises(ValueError, match="needs more than one spike per 5.0-ms step"):
        build(5.0, "legacy", module="bernoulli_spikes", inputs={"firing_rate": 250.0})._inferences[0].data_itr.next_spikes()


def test_partition_caps_remote_delays_like_local_ones():
    from bmtk.simulator.dpointnet.cell_models.nest_dynamics import (
        cap_delays_ms, recurrent_delay_steps, time_steps,
    )

    for dt, limit in ((0.1, 1.00050001), (0.1, 0.85), (0.7, 2.0), (1.0, 2.5)):
        delays = np.float32([0.05, 0.7, 1.0, 1.05, 2.0, 2.4, 4.0])
        local, _ = recurrent_delay_steps(delays, limit, dt, "nest")
        np.testing.assert_array_equal(time_steps(cap_delays_ms(delays, limit, dt), dt), local)


@pytest.mark.parametrize("dt", [0.1, 0.25, 0.7, 1.0])
def test_delayed_association_window_starts_and_ends_on_its_step(dt):
    from bmtk.simulator.dpointnet.loss_functions.delayed_association import population_rate_logits

    cue, delay, window = 5, 4, 3  # timesteps
    spikes = np.zeros((1, 20, 2), np.float32)
    spikes[0, :, 1] = 1.0
    logits = population_rate_logits(
        tf.constant(spikes), [delay * dt], dt, cue * dt, window * dt, [0], [1], 1.0)
    np.testing.assert_allclose(logits, [window / (window * dt / 1000)], rtol=1e-5)


def test_sonata_spike_file_uses_the_run_timestep(tmp_path):
    import h5py
    from bmtk.simulator.dpointnet.input_modules.spikes_files_generator import SpikesFilesGenerator

    steps = np.arange(1, 100)
    path = tmp_path / "spikes.h5"
    with h5py.File(path, "w") as handle:
        handle["spikes/source/node_ids"] = steps % 5
        handle["spikes/source/timestamps"] = (steps / 10).astype(np.float32)
    network = SimpleNamespace(name="source", population_name="source", n_nodes=5, options={})
    mod = SpikesFilesGenerator(SimpleNamespace(dt=0.1), "files", network, str(path))
    iterator = DataIterator([mod], batch_size=1, seq_len=100)
    spikes = iterator.next_spikes()[0]
    spikes = np.asarray(spikes[0] if isinstance(spikes, (list, tuple)) else spikes)[0]
    np.testing.assert_array_equal(np.nonzero(spikes.any(axis=1))[0], steps)
