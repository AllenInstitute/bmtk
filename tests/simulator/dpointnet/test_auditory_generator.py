"""Independent convolution, sampling, gradient, and normal input-path checks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
from bmtk.simulator.dpointnet.input_modules import InputModules
from bmtk.simulator.dpointnet.input_modules.auditory_generator import (
    AuditoryFilterBank,
    AuditoryGenerator,
)
from bmtk.simulator.dpointnet.id_maps import TFIDMap
from bmtk.simulator.dpointnet.data_iterator import DataIterator
from bmtk.simulator.dpointnet.rnn_model import RNN


def nodes():
    return [
        dict(
            node_id=i,
            y=2.0 + i / 2,
            t_mod_freq=30.0 + i * 10,
            sp_mod_freq=0.5,
            sigma_f=0.8,
            b_t=4.0,
            order_t=2,
            psi=0.3,
            direction=1,
            amplitude=12.0,
            delay=15.0,
            spont_fr=5.0,
        )
        for i in range(3)
    ]


def bank(**kwargs):
    return AuditoryFilterBank(nodes(), np.linspace(0, 6, 13), 80, **kwargs)


@pytest.mark.parametrize("padding", ["edge", "zero"])
@pytest.mark.parametrize("dt_ms", [0.5, 1.0, 2.0])
def test_fft_matches_direct_causal_convolution(padding, dt_ms):
    b = bank(padding=padding, dt_ms=dt_ms, dtype=tf.float64, filter_batch_size=2)
    x = np.random.default_rng(31).normal(size=(2, 111, 13))
    reference = np.zeros((2, 111, 3))
    for j, (rows, lags, values) in enumerate(b.kernels):
        for t in range(111):
            indices = t - lags
            terms = x[:, np.maximum(indices, 0), rows] * values
            if padding == "zero":
                terms[:, indices < 0] = 0
            reference[:, t, j] = terms.sum(axis=1) * dt_ms
    reference = np.maximum(reference + 5.0, 0.0)
    np.testing.assert_allclose(b.rates(x), reference, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(tf.function(b.rates)(x[0]), reference[0], atol=1e-10)


def test_directional_derivative_in_graph():
    b = bank(dtype=tf.float64)
    x = tf.constant(np.random.default_rng(7).normal(0, 0.1, (100, 13)))
    direction = tf.constant(np.random.default_rng(8).normal(size=(100, 13)))

    @tf.function
    def value_and_grad(x):
        with tf.GradientTape() as tape:
            tape.watch(x)
            value = tf.reduce_sum(tf.square(b.rates(x)[40:70, 1]))
        return value, tape.gradient(value, x)

    value, grad = value_and_grad(x)
    eps = 1e-5
    numerical = (
        value_and_grad(x + eps * direction)[0] - value_and_grad(x - eps * direction)[0]
    ) / (2 * eps)
    analytic = tf.reduce_sum(grad * direction)
    assert tf.reduce_any(grad != 0)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-7, atol=1e-7)
    # No future stimulus may affect this response window.
    np.testing.assert_allclose(grad[70:], 0, atol=1e-12)


@pytest.mark.parametrize("counts", [False, True])
def test_seed_statistics_and_explicit_surrogate(counts):
    b = bank()
    rates = tf.Variable(tf.fill((100000, 1), 180.0))
    with tf.GradientTape(persistent=True) as tape:
        discrete = b.sample(rates, [14, 5], count_spikes=counts)
        surrogate = b.sample(rates, [14, 5], count_spikes=counts, surrogate=True)
        loss0, loss1 = tf.reduce_sum(discrete), tf.reduce_sum(surrogate)
    np.testing.assert_array_equal(discrete, surrogate)
    np.testing.assert_array_equal(
        discrete, b.sample(rates, [14, 5], count_spikes=counts)
    )
    assert np.any(discrete != b.sample(rates, [14, 6], count_spikes=counts))
    mean = 0.18 if counts else -np.expm1(-0.18)
    variance = mean if counts else mean * (1 - mean)
    assert abs(float(tf.reduce_mean(discrete)) - mean) < 5 * np.sqrt(variance / 100000)
    assert tape.gradient(loss0, rates) is None
    np.testing.assert_allclose(
        tape.gradient(loss1, rates),
        0.001 if counts else 0.001 * np.exp(-0.18),
        rtol=1e-6,
    )


def module_fixture(tmp_path, cache=True):
    # Deliberately shuffled, noncontiguous IDs; output must follow TF IDs.
    pop = "auditory_test"
    TFIDMap().reset()
    TFIDMap().add_bmtk_ids(pop, np.array([9, 2, 17]), "input")
    rows = nodes()
    for row, nid in zip(rows, [9, 2, 17]):
        row["node_id"] = nid
    path = tmp_path / "filters.json"
    path.write_text(json.dumps(rows[::-1]))
    x = np.random.default_rng(31).uniform(-1, 1, (140, 13)).astype(np.float32)
    spec = tmp_path / "stimulus.npz"
    np.savez(spec, spectrogram=x, frequencies=np.linspace(0, 6, 13), dt_ms=1.0)
    network = SimpleNamespace(name=pop, population_name=pop, n_nodes=3, options={})
    rnn = SimpleNamespace(
        default_seed=321,
        dt=1.0,
        input_modules={},
        get_input_network=lambda name: network,
    )
    config = {
        "aud": dict(
            node_set=pop,
            input="spikes",
            module="auditory_generator",
            stimuli=[str(spec)],
            filters_file=str(path),
            kernel_duration_ms=80,
            window_starts=[0, 40],
            cache_rates=cache,
        )
    }
    mod = RNN.parse_input_mods_from_config(rnn, config)[0][1]
    return mod, x


@pytest.mark.parametrize("cache", [False, True])
def test_config_registration_batch_repeats_and_overlapping_windows(tmp_path, cache):
    mod, x = module_fixture(tmp_path, cache)
    assert (
        InputModules().get_module("spikes", "auditory_generator") is AuditoryGenerator
    )
    reference = bank().rates(x)
    np.testing.assert_allclose(mod.bank.rates(x), reference, atol=1e-5)
    ds = list(mod.create_generator(100).take(4))
    # Same realization across overlapping windows; next repeat is independent.
    np.testing.assert_array_equal(ds[0][0][40:], ds[1][0][:60])
    assert ds[2][1]["repeat_index"][0] == 1
    iterator = DataIterator([mod], 2, 100, [mod.population_name])
    try:
        batched, metadata = iterator.next_spikes()
        np.testing.assert_array_equal(batched, np.stack([ds[0][0], ds[1][0]]))
    finally:
        iterator.close()
    with pytest.raises(ValueError, match="extends beyond"):
        mod.create_generator(141)
    with pytest.raises(ValueError, match="dt"):
        mod.create_generator(100, dt=2)


def test_invalid_grids_and_rates():
    with pytest.raises(ValueError, match="increasing"):
        AuditoryFilterBank(nodes(), [2, 1], 100)
    with pytest.raises(ValueError, match="padding"):
        bank(padding="reflect")
    with pytest.raises(tf.errors.InvalidArgumentError):
        bank().rates(np.full((100, 13), np.nan, np.float32))
    with pytest.raises(tf.errors.InvalidArgumentError):
        bank().sample([-1.0], [1, 2])


def test_differentiable_projection_is_explicit(tmp_path):
    mod, _ = module_fixture(tmp_path)
    assert mod.input_network.options["input_type"] == "spikes"
    # Opt-in uses the existing differentiable sparse projection, retaining spike output.
    network = mod.input_network
    AuditoryGenerator(
        mod.rnn,
        "grad",
        network,
        [str(tmp_path / "stimulus.npz")],
        80,
        filters_file=str(tmp_path / "filters.json"),
        differentiable_projection=True,
    )
    assert network.options["input_type"] == "current"


def test_filter_identity_mismatch_rejected(tmp_path):
    mod, _ = module_fixture(tmp_path)
    path = tmp_path / "filters.json"
    rows = json.loads(path.read_text())
    rows[0]["node_id"] = rows[1]["node_id"]
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="uniquely match"):
        AuditoryGenerator(
            mod.rnn,
            "bad",
            mod.input_network,
            [str(tmp_path / "stimulus.npz")],
            80,
            filters_file=str(path),
        )
