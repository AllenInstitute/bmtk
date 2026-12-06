"""Independent convolution, sampling, gradient, and normal input-path checks."""
import json
import importlib.util
from pathlib import Path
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
from bmtk.simulator.dpointnet.network_adaptor import NetworkAdaptor


@pytest.fixture(autouse=True)
def isolated_id_map(monkeypatch):
    monkeypatch.setattr(TFIDMap, "_tf_id_map_instance", None)
    monkeypatch.setattr(TFIDMap, "_initialized", False)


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


def module_fixture(tmp_path, cache=True, gradient=False, **options):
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
    class InputNetwork(NetworkAdaptor):
        @property
        def n_nodes(self):
            return 3

    network = InputNetwork(pop, "input")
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
            differentiable_projection=gradient,
        )
    }
    config["aud"].update(options)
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


def another_module(mod, tmp_path, **kwargs):
    return AuditoryGenerator(
        mod.rnn,
        "other",
        mod.input_network,
        [str(tmp_path / "stimulus.npz")],
        80,
        filters_file=str(tmp_path / "filters.json"),
        **kwargs,
    )


@pytest.mark.parametrize("gradient", [False, True])
def test_population_projection_agreement_and_conflict(tmp_path, gradient):
    mod, _ = module_fixture(tmp_path, gradient=gradient)
    expected = {"input_type": "current"} if gradient else {}
    assert mod.input_network.options == expected
    another_module(mod, tmp_path, differentiable_projection=gradient)
    with pytest.raises(ValueError, match="'aud' and 'other' disagree"):
        another_module(mod, tmp_path, differentiable_projection=not gradient)
    assert mod.input_network.options == expected


@pytest.mark.parametrize("gradient", [False, True])
def test_projection_rejects_existing_option_and_built_model(tmp_path, gradient):
    mod, _ = module_fixture(tmp_path, gradient=gradient)
    mod.input_network.options["input_type"] = "spikes" if gradient else "current"
    with pytest.raises(ValueError, match="already has input_type"):
        another_module(mod, tmp_path, differentiable_projection=gradient)
    mod.rnn._model_built = True
    with pytest.raises(ValueError, match="before building"):
        another_module(mod, tmp_path, differentiable_projection=gradient)


@pytest.mark.parametrize("seed", [-1, 2.5, "42", True])
def test_seed_rejected_at_construction(tmp_path, seed):
    mod, _ = module_fixture(tmp_path)
    with pytest.raises(ValueError, match="nonnegative integer"):
        another_module(mod, tmp_path, seed=seed)


@pytest.mark.parametrize(
    "field,value", [("direction", "up"), ("psi", "pi/2"), ("sigma_f", None)]
)
def test_legacy_parameter_formats_fail_clearly(field, value):
    rows = nodes()
    rows[0][field] = value
    with pytest.raises(ValueError, match="explicit numeric wavelet parameters"):
        AuditoryFilterBank(rows, np.linspace(0, 6, 13), 80)


def test_multiple_stimuli_counts_and_sonata_route(tmp_path):
    import pandas as pd

    mod, _ = module_fixture(tmp_path)
    rows = json.loads((tmp_path / "filters.json").read_text())
    for row in rows:
        row["spont_fr"] = 900.0
    (tmp_path / "filters.json").write_text(json.dumps(rows))
    mod.input_network.get_nodes_df = lambda: pd.DataFrame(rows).set_index("node_id")
    spec2 = tmp_path / "second.npz"
    np.savez(
        spec2,
        spectrogram=np.zeros((180, 13), np.float32),
        frequencies=np.linspace(0, 6, 13),
        dt_ms=1.0,
    )
    args = dict(
        stimuli=[str(tmp_path / "stimulus.npz"), str(spec2)],
        kernel_duration_ms=80,
        count_spikes=True,
        window_starts=[0, 40],
        seed=321,  # Explicit seeds share draws across differently named modules.
    )
    cached = AuditoryGenerator(mod.rnn, "sonata", mod.input_network, **args)
    uncached = AuditoryGenerator(
        mod.rnn,
        "json",
        mod.input_network,
        filters_file=str(tmp_path / "filters.json"),
        cache_rates=False,
        **args,
    )
    samples = list(cached.create_generator(100).take(8))
    other = list(uncached.create_generator(100).take(8))
    metadata = [
        (
            int(m["stimulus_index"][0]),
            int(m["repeat_index"][0]),
            int(m["window_start"][0]),
        )
        for _, m in samples
    ]
    assert metadata == [(s, r, w) for r in range(2) for s in range(2) for w in (0, 40)]
    for index, ((a, _), (b, _)) in enumerate(zip(samples, other)):
        np.testing.assert_array_equal(a, b)
        if index % 2 == 0:
            np.testing.assert_array_equal(a[40:], samples[index + 1][0][:60])
    assert not np.array_equal(samples[0][0], samples[4][0])
    np.testing.assert_array_equal(
        next(iter(cached.create_generator(100)))[0], samples[0][0]
    )
    with pytest.raises(ValueError, match="extends beyond"):
        cached.create_generator(141)
    iterator = DataIterator([cached], 2, 100, [mod.population_name])
    try:
        batch, _ = iterator.next_spikes()
        assert batch.dtype == tf.float32
        assert np.max(batch) > 1
        np.testing.assert_array_equal(batch, np.stack([samples[0][0], samples[1][0]]))
    finally:
        iterator.close()


def example_config(tmp_path, gradient=False):
    # Exercise the public configuration example in CI, including SONATA loading.
    path = (
        Path(__file__).resolve().parents[3]
        / "examples/dpointnet_auditory/run_auditory.py"
    )
    spec = importlib.util.spec_from_file_location("auditory_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example.prepare(tmp_path, gradient=gradient)


@pytest.mark.parametrize("gradient", [False, True])
def test_separate_training_and_inference_projection_conflict(tmp_path, gradient):
    from bmtk.simulator.dpointnet import Config

    path = example_config(tmp_path, gradient)
    config = json.loads(path.read_text())
    inference = dict(config["inputs"]["auditory_train"])
    inference["differentiable_projection"] = not gradient
    config["inference"]["inputs"] = {"audio_inference": inference}
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="'auditory_train' and 'audio_inference' disagree"):
        RNN.from_config(Config.from_json(str(path)))


def test_glif_sensitivity_and_projection_forward_equivalence(tmp_path, monkeypatch):
    from bmtk.simulator.dpointnet import Config

    results, weights, batches = [], None, None
    for gradient in (False, True):
        monkeypatch.setattr(TFIDMap, "_tf_id_map_instance", None)
        monkeypatch.setattr(TFIDMap, "_initialized", False)
        path = example_config(tmp_path / str(gradient), gradient)
        rnn = RNN.from_config(Config.from_json(str(path)))
        try:
            rnn.build()
            if weights is None:
                weights = rnn.model.get_weights()
            else:
                rnn.model.set_weights(weights)
            mod = rnn.input_modules["auditory_train"]
            x = tf.convert_to_tensor(mod.spectrograms[0])
            with tf.GradientTape() as tape:
                tape.watch(x)
                draw = mod.bank.sample(mod.bank.rates(x), [42, 0], surrogate=True)
                binary = tf.stack([draw[:120], draw[60:180]])
                output = rnn.run_extractor(binary, rnn.cell.zero_state(2, tf.float32))
                response = tf.reduce_sum(output[0][0][:, 60:120, 0])
            derivative = tape.gradient(response, x)
            if gradient:
                assert derivative is not None
                assert np.isfinite(derivative).all()
                assert np.linalg.norm(derivative) > 0
            else:
                assert derivative is None
            if batches is None:
                batches = [
                    binary.numpy(),
                    np.random.default_rng(5)
                    .poisson(0.6, binary.shape)
                    .astype(np.float32),
                ]
            outputs = []
            for batch in batches:
                output = rnn.run_extractor(
                    tf.constant(batch), rnn.cell.zero_state(2, tf.float32)
                )
                outputs.append([np.asarray(t) for t in tf.nest.flatten(output)])
            results.append(outputs)
        finally:
            rnn.cleanup()
    for kind, (ordinary, continuous) in enumerate(zip(*results)):
        for index, (a, b) in enumerate(zip(ordinary, continuous)):
            if kind == 0 or index == 0:  # binary outputs and all spike counts
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-6)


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


@pytest.mark.parametrize("node_id", [17.9, -0.5, -1, 17.0, "17", True, None, float("nan"), float("inf")])
def test_filter_ids_reject_nonintegers_before_conversion(tmp_path, node_id):
    mod, _ = module_fixture(tmp_path)
    path = tmp_path / "filters.json"
    rows = json.loads(path.read_text())
    rows[0]["node_id"] = node_id
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="node_id=.*nonnegative integer"):
        another_module(mod, tmp_path)


@pytest.mark.parametrize("module", ["spikes_files", "random"])
@pytest.mark.parametrize("auditory_first", [False, True])
def test_nonauditory_projection_conflict(tmp_path, module, auditory_first):
    from bmtk.simulator.dpointnet import Config

    path = example_config(tmp_path, gradient=True)
    config = json.loads(path.read_text())
    other = dict(node_set="virts", input="spikes", module=module)
    if module == "spikes_files":
        # Construction expands paths; projection validation must fail before
        # any file is read or a model is built.
        spikes = tmp_path / "unused_spikes.h5"
        spikes.touch()
        other["spikes_paths"] = str(spikes)
    else:
        other["firing_rate"] = 10.0
    if auditory_first:
        config["inference"]["inputs"] = {"other": other}
    else:
        audio = config["inputs"].pop("auditory_train")
        config["inputs"] = {"other": other, "auditory_train": audio}
        config["inference"]["inputs"] = ["auditory_train"]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="(?:final input_type|already has input_type)"):
        RNN.from_config(Config.from_json(str(path)))


def test_projection_rechecked_before_model_build(tmp_path):
    from bmtk.simulator.dpointnet import Config

    rnn = RNN.from_config(Config.from_json(str(example_config(tmp_path, gradient=True))))
    try:
        rnn.get_input_network("virts").options["input_type"] = "spikes"
        with pytest.raises(ValueError, match="'auditory_train'.*final input_type"):
            rnn.build()
        assert not rnn._model_built
    finally:
        rnn.cleanup()


def test_default_seed_is_stable_and_distinct_by_module_name(tmp_path):
    mod, _ = module_fixture(tmp_path)
    other = another_module(mod, tmp_path)
    rebuilt = another_module(mod, tmp_path)
    assert mod.seed != other.seed
    assert other.seed == rebuilt.seed
    a = next(iter(mod.create_generator(100)))[0]
    b = next(iter(other.create_generator(100)))[0]
    np.testing.assert_array_equal(b, next(iter(rebuilt.create_generator(100)))[0])
    assert not np.array_equal(a, b)
    explicit = another_module(mod, tmp_path, seed=mod.seed, window_starts=[0, 40])
    assert explicit.seed == mod.seed
    np.testing.assert_array_equal(a, next(iter(explicit.create_generator(100)))[0])


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("counts", [False, True])
def test_shuffle_preserves_draws_coverage_and_overlapping_windows(tmp_path, cache, counts):
    mod, _ = module_fixture(tmp_path, cache=cache, count_spikes=counts, seed=42)
    path = tmp_path / "second.npz"
    np.savez(path, spectrogram=mod.spectrograms[0] * 0.5,
             frequencies=mod.frequencies, dt_ms=1.0)
    args = dict(
        stimuli=[str(tmp_path / "stimulus.npz"), str(path)],
        filters_file=str(tmp_path / "filters.json"), kernel_duration_ms=80,
        window_starts=[0, 20, 40], cache_rates=cache, count_spikes=counts, seed=42,
    )
    ordered = AuditoryGenerator(mod.rnn, "ordered", mod.input_network, **args)
    shuffled = AuditoryGenerator(mod.rnn, "shuffled", mod.input_network, shuffle=True, **args)

    def collect(generator):
        samples = list(generator.create_generator(100).take(18))
        keys = [tuple(int(m[k][0]) for k in ("repeat_index", "stimulus_index", "window_start"))
                for _, m in samples]
        return keys, {key: np.asarray(sample[0]) for key, sample in zip(keys, samples)}

    keys, expected = collect(ordered)
    permuted, actual = collect(shuffled)
    replayed, replay = collect(shuffled)
    assert keys != permuted
    assert permuted == replayed
    assert len(actual) == 18 and set(keys) == set(permuted)
    assert [key[1:] for key in permuted[:6]] != [key[1:] for key in permuted[6:12]]
    for repeat in range(3):
        assert {key[0] for key in permuted[repeat * 6 : (repeat + 1) * 6]} == {repeat}
        for stimulus in range(2):
            np.testing.assert_array_equal(actual[repeat, stimulus, 0][40:],
                                          actual[repeat, stimulus, 40][:60])
    for key in keys:
        np.testing.assert_array_equal(expected[key], actual[key])
        np.testing.assert_array_equal(actual[key], replay[key])


@pytest.mark.parametrize("shuffle", ["true", 1, None])
def test_shuffle_requires_boolean(tmp_path, shuffle):
    with pytest.raises(ValueError, match="shuffle must be a boolean"):
        module_fixture(tmp_path, shuffle=shuffle)
