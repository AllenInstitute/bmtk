"""Redistributable synthetic auditory input + ordinary DPointNet training smoke.

Run from repository root:
  python examples/dpointnet_auditory/run_auditory.py --output-dir /tmp/auditory-demo
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import tensorflow as tf
import bmtk
from bmtk.builder import NetworkBuilder
from bmtk.simulator import dpointnet
from bmtk.simulator.dpointnet.data_iterator import DataIterator


def prepare(output, gradient=False, nodes=None, spectrogram=None, frequencies=None):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    reference = root / "examples/dpointnet_all2all"
    network = output / "network"
    recurrent = NetworkBuilder("glifs")
    recurrent.add_nodes(
        N=8,
        ei="e",
        pop_name="e4Nr5a1",
        model_type="point_neuron",
        model_template="glif_psc_double_alpha",
        dynamics_params="354833767_glif_lif_asc_config.json",
    )
    recurrent.add_edges(
        connection_rule=lambda s, t: int(s.node_id != t.node_id),
        syn_weight=1.0,
        dynamics_params="glif_e2e.json",
        model_template="static_synapse",
        delay=2.0,
    )
    recurrent.build()
    recurrent.save(str(network))
    afferents = NetworkBuilder("virts")
    afferents.add_nodes(
        N=12 if nodes is None else len(nodes), model_type="virtual", ei="e"
    )
    afferents.add_edges(
        target=recurrent.nodes(),
        connection_rule=1,
        syn_weight=250.0,
        dynamics_params="virt_e2e.json",
        model_template="static_synapse",
        delay=2.0,
    )
    afferents.build()
    afferents.save(str(network))
    nodes = (
        nodes
        if nodes is not None
        else [
            dict(
                node_id=i,
                y=1.0 + i * 0.4,
                t_mod_freq=10.0 + i * 3,
                sp_mod_freq=0.5,
                sigma_f=0.7,
                b_t=4.0,
                order_t=2,
                psi=0.3,
                direction=1,
                amplitude=80.0,
                delay=5.0,
                spont_fr=15.0,
            )
            for i in range(12)
        ]
    )
    (output / "filters.json").write_text(json.dumps(nodes, indent=2))
    t, f = np.arange(240)[:, None] / 1000.0, np.linspace(0, 6, 25)[None, :]
    x = (
        (np.sin(2 * np.pi * 12 * t + f) * np.exp(-(((f - 3) / 2) ** 2))).astype(
            np.float32
        )
        if spectrogram is None
        else spectrogram
    )
    frequencies = f.ravel() if frequencies is None else frequencies
    np.savez(output / "stimulus.npz", spectrogram=x, frequencies=frequencies, dt_ms=1.0)
    config = json.loads((reference / "config.train.json").read_text())
    config["manifest"] = {
        "$BASE_DIR": str(output),
        "$NETWORK_DIR": str(network),
        "$MODELS_DIR": str(reference / "components"),
        "$OUTPUT_DIR": str(output / "output"),
    }
    config["run"].update(seq_len=120, batch_size=2)
    config["rnn_cell_params"]["acceleration_profile"] = "compatibility_v1"
    config["inputs"] = {
        "auditory_train": dict(
            node_set="virts",
            input="spikes",
            module="auditory_generator",
            stimuli=[str(output / "stimulus.npz")],
            filters_file=str(output / "filters.json"),
            kernel_duration_ms=float(len(x)),
            seed=42,
            shuffle=True,
            window_starts=[0, 60],
            differentiable_projection=gradient,
        )
    }
    # Evaluation uses held-out noise and a fixed window order. Explicit seeds
    # are not salted by name, so the two seeds must also differ.
    config["inputs"]["auditory_eval"] = dict(
        config["inputs"]["auditory_train"], seed=43, shuffle=False
    )
    config["training"].update(n_epochs=1, steps_per_epoch=2, learning_rate=0.001)
    config["training"]["callbacks"]["callbacks_dir"] = str(output / "callbacks")
    config["training"]["parameters"][0]["inputs"] = ["auditory_train"]
    config["inference"]["inputs"] = ["auditory_eval"]
    # One excitatory target class; the reference file lists an unused inhibitory edge set.
    config["networks"]["edges"] = config["networks"]["edges"][:2]
    path = output / "config.json"
    path.write_text(json.dumps(config, indent=2))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gradient", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    config_path = prepare(output, args.gradient)
    config = dpointnet.Config.from_json(str(config_path))
    config.build_env()
    rnn = dpointnet.RNN.from_config(config)
    t0 = time.perf_counter()
    rnn.train()
    training_s = time.perf_counter() - t0
    mod = rnn.input_modules["auditory_train"]
    iterator = DataIterator([mod], 2, 120, ["virts"])
    try:
        spikes, _ = iterator.next_spikes()
        shape = list(spikes.shape)
    finally:
        iterator.close()
    report = {
        "cwd": os.getcwd(),
        "bmtk": bmtk.__file__,
        "training_s": training_s,
        "batch_shape": shape,
        "input_seeds": {name: mod.seed for name, mod in rnn.input_modules.items()},
        "input_shuffle": {name: mod.shuffle for name, mod in rnn.input_modules.items()},
        "scope": "Synthetic 8-cell GLIF smoke, not a biological STG checkpoint.",
    }
    if args.gradient:
        x = tf.convert_to_tensor(mod.spectrograms[0])
        state = rnn.cell.zero_state(2, tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x)
            rates = mod.bank.rates(x)
            sampled = mod.bank.sample(rates, [42, 0], surrogate=True)
            batch = tf.stack([sampled[:120], sampled[60:180]])
            result = rnn.run_extractor(batch, state)
            response = tf.reduce_sum(result[0][0][:, 60:120, 0])
        grad = tape.gradient(response, x)
        report["spectrogram_gradient_connected"] = grad is not None
        report["spectrogram_gradient_norm"] = (
            None if grad is None else float(tf.linalg.norm(grad))
        )
        report["response_spike_count"] = float(response)
        report[
            "gradient_estimator"
        ] = "Expected occupancy straight-through input; existing GLIF spike surrogate."
        if grad is None or not np.isfinite(grad).all():
            raise RuntimeError(
                "Spectrogram-to-GLIF gradient disconnected or nonfinite."
            )
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    rnn.cleanup()


if __name__ == "__main__":
    main()
