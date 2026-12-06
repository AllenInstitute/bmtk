"""Matched input generation/file loading and GLIF forward/backward benchmark.

No corpus is bundled. With no --spectrogram/--filters this uses the synthetic
fixture. External NPZ + JSON inputs enable the same benchmark on local speech.
The downstream network is always the eight-cell software fixture, not STG.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import time

import h5py
import numpy as np
import tensorflow as tf
import bmtk
from bmtk.simulator import dpointnet
from bmtk.simulator.dpointnet.input_modules.spikes_files_generator import (
    _read_sonata_h5_spikes,
)
from run_auditory import prepare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--spectrogram", type=Path)
    p.add_argument("--filters", type=Path)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--steps", type=int, default=120)
    a = p.parse_args()
    if a.repeats < 2 or a.repeats % 2:
        p.error("--repeats must be positive and even (batch size 2).")
    if bool(a.spectrogram) != bool(a.filters):
        p.error("Provide both --spectrogram and --filters.")
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    out = a.output_dir.resolve()
    kwargs = {}
    if a.spectrogram:
        with np.load(a.spectrogram) as z:
            if float(z["dt_ms"]) != 1.0:
                p.error("This benchmark fixture uses dt_ms=1.")
            kwargs = dict(
                spectrogram=z["spectrogram"].astype(np.float32),
                frequencies=z["frequencies"],
            )
        rows = json.loads(a.filters.read_text())
        # This is a newly built fixture: preserve source identities explicitly.
        kwargs["nodes"] = [
            dict(row, source_node_id=row["node_id"], node_id=i)
            for i, row in enumerate(rows)
        ]
    t0 = time.perf_counter()
    config_path = prepare(out, **kwargs)
    raw = json.loads(config_path.read_text())
    raw["run"]["seq_len"] = a.steps
    # This comparison deliberately reuses identical draws, rather than testing
    # held-out evaluation noise. Avoid constructing an unused second bank.
    raw["inputs"].pop("auditory_eval")
    raw["inference"]["inputs"] = ["auditory_train"]
    raw["inputs"]["auditory_train"].update(window_starts=[a.start], shuffle=False)
    config_path.write_text(json.dumps(raw, indent=2))
    fixture_preparation_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    config = dpointnet.Config.from_json(str(config_path))
    config.build_env()
    rnn = dpointnet.RNN.from_config(config)
    mod = rnn.input_modules["auditory_train"]
    preparation_s = time.perf_counter() - t0
    if a.start + a.steps > len(mod.spectrograms[0]):
        raise ValueError("Benchmark window outside stimulus.")
    t0 = time.perf_counter()
    rates = mod.bank.rates(mod.spectrograms[0])
    rates.numpy()
    rate_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    rnn.build(training=True)
    state = rnn.cell.zero_state(2, tf.float32)
    variables = rnn.model.trainable_variables
    model_build_s = time.perf_counter() - t0

    @tf.function
    def workload(batch):
        with tf.GradientTape() as tape:
            result = rnn.run_extractor(batch, state)
            hz = tf.reduce_mean(result[0][0], axis=1) * 1000.0
            loss = tf.reduce_mean(tf.square(hz - 20.0))
        gradients = tape.gradient(loss, variables)
        norm = tf.linalg.global_norm([g for g in gradients if g is not None])
        return loss, norm

    def draw(repeat):
        return mod.bank.sample(rates, [42, repeat])[a.start : a.start + a.steps].numpy()

    t0 = time.perf_counter()
    samples = [draw(i) for i in range(a.repeats)]
    sampling_s = time.perf_counter() - t0
    paths = []
    t0 = time.perf_counter()
    for i, s in enumerate(samples):
        path = out / f"draw_{i}.h5"
        paths.append(path)
        times, ids = np.nonzero(s)
        with h5py.File(path, "w") as h:
            g = h.create_group("spikes/virts")
            g.create_dataset("node_ids", data=ids, compression="gzip")
            g.create_dataset("timestamps", data=times.astype(float), compression="gzip")
    write_s = time.perf_counter() - t0

    def load(repeat):
        ids, times = _read_sonata_h5_spikes(paths[repeat], "virts")
        dense = np.zeros((a.steps, mod.bank.n_nodes), np.float32)
        dense[times.astype(int), ids] = 1
        return dense

    for i in range(a.repeats):
        np.testing.assert_array_equal(load(i), samples[i])
    t0 = time.perf_counter()
    workload(tf.constant(np.stack(samples[:2])))[0].numpy()
    compile_s = time.perf_counter() - t0
    trials = []
    # Alternate order to reduce systematic warm-cache/thermal ordering bias.
    for round_id in range(3):
        for mode in ("runtime", "file") if round_id % 2 == 0 else ("file", "runtime"):
            producer = draw if mode == "runtime" else load
            input_s = compute_s = 0.0
            values = []
            for i in range(0, a.repeats, 2):
                t0 = time.perf_counter()
                batch = tf.constant(np.stack([producer(i), producer(i + 1)]))
                input_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                loss, norm = workload(batch)
                values.append([float(loss), float(norm)])
                compute_s += time.perf_counter() - t0
            trials.append(
                dict(
                    round=round_id,
                    mode=mode,
                    input_s=input_s,
                    forward_backward_s=compute_s,
                    total_s=input_s + compute_s,
                    loss_gradient_norm=values,
                )
            )
    for i in range(0, len(trials), 2):
        np.testing.assert_allclose(
            trials[i]["loss_gradient_norm"],
            trials[i + 1]["loss_gradient_norm"],
            rtol=1e-6,
            atol=1e-6,
        )
    reused = {
        mode: statistics.median(t["total_s"] for t in trials if t["mode"] == mode)
        for mode in ("runtime", "file")
    }
    common = fixture_preparation_s + preparation_s + rate_s + model_build_s + compile_s
    report = {
        "cwd": os.getcwd(),
        "bmtk": bmtk.__file__,
        "scope": (
            "Eight-cell synthetic GLIF downstream network; identical input realizations, "
            "fixed weights, forward/backward without optimizer updates."
        ),
        "spectrogram_source": str(a.spectrogram),
        "filters_source": str(a.filters),
        "repeats": a.repeats,
        "batch": 2,
        "window": [a.start, a.start + a.steps],
        "input_nodes": mod.bank.n_nodes,
        "fixture_preparation_s": fixture_preparation_s,
        "module_preparation_s": preparation_s,
        "rate_evaluation_s": rate_s,
        "model_build_s": model_build_s,
        "precompute_draw_s": sampling_s,
        "precompute_write_s": write_s,
        "compile_warmup_s": compile_s,
        "input_h5_bytes": sum(p.stat().st_size for p in paths),
        "cached_rates_bytes": rates.numpy().nbytes,
        "process_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "reused_warm_set_s": reused,
        "fresh_prepared_set_accounted_s": {
            "runtime": common + reused["runtime"],
            "file": common + sampling_s + write_s + reused["file"],
        },
        "accounting_scope": (
            "Sum of measured stages for one set of repeats; excludes process/import startup "
            "and WAV-to-spectrogram preparation, common to both routes. Reused times retain "
            "model and rates in memory. File preparation uses the same FFT rate engine "
            "to isolate draw storage/loading costs."
        ),
        "trials": trials,
    }
    (out / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    rnn.cleanup()


if __name__ == "__main__":
    main()
