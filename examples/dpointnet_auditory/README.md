Run from the repository root with TensorFlow and BMTK dependencies available:

```bash
PYTHONPATH=. python examples/dpointnet_auditory/run_auditory.py --output-dir /tmp/auditory
PYTHONPATH=. python examples/dpointnet_auditory/run_auditory.py --output-dir /tmp/auditory-grad --gradient
```

This creates a complete JSON config, synthetic spectrogram, explicit filter bank and small SONATA network, then trains for two steps. The output report records the imported BMTK path. It contains no licensed speech or trained STG checkpoint. See `docs/autodocs/source/dpointnet_auditory.rst` for the data, window, sampling and gradient contracts.

The [configuration fragment](input.fragment.json) keeps `differentiable_projection` off for routine training. Enable it for diagnostic sensitivity maps of selected units with fixed model weights: it replaces the population's native spike-input projection with the continuous projection and prevents joint current sweeps, which can reduce throughput. Other eligible native kernels may remain enabled.

The example and fragment define `auditory_train` (`seed: 42`, `shuffle: true`) and `auditory_eval` (`seed: 43`, `shuffle: false`). Select the former in the training parameter set's input list and the latter in the inference input list. The trainer does not shuffle, so enable `shuffle: true` for ordinary minibatch training; keep evaluation ordered. The module default remains `false`.

Evaluation requiring held-out noise needs distinct names when seeds are omitted, or different explicit seeds. Separately defined training and inference modules with the same name and no explicit seed share their default stream; with the same stimulus list, inference restarts at repeat zero and replays the first training pass's realizations. Different names with the same explicit seed also share draws. This example separates noise on the same synthetic stimulus; evaluating generalization to new stimuli also requires held-out stimulus files.

Shuffling preserves overlapping-window consistency, but revisiting a stimulus with `cache_rates: false` recomputes its rates. The two separately defined modules also construct separate filter banks, as described in the guide's memory limits.

Benchmark identical realizations through input generation versus SONATA-file loading and the same GLIF forward/backward workload:

```bash
PYTHONPATH=. python examples/dpointnet_auditory/benchmark.py --output-dir /tmp/auditory-benchmark
# Local, unbundled speech assets:
PYTHONPATH=. python examples/dpointnet_auditory/benchmark.py --output-dir /tmp/auditory-speech-benchmark --spectrogram sentence.npz --filters filters.json --start 1000 --steps 300
```

Preparation and graph compilation are separated from repeated execution. The benchmark holds weights fixed and does not apply optimizer updates; its eight-cell downstream network is a software fixture. It reports no production STG speedup.

The report sums measured stages for a fresh prepared stimulus set and reports warm reused-set times separately. WAV preparation and process/import startup are excluded. Both arms use the same rate engine, so the comparison isolates storing/loading draws. Add separately measured audio preparation when starting from a fresh waveform.
