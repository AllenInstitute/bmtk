Runtime auditory input
======================

``auditory_generator`` is an opt-in DPointNet input module. It reuses
FilterNet's ``WaveletFilter`` (``AUD_filt``) parameters and computes causal
spectrotemporal filtering with TensorFlow FFT operations. Existing spike-file
and visual inputs are unchanged. No licensed speech, recordings, checkpoints,
voice-conversion models, or project-specific STG adapter are required.

Preparing stimuli
-----------------

Each stimulus is an NPZ containing ``spectrogram`` [time, frequency],
``frequencies`` [frequency] in log2(f / 50 Hz), and scalar ``dt_ms``.
All stimuli in one module must share the frequency grid and sampling interval.
The supplied spectrogram is the actual model input; it is not normalized again.

For compatibility with FilterNet's ``normalize: full`` WAV pipeline::

    import numpy as np
    from bmtk.simulator.dpointnet.input_modules.auditory_generator import prepare_audio

    spectrogram, frequencies = prepare_audio("sentence.wav")
    np.savez("sentence.npz", spectrogram=spectrogram,
             frequencies=frequencies, dt_ms=1.0)

This optional preparation requires ``pycochleagram``, as does offline auditory
FilterNet. It uses 1 kHz cochleagrams, frequency interpolation and whole-stimulus
min/max normalization to [-1, 1]. It does not preserve absolute sound level.
Constant/nonfinite cochleagrams are rejected. Waveform preparation has no
TensorFlow gradient; the differentiable input is the prepared spectrogram.

Configuration
-------------

Merge the following into a complete DPointNet network config::

    "inputs": {
      "auditory_train": {
        "node_set": "aud_input",
        "input": "spikes",
        "module": "auditory_generator",
        "stimuli": ["sentence.npz"],
        "filters_file": "filters.json",
        "kernel_duration_ms": 3000,
        "seed": 42,
        "shuffle": true,
        "cache_rates": true,
        "window_starts": [0, 300, 600],
        "filter_batch_size": 16
      },
      "auditory_eval": {
        "node_set": "aud_input",
        "input": "spikes",
        "module": "auditory_generator",
        "stimuli": ["sentence.npz"],
        "filters_file": "filters.json",
        "kernel_duration_ms": 3000,
        "seed": 43,
        "shuffle": false,
        "cache_rates": true,
        "window_starts": [0, 300, 600],
        "filter_batch_size": 16
      }
    }

Include ``auditory_train`` in the training parameter set's input list and
``auditory_eval`` in the inference input list, as with ``lgn_tf``. The example
uses distinct explicit seeds for held-out evaluation noise and enables shuffling
only for training. This separates noise realizations, not the stimulus sets;
use held-out stimulus files as well when testing generalization to new stimuli.
Paths follow the normal BMTK config manifest/current-directory
rules. Prefer manifest paths such as ``$BASE_DIR/sentence.npz`` to bare relative
paths, which depend on the working directory. The example above is a fragment,
not a complete network.

``filters_file`` is an optional JSON list, with one dictionary per input node:
``node_id``, ``y``, ``t_mod_freq``, ``sp_mod_freq``, ``sigma_f``, ``b_t``,
``order_t``, ``psi``, ``direction``, ``amplitude``, ``delay`` (ms), and optional
``spont_fr`` (Hz, default 2). Without this file the input SONATA node table
supplies those fields. IDs must be nonnegative integers (not floats, strings or
booleans) and uniquely match the entire input population;
columns are explicitly reordered to its TensorFlow ID map. This prevents a
reordered node table from silently changing afferent connectivity. The separate
file also permits an explicitly recorded original bank when a network's stored
node parameters do not describe its historical spikes.
All parameters must be explicit numeric values: ``psi`` is in radians and
``direction`` is -1, 0 or 1. Legacy strings such as ``"pi/2"`` or ``"up"`` and
fallback lookup in ``dynamics_params`` are not supported. Missing or nonnumeric
fields produce a validation error identifying the filter.

Temporal and stochastic contract
--------------------------------

* Kernels are prepared once using BMTK's existing wavelet builder, 5% threshold,
  mean removal and normalization. ``kernel_duration_ms`` is explicit because
  FilterNet builds kernels on the movie horizon; changing it can change the
  finite kernel and its normalization. Choose the original movie horizon for a
  reproduction. Parameters are fixed; gradients to filter parameters are not
  implemented.
* Filtering is causal. ``padding: edge`` (default) repeats the first frame over
  the full kernel history, including delay; ``padding: zero`` supplies zeros.
  Keep real preceding context in the spectrogram when the experiment needs it.
  Scaling is the offline FilterNet factor ``1000/frame_rate = dt_ms``.
* Rates are ``relu(drive + spont_fr)`` in Hz, cached in memory by default.
  ``cache_rates: false`` recomputes them when visiting a stimulus. FFT temporaries are
  chunked over filters; the sparse kernel bank and cached rates still consume
  memory proportional to bank and stimulus size. There is no persistent cache.
* Default draws are binary Poisson occupancy with probability
  ``1-exp(-rate*dt_ms/1000)``. ``count_spikes: true`` uses Poisson counts instead.
  Historical offline FilterNet may use subdivided Bernoulli sampling or its
  fallback Poisson implementation. Those streams are not bitwise identical;
  occupancy also differs from the historical low-rate approximation ``rate*dt``.
* Seeds are independent of global NumPy/TensorFlow RNG state, and keyed by
  resolved nonnegative integer seed, stimulus-list index and repeat. An explicit
  ``seed`` is used unchanged. Otherwise ``run.default_seed`` is salted with a
  stable SHA-256 hash of the input module's name, so separately named modules
  have distinct default streams. Renaming a module changes its default stream;
  use an explicit seed to preserve it. A new dataset iterator
  restarts at repeat zero. Changing stimulus-list order changes the stream.
  Separately defined training and inference inputs with the same name and no
  explicit seed have the same default stream. For the same stimulus list,
  inference starts at repeat zero and replays the first training pass's
  realizations (possibly in a different window order). Evaluation requiring
  held-out noise must use distinct module names with omitted seeds, or different
  explicit seeds. Giving two modules
  different names but the same explicit seed still shares draws.
  A training-engine retry that rebuilds iterators also
  restarts at repeat zero and can replay earlier draws.
* Every repeat samples a whole stimulus before window extraction. Overlapping
  windows therefore share identical spikes. ``window_starts`` uses frame
  indices; all windows must fit, otherwise construction fails. There is no
  silent truncation or padding. Metadata contains stimulus, repeat and start.
  The model sampling interval must equal the spectrogram interval.
* ``shuffle: true`` optionally permutes all stimulus/window pairs within each
  repeat using a separate, seeded ordering stream. The default is ``false``
  (stimulus-list order, then ``window_starts`` order). Shuffling preserves each
  window's spike realization and metadata, including overlapping windows;
  restarting an iterator reproduces both ordering and spikes. It can change
  minibatch composition. The trainer itself does not shuffle: use
  ``shuffle: true`` for ordinary minibatch training and keep ``false`` for a
  fixed evaluation order. Only the
  current stimulus's full draw is retained: returning to a stimulus regenerates
  the same draw. With ``cache_rates: false``, such revisits also recompute rates,
  so shuffling may increase preprocessing cost.
* Window metadata does **not** carry RNN state. The ordinary DPointNet training
  engine treats examples as training sequences according to its state policy.
  For a stateful sentence rollout, generate a whole sentence and explicitly
  carry state at chunk/stride boundaries in the consuming loop. Do not batch
  adjacent windows as though that implicitly preserves model history.

Gradients and scientific interpretation
---------------------------------------

The intended use is diagnostic sensitivity analysis: for example, identifying
spectrogram regions that influence a selected auditory unit's response while
holding the trained model's weights fixed.

``AuditoryFilterBank.rates(active_spectrogram)`` recomputes from the active tensor
inside ``GradientTape``. Small-bank ``tf.function`` execution is tested; full-bank
compilation is unvalidated and has large constant-memory costs (see below).
This provides exact
piecewise derivatives of fixed linear filtering and rectification (away from
ReLU kinks). It never consults the dataset's cached rates. A dataset fetched
through ``from_generator`` is not a differentiable path to its stored NPZ.

``bank.sample(rates, seed)`` is explicitly nondifferentiable. Passing
``surrogate=True`` preserves the same discrete forward draw and attaches the
derivative of expected occupancy, or expected count in count mode. This is a
biased straight-through sensitivity estimator, not the derivative of a Poisson
sample or an unbiased expected-network-response gradient.

DPointNet's ordinary spike-input projection intentionally omits its input
amplitude gradient. For a sensitivity experiment set
``differentiable_projection: true`` **before building the RNN**. This selects the
existing continuous sparse projection while the generator continues to supply
sampled spikes. Its weighted sum is mathematically the same for binary/count
inputs, but floating-point summation may differ from the optimized spike path.
Keep it off for routine training and ordinary reproduction. Downstream GLIF spike gradients are
also surrogates. Finite differences should validate the deterministic rates,
while actual forward interventions test downstream directional predictions.
A connected gradient alone is not evidence that an edit improves a response.

The projection applies to the **entire input population**. Every separately
defined auditory block for that population must agree on
``differentiable_projection``; disagreement, a conflicting population
``input_type`` override, or configuration after model build raises an error.
Prefer referencing the same named input from training and inference when they
share settings. The continuous projection prevents automatic joint current
sweeps; other eligible native kernels can remain enabled. It is incompatible with
``use_csr_master_weights=True`` (also required by neuron partitioning).
The input population uses the continuous projection instead of native spike-input
projection, which can reduce throughput. Enable this diagnostic mode only when
input gradients are needed. Projection requirements are checked again after
input parsing and before model construction, including overrides by non-auditory
modules sharing the population.

Runnable example
----------------

From the repository root::

    PYTHONPATH=. python examples/dpointnet_auditory/run_auditory.py --output-dir /tmp/auditory
    PYTHONPATH=. python examples/dpointnet_auditory/run_auditory.py --output-dir /tmp/auditory-grad --gradient
    PYTHONPATH=. python -m pytest tests/simulator/dpointnet/test_auditory_generator.py -q
    PYTHONPATH=. python examples/dpointnet_auditory/benchmark.py --output-dir /tmp/auditory-benchmark

The example builds eight GLIF cells and twelve auditory inputs with a synthetic
spectrogram, runs two training steps through normal configuration, and writes
its resolved configuration and import provenance. This is a software fixture,
not a trained biological STG network. The gradient option checks connectivity
to a cell response; it does not assert scientific efficacy.

Voice and annotation preparation
--------------------------------

The runtime accepts the prepared spectrum of whichever audio is presented.
It does not infer phonemes from audio, synthesize a new voice, or treat a voice
reference as model input. A preparation tool should keep three separate
identities: presented audio, source transcript/phone boundaries, and optional
voice-reference audio. Conflicting or unmeasured transformed-audio boundaries
must remain explicit; exact duration does not imply internal timing agreement.
Cache prepared waveforms/spectra independently of Poisson draws. No voice or
alignment library is introduced as a BMTK dependency.

Performance and limitations
---------------------------

Use eager execution for large banks and restrict cached workloads to available
memory. A measured 5,000-filter speech bank with 131 frequency channels and
3,241 time frames used about 2.5 GB of host memory for sparse kernels and took
87--100 s to construct on the validation workstation. Each separately defined
input module builds its own bank. Referencing the same named module avoids
duplicate construction.

Every dense FFT chunk currently uses the longest kernel look-back (3,240 frames
in that bank; median 391), and dense kernels/FFTs are rebuilt at every rate call.
In ``tf.function`` all those chunks become constants: approximately 8.5 GB for
this example, before FFT and gradient temporaries. Chunking limits eager
temporaries, not total graph constants. Large-bank graph compilation has not
been validated; use a small selected bank for compiled sensitivity experiments.
Bucketing by look-back and reusable kernels are future optimization work.

With ``cache_rates: true``, constructing the dataset computes all stimuli up
front and retains rates on the evaluation device, including GPU memory.
Float32 rates cost ``4 * frames * filters`` bytes per sentence (64.8 MB in the
example). This is not a bounded or lazy corpus cache. A 499-sentence corpus of
that size would require roughly 32 GB for rates alone; this extrapolation was
not run. Use ``cache_rates: false`` or a small stimulus list when that does not
fit. Disabling the cache trades memory for recomputation on every repeat; all
input spectrograms and the sparse kernel bank still remain in host memory.

Preparation, kernel construction, rate evaluation, sampling, file writing,
file reading and downstream training have different costs. Cached-rate runtime
avoids storing many draws and permits fresh trials; cached precomputed spikes
may still be faster for a reused fixed set. Measure end-to-end costs on the same
stimuli, draws and workload before claiming a training speedup. Visual grating
LGN acceleration exploits sinusoidal factorization and specialized native
operators; its speed does not transfer automatically to arbitrary speech.

No multi-worker/MPI, checkpointed iterator resumption, waveform gradients,
trainable auditory parameters, streaming kernel construction or automatic
annotation retiming is provided by this module.

The benchmark also accepts ``--spectrogram sentence.npz --filters filters.json``
and ``--start 1000 --steps 300``. It compares identical realized spikes loaded
from SONATA HDF5 against runtime draws, with an eight-cell GLIF forward/backward
workload, fixed weights and no optimizer updates. Compilation is timed
separately. Three rounds alternate route order. Reports include preparation,
file writing, input loading/generation, forward/backward time, storage and
process peak RSS. It is not a full STG training-throughput measurement.
