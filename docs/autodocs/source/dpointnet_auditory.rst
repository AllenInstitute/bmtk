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
      "audio": {
        "node_set": "aud_input",
        "input": "spikes",
        "module": "auditory_generator",
        "stimuli": ["sentence.npz"],
        "filters_file": "filters.json",
        "kernel_duration_ms": 3000,
        "seed": 42,
        "cache_rates": true,
        "window_starts": [0, 300, 600],
        "filter_batch_size": 16
      }
    }

Include ``audio`` in the selected inference or training input list, as with
``lgn_tf``. Paths follow the normal BMTK config manifest/current-directory
rules. The example above is a fragment, not a complete network.

``filters_file`` is an optional JSON list, with one dictionary per input node:
``node_id``, ``y``, ``t_mod_freq``, ``sp_mod_freq``, ``sigma_f``, ``b_t``,
``order_t``, ``psi``, ``direction``, ``amplitude``, ``delay`` (ms), and optional
``spont_fr`` (Hz, default 2). Without this file the input SONATA node table
supplies those fields. IDs must uniquely match the entire input population;
columns are explicitly reordered to its TensorFlow ID map. This prevents a
reordered node table from silently changing afferent connectivity. The separate
file also permits an explicitly recorded original bank when a network's stored
node parameters do not describe its historical spikes.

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
  ``cache_rates: false`` recomputes them each realization. FFT temporaries are
  chunked over filters; the sparse kernel bank and cached rates still consume
  memory proportional to bank and stimulus size. There is no persistent cache.
* Default draws are binary Poisson occupancy with probability
  ``1-exp(-rate*dt_ms/1000)``. ``count_spikes: true`` uses Poisson counts instead.
  Historical offline FilterNet may use subdivided Bernoulli sampling or its
  fallback Poisson implementation. Those streams are not bitwise identical;
  occupancy also differs from the historical low-rate approximation ``rate*dt``.
* Seeds are independent of global NumPy/TensorFlow RNG state, and keyed by
  configured seed, stimulus-list index and repeat. A new dataset iterator
  restarts at repeat zero. Changing stimulus-list order changes the stream.
* Every repeat samples a whole stimulus before window extraction. Overlapping
  windows therefore share identical spikes. ``window_starts`` uses frame
  indices; all windows must fit, otherwise construction fails. There is no
  silent truncation or padding. Metadata contains stimulus, repeat and start.
  The model sampling interval must equal the spectrogram interval.
* Window metadata does **not** carry RNN state. The ordinary DPointNet training
  engine treats examples as training sequences according to its state policy.
  For a stateful sentence rollout, generate a whole sentence and explicitly
  carry state at chunk/stride boundaries in the consuming loop. Do not batch
  adjacent windows as though that implicitly preserves model history.

Gradients and scientific interpretation
--------------------------------------

``AuditoryFilterBank.rates(active_spectrogram)`` recomputes from the active tensor
inside ``GradientTape`` and works in ``tf.function``. This provides exact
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
Keep it off for ordinary reproduction. Downstream GLIF spike gradients are
also surrogates. Finite differences should validate the deterministic rates,
while actual forward interventions test downstream directional predictions.
A connected gradient alone is not evidence that an edit improves a response.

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
