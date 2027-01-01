"""Runtime auditory inputs using FilterNet wavelets and TensorFlow convolution.

Waveforms are prepared once, outside the training graph. ``rates(spectrogram)``
is the differentiable entry point; the ordinary dataset is an input producer,
not a differentiable boundary. See docs/autodocs/source/dpointnet_auditory.rst.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from bmtk.simulator.filternet.lgnmodel.waveletfilter import WaveletFilter
from bmtk.simulator.dpointnet.id_maps import TFIDMap
from .._options import timestep_ms
from .inputs_base import InputsGeneratorMod


def prepare_audio(wav_file):
    """Return normalized [time, frequency] cochleagram and log2(f/50) grid.

    Requires the optional pycochleagram dependency used by offline FilterNet.
    Matches its 1 kHz, interp_to_freq=True, normalize='full' preparation.
    No waveform gradient is provided. Silent/constant inputs are rejected.
    """
    from bmtk.simulator.filternet.auditory_processing import AuditoryInput

    coch, frequencies, _ = AuditoryInput(str(wav_file)).get_cochleagram(
        1000, interp_to_freq=True
    )
    coch = np.asarray(coch, dtype=np.float64).T
    span = np.ptp(coch)
    if not np.isfinite(coch).all() or span <= 0:
        raise ValueError("Audio produced a nonfinite or constant cochleagram.")
    return (2 * (coch - coch.min()) / span - 1), np.asarray(frequencies).ravel()


class AuditoryFilterBank:
    """Fixed FilterNet AUD_filt bank; exact derivatives to the supplied spectrum.

    ``nodes`` is a sequence of parameter dictionaries in output-column order.
    The finite kernel horizon is explicit: offline FilterNet constructs kernels
    on the movie duration, so changing that horizon can change normalization.
    Eager FFT temporaries are chunked by ``filter_batch_size``. Graph tracing
    embeds all dense chunks as constants; see the documented scale limits.
    """

    def __init__(
        self,
        nodes,
        frequencies,
        kernel_duration_ms,
        dt_ms=1.0,
        padding="edge",
        filter_batch_size=16,
        dtype=tf.float32,
    ):
        self.dtype = tf.as_dtype(dtype)
        if self.dtype not in (tf.float32, tf.float64):
            raise ValueError("Auditory filters require float32 or float64.")
        self.frequencies = np.asarray(frequencies, dtype=float)
        if (
            self.frequencies.ndim != 1
            or len(self.frequencies) < 2
            or not np.isfinite(self.frequencies).all()
            or np.any(np.diff(self.frequencies) <= 0)
        ):
            raise ValueError(
                "frequencies must be finite, increasing log2(f/50) values."
            )
        if not np.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be positive and finite.")
        if not np.isfinite(kernel_duration_ms) or kernel_duration_ms < dt_ms:
            raise ValueError("kernel_duration_ms must cover at least one frame.")
        if padding not in ("edge", "zero"):
            raise ValueError("padding must be edge or zero.")
        if not isinstance(filter_batch_size, int) or filter_batch_size < 1:
            raise ValueError("filter_batch_size must be a positive integer.")
        self.dt_ms, self.padding = float(dt_ms), padding
        self.filter_batch_size = filter_batch_size
        self.n_nodes = len(nodes)
        if not self.n_nodes:
            raise ValueError("The auditory bank must contain at least one filter.")
        times = np.arange(int(np.ceil(kernel_duration_ms / dt_ms))) * dt_ms / 1000
        self.kernels = []
        spontaneous = []
        for node in nodes:
            # This API accepts explicit numeric parameters, not legacy strings
            # such as direction='up', psi='pi/2', or dynamics_params indirection.
            node = dict(node)
            try:
                for key in (
                    "y",
                    "t_mod_freq",
                    "sp_mod_freq",
                    "sigma_f",
                    "b_t",
                    "order_t",
                    "psi",
                    "direction",
                    "amplitude",
                    "delay",
                ):
                    node[key] = float(node[key])
                node["spont_fr"] = float(node.get("spont_fr", 2.0))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    "Filter node_id={!r} requires explicit numeric wavelet "
                    "parameters (psi in radians, direction -1/0/1); no "
                    "dynamics_params fallback: {}".format(node.get("node_id"), error)
                ) from error
            t, s = float(node["t_mod_freq"]), float(node["sp_mod_freq"])
            values = [t, s] + [
                float(node[k])
                for k in (
                    "y",
                    "sigma_f",
                    "b_t",
                    "order_t",
                    "psi",
                    "direction",
                    "amplitude",
                    "delay",
                )
            ]
            if (
                not np.isfinite(values).all()
                or t < 0
                or s < 0
                or t + s <= 0
                or node["sigma_f"] <= 0
                or node["b_t"] <= 0
                or node["order_t"] < 1
                or node["amplitude"] <= 0
                or node["direction"] not in (-1, 0, 1)
            ):
                raise ValueError("Invalid auditory wavelet parameters.")
            wavelet = WaveletFilter(
                translate=node["y"],
                sigma_f=node["sigma_f"],
                b_t=node["b_t"],
                order_t=node["order_t"],
                theta=np.arctan2(s, t),
                Lambda=1 / np.hypot(t, s),
                psi=node["psi"],
                delay=node["delay"],
                amplitude=node["amplitude"],
                direction=node["direction"],
            )
            kernel = wavelet.get_kernel(self.frequencies, times, threshold_rel=0.05)
            if not len(kernel.kernel) or not np.isfinite(kernel.kernel).all():
                raise ValueError(
                    "Wavelet is empty/nonfinite on the requested grid/horizon."
                )
            self.kernels.append(
                (
                    np.asarray(kernel.row_inds, dtype=np.int32),
                    np.asarray(kernel.col_inds, dtype=np.int32),
                    np.asarray(kernel.kernel, dtype=self.dtype.as_numpy_dtype),
                )
            )
            spontaneous.append(float(node.get("spont_fr", 2.0)))
        if not np.isfinite(spontaneous).all() or np.min(spontaneous) < 0:
            raise ValueError("spont_fr must be finite and nonnegative.")
        self.spontaneous = tf.constant(spontaneous, dtype=self.dtype)
        self.history_frames = max(int(k[1].max()) for k in self.kernels)

    def rates(self, spectrogram):
        """Hz, shape [time, node] or [batch, time, node]. Never caches rates.

        Input is already normalized; normalization is not repeated per window.
        Evaluate the full context + sentence before slicing response windows.
        Edge padding covers the entire kernel look-back, including onset delay.
        """
        x = tf.convert_to_tensor(spectrogram, dtype=self.dtype)
        rank = x.shape.rank
        if rank not in (2, 3):
            raise ValueError(
                "spectrogram must have shape [time, frequency] or [batch, time, frequency]."
            )
        if rank == 2:
            x = x[None, ...]
        tf.debugging.assert_equal(tf.shape(x)[-1], len(self.frequencies))
        tf.debugging.assert_positive(tf.shape(x)[1])
        tf.debugging.assert_all_finite(x, "spectrogram must be finite")
        length = tf.shape(x)[1]
        history = self.history_frames
        prefix = tf.repeat(x[:, :1, :], history, axis=1)
        if self.padding == "zero":
            prefix = tf.zeros_like(prefix)
        padded = tf.transpose(tf.concat([prefix, x], axis=1), [0, 2, 1])
        # Linear convolution: pad sufficiently to prevent circular wraparound.
        required = length + 2 * history
        nfft = tf.cast(
            tf.pow(
                tf.constant(2.0, tf.float64),
                tf.math.ceil(
                    tf.math.log(tf.cast(required, tf.float64))
                    / tf.math.log(tf.constant(2.0, tf.float64))
                ),
            ),
            tf.int32,
        )
        xf = tf.signal.rfft(padded, fft_length=[nfft])
        outputs = []
        for start in range(0, self.n_nodes, self.filter_batch_size):
            part = self.kernels[start : start + self.filter_batch_size]
            dense = np.zeros(
                (len(part), len(self.frequencies), history + 1),
                dtype=self.dtype.as_numpy_dtype,
            )
            for j, (rows, lags, values) in enumerate(part):
                np.add.at(dense[j], (rows, lags), values)
            kf = tf.signal.rfft(tf.constant(dense), fft_length=[nfft])
            yf = tf.einsum("bfw,nfw->bnw", xf, kf)
            y = tf.signal.irfft(yf, fft_length=[nfft])[:, :, history : history + length]
            outputs.append(tf.transpose(y, [0, 2, 1]))
        drive = tf.concat(outputs, axis=-1) * self.dt_ms
        rates = tf.nn.relu(drive + self.spontaneous)
        return rates[0] if rank == 2 else rates

    def sample(self, rates, seed, count_spikes=False, surrogate=False):
        """Sample a whole realization before slicing windows.

        Default is Poisson *occupancy* (binary), matching DPointNet's ordinary
        binned inputs. Counts use stateless Poisson. With surrogate=True the
        forward sample is identical, but the backward path is the derivative of
        expected occupancy/count, NOT a derivative of the discrete draw.
        """
        rates = tf.convert_to_tensor(rates, dtype=self.dtype)
        tf.debugging.assert_all_finite(rates, "rates must be finite")
        tf.debugging.assert_non_negative(rates)
        expected = rates * (self.dt_ms / 1000.0)
        if count_spikes:
            sample = tf.random.stateless_poisson(
                tf.shape(rates), seed, expected, dtype=self.dtype
            )
        else:
            expected = -tf.math.expm1(-expected)
            sample = tf.cast(
                tf.random.stateless_uniform(tf.shape(rates), seed, dtype=self.dtype)
                < expected,
                self.dtype,
            )
        if surrogate:

            @tf.custom_gradient
            def attach_expectation_gradient(draw, mean):
                def gradient(dy):
                    return None, dy

                return tf.identity(draw), gradient

            return attach_expectation_gradient(sample, expected)
        return tf.stop_gradient(sample)


class AuditoryGenerator(InputsGeneratorMod):
    """Opt-in ``input: spikes, module: auditory_generator`` config module.

    Each NPZ contains spectrogram [T,F], frequencies [F], scalar dt_ms. Filter
    parameters come from the input SONATA population or a JSON list keyed by
    node_id. The JSON route supports legacy input networks whose stored filter
    parameters differ from those used to generate their original spikes.
    """

    def __init__(
        self,
        rnn,
        name,
        input_network,
        stimuli,
        kernel_duration_ms,
        filters_file=None,
        seed=None,
        padding="edge",
        filter_batch_size=16,
        cache_rates=True,
        count_spikes=False,
        window_starts=None,
        differentiable_projection=False,
        shuffle=False,
        **kwargs
    ):
        super().__init__(rnn, name, input_network, **kwargs)
        if getattr(rnn, "_model_built", False):
            raise ValueError(
                "Configure auditory input {!r} before building the RNN.".format(name)
            )
        if not isinstance(differentiable_projection, bool):
            raise ValueError("differentiable_projection must be a boolean.")
        projection = "current" if differentiable_projection else "spikes"
        input_network.request_input_projection(name, projection)
        self.seed = seed if seed is not None else getattr(rnn, "default_seed", None)
        if self.seed is None:
            raise ValueError("Set an auditory seed or run.default_seed.")
        if (
            isinstance(self.seed, (bool, np.bool_))
            or not isinstance(self.seed, (int, np.integer))
            or self.seed < 0
        ):
            raise ValueError("Auditory seed must be a nonnegative integer.")
        self.seed = int(self.seed)
        if seed is None:
            # Python's hash() varies across processes. Salt only the default;
            # explicit seeds deliberately retain the shared-draw contract.
            salt = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")
            self.seed = int(np.random.SeedSequence([self.seed, salt]).generate_state(1)[0])
        if not isinstance(shuffle, bool):
            raise ValueError("shuffle must be a boolean.")
        self.shuffle = shuffle
        if not stimuli or isinstance(stimuli, str):
            raise ValueError("stimuli must be a nonempty list of NPZ paths.")
        self.spectrograms = []
        for path in stimuli:
            with np.load(path, allow_pickle=False) as data:
                spec = np.asarray(data["spectrogram"], dtype=np.float32)
                freq = np.asarray(data["frequencies"], dtype=float)
                dt = float(timestep_ms(data["dt_ms"][()]))
            if (
                spec.ndim != 2
                or spec.shape[0] == 0
                or spec.shape[1] != len(freq)
                or not np.isfinite(spec).all()
            ):
                raise ValueError(
                    "Malformed or nonfinite spectrogram in {}".format(path)
                )
            if self.spectrograms and (
                dt != self.dt_ms or not np.array_equal(freq, self.frequencies)
            ):
                raise ValueError("All stimuli must share dt_ms and frequencies.")
            self.dt_ms, self.frequencies = dt, freq
            self.spectrograms.append(spec)
        model_dt = float(timestep_ms(getattr(rnn, "dt", self.dt_ms)))
        if model_dt != self.dt_ms:
            raise ValueError("Spectrogram dt_ms must equal the model dt.")
        if filters_file is None:
            nodes = input_network.get_nodes_df().reset_index().to_dict("records")
        else:
            nodes = json.loads(Path(filters_file).read_text())
        mapping = TFIDMap().bmtk2tf_id_map(input_network.population_name)
        node_ids = np.flatnonzero(mapping >= 0)
        by_id = {}
        for node in nodes:
            node_id = node.get("node_id")
            if (
                isinstance(node_id, (bool, np.bool_))
                or not isinstance(node_id, (int, np.integer))
                or node_id < 0
            ):
                raise ValueError(
                    "Filter node_id={!r} must be a nonnegative integer.".format(node_id)
                )
            by_id[int(node_id)] = node
        if len(by_id) != len(nodes) or set(by_id) != set(node_ids.tolist()):
            raise ValueError(
                "Filter node_ids must uniquely match the input population."
            )
        nodes = [by_id[int(i)] for i in node_ids[np.argsort(mapping[node_ids])]]
        self.bank = AuditoryFilterBank(
            nodes, freq, kernel_duration_ms, dt, padding, filter_batch_size
        )
        if self.bank.n_nodes != input_network.n_nodes:
            raise ValueError("Filter count does not match input population.")
        self.cache_rates, self.count_spikes = bool(cache_rates), bool(count_spikes)
        self.window_starts = [0] if window_starts is None else list(window_starts)
        if not self.window_starts or any(
            not isinstance(s, int) or s < 0 for s in self.window_starts
        ):
            raise ValueError(
                "window_starts must contain nonnegative integer frame indices."
            )
        self._rates = None
        # The existing continuous projection differentiates input amplitudes.
        # Ordinary spike projection intentionally omits that VJP.
        # The network records the required projection and rechecks it after
        # parsing and before model build. Only opt-in writes an override.
        self.input_network.input_type = "spikes"
        if differentiable_projection:
            self.input_network.options["input_type"] = "current"

    @staticmethod
    def module():
        return "auditory_generator"

    @staticmethod
    def input_type():
        return "spikes"

    def create_generator(self, seq_len, dt=None, dtype=tf.float32):
        if not isinstance(seq_len, int) or seq_len <= 0:
            raise ValueError("seq_len must be a positive integer.")
        if dt is not None and timestep_ms(dt) != self.dt_ms:
            raise ValueError("Generator dt must equal spectrogram dt_ms.")
        if any(
            s + seq_len > len(x) for s in self.window_starts for x in self.spectrograms
        ):
            raise ValueError(
                "Requested window extends beyond a stimulus; pad explicitly before preparation."
            )
        if self.cache_rates and self._rates is None:
            self._rates = [self.bank.rates(x) for x in self.spectrograms]

        def generate():
            repeat = 0
            while True:
                n_windows = len(self.window_starts)
                order = np.arange(len(self.spectrograms) * n_windows)
                if self.shuffle:
                    # Separate the ordering stream from spike sampling.
                    rng = np.random.default_rng(
                        np.random.SeedSequence([self.seed, repeat], spawn_key=(1,))
                    )
                    rng.shuffle(order)
                previous_stimulus = None
                for index in order:
                    stimulus, window = divmod(int(index), n_windows)
                    if stimulus != previous_stimulus:
                        rates = (
                            self._rates[stimulus]
                            if self.cache_rates
                            else self.bank.rates(self.spectrograms[stimulus])
                        )
                        # A revisit regenerates the identical whole-stimulus draw,
                        # keeping overlap consistent without caching corpus spikes.
                        pair = (
                            np.random.SeedSequence([self.seed, stimulus, repeat])
                            .generate_state(2)
                            .view(np.int32)
                        )
                        spikes = self.bank.sample(
                            rates, pair, count_spikes=self.count_spikes
                        )
                        previous_stimulus = stimulus
                    start = self.window_starts[window]
                    yield tf.cast(spikes[start : start + seq_len], dtype), {
                        "stimulus_index": np.array([stimulus], np.int64),
                        "repeat_index": np.array([repeat], np.int64),
                        "window_start": np.array([start], np.int64),
                    }
                repeat += 1

        return tf.data.Dataset.from_generator(
            generate,
            output_signature=(
                tf.TensorSpec((seq_len, self.bank.n_nodes), dtype),
                {
                    key: tf.TensorSpec((1,), tf.int64)
                    for key in ("stimulus_index", "repeat_index", "window_start")
                },
            ),
        )
