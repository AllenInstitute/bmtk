import tensorflow as tf
import pandas as pd
import numpy as np
from pathlib import Path
from copy import copy
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue

from bmtk.simulator.dpointnet.lgn_tf.lgn import LGN
from bmtk.simulator.dpointnet.io_tools import io
from .._options import require_one_ms_timestep
from .inputs_base import InputsGeneratorMod


class LGNGenerator(InputsGeneratorMod):
    def __init__(self, rnn, name, input_network, **kwargs):
        super().__init__(rnn=rnn, name=name, input_network=input_network, **kwargs)
        # self.rnn = rnn
        # self.name = name
        # self.input_network = input_network
        require_one_ms_timestep(rnn, "The LGN generator")
        self.stimulus_type = kwargs['stimulus_type']
        self.stimulus_opts = kwargs['stimulus_options']
        self.row_size = self.stimulus_opts['row_size']
        self.col_size = self.stimulus_opts['col_size']
        self._cache_paths = self._resolve_cache_paths(kwargs)
        self.use_device_generation = kwargs.get(
            "use_device_generation", self.stimulus_type == "drifting_gratings"
        )
        if (
            self.use_device_generation is not True
            and self.use_device_generation is not False
        ):
            raise ValueError("use_device_generation must be true or false.")
        if self.use_device_generation and self.stimulus_type != "drifting_gratings":
            raise ValueError(
                "Per-device LGN generation currently requires drifting_gratings."
            )

        if kwargs.get('cache_overwrite', False):
            for cache_path in self._cache_paths.values():
                if cache_path is not None:
                    Path(cache_path).unlink(missing_ok=True)

        self.lgn = LGN(
            network=input_network,
            row_size=self.row_size,
            col_size=self.col_size,
            **self._cache_paths,
        )

        self._generator = None
        self._grey_screen_probabilities = None
        if self.stimulus_type == 'drifting_gratings':
            self._generator_fn = create_drifting_gratings_generator
            # self.generator_fn = create_drifting_gratings_generator(
            #     lgn_network=self.lgn,
            #     **self.stimulus_opts
            # )
        elif self.stimulus_type in ['grey_screen', 'gray_screen']:
            self._generator_fn = create_grey_screen_generator
            # self.generator_fn = create_grey_screen_generator(
            #     lgn_network=self.lgn,
            #     **self.stimulus_opts
            # )
        else:
            raise ValueError(f'{self.__module__}: Uknown stimulus_type "{self.stimulus_type}"')

        self.input_network.input_type = 'spikes'

    def create_generator(self, seq_len, dt=1.0, dtype=tf.float32, _error_handler=None):
        _seq_len = seq_len
        if _seq_len is None:
            raise ValueError(f'No "seq_len" value set, please specify number of time-steps.')
        stimulus_opts = dict(self.stimulus_opts)
        seed = stimulus_opts.pop('seed', None)
        if seed is None and self.rnn.default_seed is not None:
            if self.stimulus_type == 'drifting_gratings':
                seed = self.rnn.default_seed + 10000
            elif self.stimulus_type in ['grey_screen', 'gray_screen']:
                seed = self.rnn.default_seed + 20000
        if self.stimulus_type in ['grey_screen', 'gray_screen']:
            if self._grey_screen_probabilities is None:
                self._grey_screen_probabilities = compute_grey_screen_probabilities(
                    lgn_network=self.lgn,
                    seq_len=_seq_len,
                    dtype=dtype,
                    **stimulus_opts
                )
                self.lgn = None
            return self._generator_fn(
                probabilities=self._grey_screen_probabilities,
                seq_len=_seq_len,
                seed=seed,
                dtype=dtype,
                _error_handler=_error_handler,
                **stimulus_opts
            )
        return self._generator_fn(
            lgn_network=self.lgn,
            seq_len=_seq_len,
            seed=seed,
            _error_handler=_error_handler,
            **stimulus_opts
        )

    def create_recoverable_iterator(self, seq_len, batch_size):
        errors = SimpleQueue()
        dataset = self.create_generator(seq_len, _error_handler=errors.put)
        iterator = iter(
            dataset.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
        )
        return _RecoverableLGNIterator(iterator, errors)

    def create_batch_iterator(self, seq_len, batch_size, strategy):
        options = dict(self.stimulus_opts)
        seed = options.pop("seed", None)
        if seed is None and self.rnn.default_seed is not None:
            seed = self.rnn.default_seed + 10000
        return PerDeviceLGNIterator(
            self.lgn, seq_len, batch_size, strategy, seed, options
        )

    @staticmethod
    def module():
        return 'lgn_generator'

    @staticmethod
    def input_type():
        return 'spikes'

    def _resolve_cache_paths(self, kwargs):
        if not kwargs.get('cache_enabled', True):
            return {
                'spon_frs_path': None,
                'temp_krns_path': None,
                'spatial_krns_path': None,
            }

        cache_prefix = kwargs.get('cache_file', None)
        if cache_prefix:
            cache_prefix = Path(cache_prefix)
            cache_prefix.parent.mkdir(parents=True, exist_ok=True)
            cache_prefix = cache_prefix.with_suffix('')
        else:
            cache_dir = kwargs.get('cache_dir', None)
            if cache_dir:
                cache_root = Path(cache_dir)
            else:
                network_cache_file = getattr(self.input_network, '_cache_file', None)
                if network_cache_file:
                    cache_root = Path(network_cache_file).parent / 'lgn_cache'
                else:
                    cache_root = Path.cwd() / 'lgn_cache'

            cache_root.mkdir(parents=True, exist_ok=True)
            cache_key = kwargs.get('cache_key', None)
            if cache_key is None:
                n_inputs = getattr(self.input_network, 'n_nodes', 'unknown')
                cache_key = f'{self.population_name}_{n_inputs}_{self.row_size}x{self.col_size}'
            cache_prefix = cache_root / cache_key

        return {
            'spon_frs_path': str(cache_prefix.parent / f'{cache_prefix.name}.spontaneous.pkl'),
            'temp_krns_path': str(cache_prefix.parent / f'{cache_prefix.name}.temporal.pkl'),
            'spatial_krns_path': str(cache_prefix.parent / f'{cache_prefix.name}.spatial.pkl'),
        }


class _RecoverableLGNIterator:
    def __init__(self, iterator, errors):
        self.iterator = iterator
        self.errors = errors

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.iterator)
        except StopIteration:
            if not self.errors.empty():
                raise self.errors.get() from None
            raise


def _guard_generator(factory, error_handler):
    def generate():
        try:
            yield from factory()
        except (tf.errors.InvalidArgumentError, tf.errors.UnknownError) as error:
            if error_handler is None:
                raise
            # End the callback normally, then re-raise in the eager consumer.
            # This avoids TensorFlow printing a Python traceback before recovery.
            error_handler(error)

    return generate


def _stateless_seed_pair(seed, salt=0):
    if seed is None:
        return None
    max_int32 = 2**31 - 1
    seed_int = int(seed) % max_int32
    salt_int = int(salt) % max_int32
    return tf.constant([seed_int, (seed_int + salt_int) % max_int32], dtype=tf.int32)


def _fold_in_seed(seed_pair, value):
    # BFC/GPU intermittently fails inside the stateless_fold_in implementation
    # (StatelessRandomUniformFullIntV2 shape error) when called from tf.data
    # Python generators. Keep TF's fold-in semantics but run this tiny seed-mix
    # op on CPU; the downstream random sampling can still run on GPU.
    with tf.device('/CPU:0'):
        return tf.random.experimental.stateless_fold_in(
            seed_pair, tf.cast(value, tf.int32)
        )


def _sample_seed_pair(seed, salt=0, sample_idx=0, stream=0):
    seed_values = _sample_seed_values(seed, salt=salt, sample_idx=sample_idx, stream=stream)
    if seed_values is None:
        return None
    return tf.constant(seed_values, dtype=tf.int32)


def _sample_seed_values(seed, salt=0, sample_idx=0, stream=0):
    if seed is None:
        return None
    max_int32 = 2**31 - 1
    seed_int = int(seed) % max_int32
    mixed = (
        seed_int
        + int(salt) * 1009
        + int(sample_idx) * 9176
        + int(stream) * 131071
    ) % max_int32
    return mixed, (mixed + 104729) % max_int32


def _uniform_scalar(minval, maxval, seed_values=None, rng=None):
    scalar_rng = np.random.default_rng(seed_values) if seed_values is not None else rng
    if scalar_rng is None:
        scalar_rng = np.random.default_rng()
    return float(scalar_rng.uniform(minval, maxval))


def _as_scalar_tensor(value, dtype, name):
    value = tf.convert_to_tensor(value, dtype=dtype)
    return tf.ensure_shape(value, [])


def _tensorflow_uniform_scalar(minval, maxval, dtype, seed=None):
    with tf.device("/CPU:0"):
        if seed is None:
            value = tf.random.uniform(
                shape=[], minval=minval, maxval=maxval, dtype=dtype
            )
        else:
            value = tf.random.stateless_uniform(
                shape=[], seed=seed, minval=minval, maxval=maxval, dtype=dtype
            )
    return float(value.numpy())


@tf.function(jit_compile=True)
def movies_concat(movie, pre_delay, post_delay, dtype=tf.float32):
    # add an gray screen period before and after the movie
    z1 = tf.zeros(
        (pre_delay, movie.shape[1], movie.shape[2], movie.shape[3]), dtype=dtype
    )
    z2 = tf.zeros(
        (post_delay, movie.shape[1], movie.shape[2], movie.shape[3]), dtype=dtype
    )
    videos = tf.concat((z1, movie, z2), 0)
    return videos


def make_drifting_grating_stimulus(
    row_size=80,
    col_size=120,
    moving_flag=True,
    image_duration=100,
    cpd=0.05,
    temporal_f=2,
    theta=0,
    phase=0,
    contrast=1.0,
    dtype=tf.float32,
):
    """
    Create the grating movie with the desired parameters
    :param t_min: start time in seconds
    :param t_max: end time in seconds
    :param cpd: cycles per degree
    :param temporal_f: in Hz
    :param theta: orientation angle
    :return: Movie object of grating with desired parameters
    """
    #  Franz's code will accept something larger than 101 x 101 because of the
    #  kernel size.
    # row_size = row_size*2 # somehow, Franz's code only accept larger size; thus, i did the mulitplication
    # col_size = col_size*2
    frame_rate = tf.constant(1000, dtype=dtype)  # Hz
    # t_min = 0
    # t_max = tf.cast(image_duration, tf.float32) / 1000
    image_duration_f = tf.cast(image_duration, dtype=dtype)
    pi = tf.constant(np.pi, dtype=dtype)
    cpd = _as_scalar_tensor(cpd, dtype, "cpd")
    temporal_f = _as_scalar_tensor(temporal_f, dtype, "temporal_f")
    theta = _as_scalar_tensor(theta, dtype, "theta")
    phase = _as_scalar_tensor(phase, dtype, "phase")
    contrast = _as_scalar_tensor(contrast, dtype, "contrast")

    # assert contrast <= 1, "Contrast must be <= 1"
    # assert contrast > 0, "Contrast must be > 0"
    # tf.debugging.assert_less_equal(contrast, 1.0, message="Contrast must be <= 1")
    # tf.debugging.assert_greater(contrast, 0.0, message="Contrast must be > 0")

    # physical_spacing = 1. / (float(cpd) * 10)    #To make sure no aliasing occurs
    # 1 degree per pixel; LGN x/y are in pixel coords [0, size-1], so avoid linspace endpoint overshoot.
    # If you ever set physical_spacing != 1, you’ll need to rescale LGN x,y or change the stimulus grid size to keep alignment.
    # Otherwise, the movie shape and LGN coordinates will no longer match.
    physical_spacing = (
        1.0  # 1 degree, fixed for now. tf version lgn model need this to keep true cpd;
    )
    # row_range = tf.cast(tf.linspace(0.0, row_size, tf.cast(row_size / physical_spacing, tf.int32)), dtype=dtype)
    # col_range = tf.cast(tf.linspace(0.0, col_size, tf.cast(col_size / physical_spacing, tf.int32)), dtype=dtype)
    row_range = tf.cast(
        tf.range(0.0, tf.cast(row_size, dtype=tf.int32), delta=int(physical_spacing)),
        dtype=dtype,
    )
    col_range = tf.cast(
        tf.range(0.0, tf.cast(col_size, dtype=tf.int32), delta=int(physical_spacing)),
        dtype=dtype,
    )
    # number_frames_needed = int(round(frame_rate * t_max))
    # number_frames_needed = tf.cast(tf.math.round(frame_rate * t_max), tf.int32)
    # time_range = tf.cast(tf.linspace(0.0, t_max, number_frames_needed), dtype=dtype)
    number_frames_needed = tf.cast(tf.math.round(image_duration_f), tf.int32)
    time_range = tf.cast(tf.range(number_frames_needed), dtype=dtype) / frame_rate

    tt, yy, xx = tf.meshgrid(time_range, row_range, col_range, indexing="ij")

    # theta_rad = tf.constant(np.pi * (180 - theta) / 180.0, dtype=dtype) #Add negative here to match brain observatory angles!
    # phase_rad = tf.constant(np.pi * (180 - phase) / 180.0, dtype=dtype)
    theta_rad = pi * (180 - theta) / 180  # Convert to radians
    phase_rad = pi * (180 - phase) / 180  # Convert to radians

    xy = xx * tf.cos(theta_rad) + yy * tf.sin(theta_rad)
    data = contrast * tf.sin(2 * pi * (cpd * xy + temporal_f * tt) + phase_rad)

    if moving_flag:  # decide whether the gratings drift or they are static
        return data
    else:
        return tf.tile(data[0][tf.newaxis, ...], (image_duration, 1, 1))


class DriftingGratingLGN:
    """Graph-callable grating filtering, adapted from Javier's stim_dataset.py.

    ``lgn_backend`` selects the implementation: ``"auto"`` (default) uses the
    native exact-factorization grating operators
    (``custom_ops.lgn_grating_ops``) when a GPU and the built library are
    available and otherwise the TensorFlow movie -> spatial -> temporal path;
    ``"native"`` requires the operators and ``"tensorflow"`` forces the
    TensorFlow path. Both produce the same rates to float32 rounding and draw
    the same stateless float32 uniforms, so spikes agree up to probabilities
    within one ulp of a uniform. ``backend`` reports the resolved choice.
    """

    def __init__(
        self,
        lgn_network,
        seq_len,
        row_size=80,
        col_size=120,
        pre_delay=0,
        post_delay=0,
        temporal_f=2,
        cpd=0.04,
        contrast=0.8,
        rotation="ccw",
        billeh_phase=False,
        bmtk_compat=True,
        dtype=tf.float32,
        current_input=False,
        lgn_backend="auto",
        native_chunk=16,
    ):
        if lgn_backend not in ("auto", "native", "tensorflow"):
            raise ValueError(
                f'lgn_backend must be "auto", "native" or "tensorflow", got {lgn_backend!r}'
            )
        self.lgn = lgn_network
        self.seq_len = seq_len
        self.pre_delay = pre_delay
        self.post_delay = post_delay
        self.duration = seq_len - pre_delay - post_delay
        if self.duration < 0:
            raise ValueError("Grating delays must not exceed seq_len.")
        self.row_size = row_size
        self.col_size = col_size
        self.temporal_f = temporal_f
        self.cpd = cpd
        self.contrast = contrast
        self.rotation = rotation
        self.billeh_phase = billeh_phase
        self.bmtk_compat = bmtk_compat
        self.dtype = tf.as_dtype(dtype)
        self.current_input = current_input
        self.kernel = None
        if lgn_backend != "tensorflow":
            from ..custom_ops import lgn_grating_ops

            # The native coefficient operator accepts float16/float32 angles only.
            native_dtype = self.dtype in (tf.float16, tf.float32)
            if lgn_backend == "native" and not native_dtype:
                raise ValueError(
                    f'lgn_backend="native" requires dtype float16 or float32, got {self.dtype.name}.'
                )
            # Auto needs a usable GPU library, a supported dtype and a full LGN
            # (duck-typed stand-ins keep the TensorFlow path); an explicit request
            # fails loudly instead.
            if lgn_backend == "native" or (
                native_dtype and lgn_grating_ops.supports_lgn(lgn_network)
                and lgn_grating_ops.native_grating_lgn_available()
            ):
                self.kernel = lgn_grating_ops.GratingLGNKernel(
                    lgn_network, seq_len=seq_len, pre_delay=pre_delay, post_delay=post_delay,
                    temporal_f=temporal_f, cpd=cpd, contrast=contrast, rows=row_size,
                    cols=col_size, theta_sign=1.0 if rotation == "cw" else -1.0,
                    theta_offset=180.0 if billeh_phase else 0.0, bmtk_compat=bmtk_compat,
                    chunk=native_chunk,
                )
        self.backend = "native" if self.kernel is not None else "tensorflow"

    def _as_batch(self, orientation, phase):
        return tuple(
            tf.reshape(tf.cast(value, self.dtype), (1,)) for value in (orientation, phase)
        )

    def firing_rates(self, orientation, phase):
        if self.kernel is not None:
            rates = self.kernel.probabilities(*self._as_batch(orientation, phase), rates=True)
            return tf.cast(rates[0], self.dtype)
        theta = orientation if self.rotation == "cw" else -orientation
        if self.billeh_phase:
            theta += 180
        movie = make_drifting_grating_stimulus(
            row_size=self.row_size,
            col_size=self.col_size,
            image_duration=self.duration,
            cpd=self.cpd,
            temporal_f=self.temporal_f,
            theta=tf.cast(theta, self.dtype),
            phase=tf.cast(phase, self.dtype),
            contrast=self.contrast,
            dtype=self.dtype,
        )
        videos = movies_concat(
            movie[..., None], self.pre_delay, self.post_delay, self.dtype
        )
        # The LGN's own movie route (native movie operators when available) or
        # the TensorFlow spatial/temporal pair.
        if hasattr(self.lgn, "firing_rates"):
            return self.lgn.firing_rates(videos, self.bmtk_compat)
        return self.lgn.firing_rates_from_spatial(
            *self.lgn.spatial_response(videos, self.bmtk_compat)
        )

    def spikes(self, orientation, phase, spike_seed):
        if self.kernel is not None:
            if self.current_input:
                return tf.cast(
                    self.kernel.probabilities(*self._as_batch(orientation, phase))[0], self.dtype
                ) * 1.3
            return self.kernel.spikes(
                *self._as_batch(orientation, phase), tf.reshape(spike_seed, (1, 2)), tf.float32
            )[0]
        probabilities = 1 - tf.exp(-self.firing_rates(orientation, phase) / 1000.0)
        if self.current_input:
            return probabilities * 1.3
        uniform = tf.random.stateless_uniform(
            tf.shape(probabilities), seed=spike_seed, dtype=self.dtype
        )
        return uniform < probabilities

    def batch_spikes(self, orientation, phase, spike_seeds):
        if self.kernel is not None:
            theta = tf.cast(orientation[:, 0], self.dtype)
            if self.current_input:
                return tf.cast(self.kernel.probabilities(theta, tf.cast(phase, self.dtype)), self.dtype) * 1.3
            # The native op compares float32 uniforms; float16 uniforms have 1024
            # levels and would bias the spike rate upwards.
            return self.kernel.spikes(theta, tf.cast(phase, self.dtype), spike_seeds, tf.float32)
        return tf.map_fn(
            lambda sample: self.spikes(*sample),
            (orientation[:, 0], phase, spike_seeds),
            fn_output_signature=tf.TensorSpec(
                (self.seq_len, self.lgn.n_nodes),
                self.dtype if self.current_input else tf.bool,
            ),
            parallel_iterations=1,
        )


def create_drifting_grating_parameters(
    seed, orientation=None, phase=None, regular=False, dtype=tf.float32
):
    """Yield the existing seeded stimulus stream without rendering any movies."""
    if seed is None:
        raise ValueError(
            "Per-device LGN generation requires an explicit or run default seed."
        )
    base_seed = _stateless_seed_pair(seed, salt=1001)
    if orientation is not None:
        values = (
            orientation if pd.api.types.is_list_like(orientation) else [orientation]
        )
        orientations = tf.constant(values, dtype=dtype)
        if orientations.shape[0] == 0:
            raise ValueError("orientation must not be empty.")

    def sample(index):
        with tf.device("/CPU:0"):
            sample_seed = _fold_in_seed(base_seed, index)
            orientation_seed = _fold_in_seed(sample_seed, 0)
            phase_seed = _fold_in_seed(sample_seed, 1)
            spike_seed = _fold_in_seed(sample_seed, 2)
            if orientation is not None:
                theta = tf.gather(orientations, index % orientations.shape[0])
            elif regular:
                theta = tf.cast((index % 8) * 45, dtype)
            else:
                theta = tf.random.stateless_uniform(
                    (), orientation_seed, 0, 360, dtype=dtype
                )
            sample_phase = (
                tf.cast(phase, dtype)
                if phase is not None
                else tf.random.stateless_uniform((), phase_seed, 0, 360, dtype=dtype)
            )
            return tf.reshape(theta, (1,)), sample_phase, spike_seed

    options = tf.data.Options()
    options.deterministic = True
    return (
        tf.data.Dataset.range(np.iinfo(np.int64).max).map(sample).with_options(options)
    )


class PerDeviceLGNIterator:
    """Generate and retain each replica's LGN batch on its consuming device."""

    def __init__(self, lgn, seq_len, batch_size, strategy, seed, options):
        self.strategy = strategy
        self.batch_size = batch_size
        self.options = dict(options)
        try:
            self.devices = tuple(strategy.extended.worker_devices)
        except RuntimeError:
            self.devices = (
                "/GPU:0" if tf.config.list_logical_devices("GPU") else "/CPU:0",
            )
        if len(self.devices) != strategy.num_replicas_in_sync:
            raise ValueError("Per-device LGN requires a local single-worker strategy.")
        dtype = self.options.get("dtype", tf.float32)
        parameters = create_drifting_grating_parameters(
            seed,
            orientation=self.options.pop("orientation", None),
            phase=self.options.pop("phase", None),
            regular=self.options.pop("regular", False),
            dtype=dtype,
        )
        if self.options.pop("return_firing_rates", False):
            raise ValueError(
                "Per-device LGN input generation returns spikes or current, not rates."
            )
        self.parameters = iter(
            parameters.batch(batch_size, drop_remainder=True).prefetch(1)
        )
        self.generators = []
        for device in self.devices:
            with tf.device(device):
                local_lgn = copy(lgn)
                for name, value in vars(lgn).items():
                    setattr(
                        local_lgn,
                        name,
                        tf.nest.map_structure(
                            lambda item: (
                                tf.identity(item) if tf.is_tensor(item) else item
                            ),
                            value,
                        ),
                    )
                generator = DriftingGratingLGN(local_lgn, seq_len, **self.options)
                self.generators.append((generator, generator.batch_spikes))
        self._executor = (
            ThreadPoolExecutor(
                max_workers=len(self.devices), thread_name_prefix="dpointnet-lgn-device"
            )
            if len(self.devices) > 1
            else None
        )

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _generate_replica(self, replica, values):
        generator, generate = self.generators[replica]
        with tf.device(self.devices[replica]):
            spikes = generate(*values)
            signatures = {
                "orientation": tf.identity(values[0]),
                "contrast": tf.fill(
                    (self.batch_size, 1), tf.cast(generator.contrast, generator.dtype)
                ),
                "duration": tf.fill(
                    (self.batch_size, 1), tf.cast(generator.duration, generator.dtype)
                ),
                "phase": tf.reshape(tf.cast(values[1], generator.dtype), (self.batch_size, 1)),
            }
            return spikes, signatures

    def __iter__(self):
        return self

    def __next__(self):
        parameters = next(self.parameters)
        if self._executor is None:
            outputs = [self._generate_replica(0, parameters)]
        else:
            futures = [
                self._executor.submit(self._generate_replica, replica, parameters)
                for replica in range(len(self.devices))
            ]
            outputs = [future.result() for future in futures]
        return tf.nest.map_structure(
            lambda *values: self.strategy.experimental_distribute_values_from_function(
                lambda context: values[context.replica_id_in_sync_group]
            ),
            *outputs,
        )


def create_drifting_gratings_generator(
    lgn_network,
    seq_len,
    orientation=None,
    temporal_f=2,
    cpd=0.04,
    contrast=0.8,
    row_size=80,
    col_size=120,
    pre_delay=0,
    post_delay=0,
    current_input=False,
    regular=False,
    bmtk_compat=True,
    return_firing_rates=False,
    rotation="ccw",  # match reference V1_GLIF_model default (flags.rotation='ccw'); cw flips drift/orientation vs the OSI-loss tuning-angle convention
    billeh_phase=False,
    dtype=tf.float32,
    seed=None,
    phase=None,
    _error_handler=None,
    lgn_backend=None,
    native_chunk=None,
):
    # ``lgn_backend``/``native_chunk`` select the device route's implementation;
    # this host reference generator accepts and ignores them so one stimulus
    # option dictionary serves both routes (host warmup uses this generator even
    # when device generation is enabled).
    del lgn_backend, native_chunk

    # lgn = LGN(
    #     network=network,
    #     row_size=row_size, col_size=col_size
    # )

    duration =  seq_len - pre_delay - post_delay
    # Reference-matched stateless RNG (V1_GLIF_model/stim_dataset.py): build the base
    # stateless seed pair once, then fold in the sample index and per-stream id below.
    base_seed = None if seed is None else _stateless_seed_pair(int(seed), salt=1001)

    if orientation is not None:
        if not pd.api.types.is_list_like(orientation):
            orientation = [orientation]
        orientation_list_len = len(orientation)
    else:
        orientation_list_len = -1

    fixed_phase = phase

    def _g():
        sample_idx = 0
        while True:
            orientation_seed = None
            phase_seed = None
            spike_seed = None
            if base_seed is not None:
                # Reference schedule: fold the sample index into the base pair, then fold
                # in 0/1/2 to get the orientation / phase / spike-sampling sub-streams.
                sample_seed = _fold_in_seed(base_seed, sample_idx)
                orientation_seed = _fold_in_seed(sample_seed, 0)
                phase_seed = _fold_in_seed(sample_seed, 1)
                spike_seed = _fold_in_seed(sample_seed, 2)

            if orientation is None:
                # Generate randomly, keeping theta as a Tensor to match the reference
                # stim_dataset.generate_drifting_grating_tuning path.
                if regular:
                    sample_theta = float((sample_idx * 45) % 360)
                elif orientation_seed is None:
                    sample_theta = _tensorflow_uniform_scalar(0, 360, dtype)
                else:
                    sample_theta = _tensorflow_uniform_scalar(
                        0, 360, dtype, seed=orientation_seed
                    )
            else:
                sample_theta = float(orientation[sample_idx % orientation_list_len])

            movie_theta = sample_theta if rotation == "cw" else -sample_theta

            if billeh_phase:
                movie_theta += 180

            # Generate a random phase (reference-matched stateless schedule)
            if fixed_phase is not None:
                sample_phase = float(fixed_phase)
            elif phase_seed is None:
                sample_phase = _tensorflow_uniform_scalar(0, 360, dtype)
            else:
                sample_phase = _tensorflow_uniform_scalar(
                    0, 360, dtype, seed=phase_seed
                )
            sample_phase_tensor = tf.convert_to_tensor(sample_phase, dtype=dtype)
            orientation_target = np.asarray(
                [sample_theta], dtype=tf.as_dtype(dtype).as_numpy_dtype
            )

            movie = make_drifting_grating_stimulus(
                row_size=row_size,
                col_size=col_size,
                moving_flag=True,
                image_duration=duration,
                cpd=cpd,
                temporal_f=temporal_f,
                theta=movie_theta,
                phase=sample_phase_tensor,
                contrast=contrast,
                dtype=dtype,
            )

            movie = tf.expand_dims(movie, axis=-1)
            # Add an empty gray screen period before and after the movie
            videos = movies_concat(movie, pre_delay, post_delay, dtype=dtype)
            del movie

            # process spatial filters
            spatial = lgn_network.spatial_response(videos, bmtk_compat)
            del videos
            # process temporal filters and get firing rates
            firing_rates = lgn_network.firing_rates_from_spatial(*spatial)
            if return_firing_rates:
                # yield tf.constant(firing_rates, dtype=dtype, shape=(seq_len, n_input))
                results = firing_rates, orientation_target

            else:
                del spatial
                # sample rate
                # assuming dt = 1 ms
                _p = 1 - tf.exp(
                    -firing_rates / 1000.0
                )  # probability of having a spike before dt = 1 ms
                del firing_rates
                # _z = tf.cast(fixed_noise < _p, dtype)
                if current_input:
                    _z = _p * 1.3
                else:
                    if spike_seed is None:
                        _z = tf.random.uniform(tf.shape(_p), dtype=dtype) < _p
                    else:
                        _z = (
                            tf.random.stateless_uniform(
                                tf.shape(_p), seed=spike_seed, dtype=dtype
                            )
                            < _p
                        )
                del _p
                results = _z

            yield results, {
                "orientation": orientation_target,
                "contrast": tf.constant(contrast, dtype=dtype, shape=(1,)),
                "duration": tf.constant(duration, dtype=dtype, shape=(1,)),
                "phase": tf.reshape(tf.cast(sample_phase_tensor, dtype), (1,)),
            }
            sample_idx += 1

    if return_firing_rates or current_input:
        data_dtype = dtype
    else:
        data_dtype = tf.bool

    data_set = tf.data.Dataset.from_generator(
        _guard_generator(_g, _error_handler),
        output_signature=(
            tf.TensorSpec(shape=(seq_len, lgn_network.n_nodes), dtype=data_dtype),
            {
                'orientation': tf.TensorSpec(dtype=dtype, shape=(1,)), 
                'contrast': tf.TensorSpec(dtype=dtype, shape=(1,)), 
                'duration': tf.TensorSpec(dtype=dtype, shape=(1,)),
                'phase': tf.TensorSpec(dtype=dtype, shape=(1,)),
            }
        )
    )
    return data_set


def create_grey_screen_generator(
        row_size, 
        col_size, 
        seq_len,
        lgn_network=None,
        probabilities=None,
        contrast=0.0,
        current_input=False,
        bmtk_compat=True,
        return_firing_rates=False,
        dtype=tf.float32,
        seed=None,
        _error_handler=None,
    ):
    
    # lgn = LGN(
    #     network=network,
    #     row_size=row_size, col_size=col_size
    # )
    if probabilities is None:
        probabilities = compute_grey_screen_probabilities(
            lgn_network=lgn_network,
            row_size=row_size,
            col_size=col_size,
            seq_len=seq_len,
            contrast=contrast,
            bmtk_compat=bmtk_compat,
            dtype=dtype,
        )
    probabilities = tf.convert_to_tensor(probabilities, dtype=dtype)
    # Reference-matched stateless RNG (V1_GLIF_model/stim_dataset.generate_gray_screen_stimulus).
    base_seed = None if seed is None else _stateless_seed_pair(int(seed), salt=2001)

    def _g():
        sample_idx = 0
        while True:
            spike_seed = None
            if base_seed is not None:
                # Reference schedule: fold sample index then 0 for the spike sub-stream.
                sample_seed = _fold_in_seed(base_seed, sample_idx)
                spike_seed = _fold_in_seed(sample_seed, 0)

            if return_firing_rates:
                firing_rates = -1000.0 * tf.math.log(tf.maximum(1.0 - probabilities, tf.keras.backend.epsilon()))
                yield firing_rates, {'contrast': tf.constant(contrast, dtype=dtype, shape=(1,))}
            else:
                if current_input:
                    _z = probabilities * 1.3
                else:
                    if spike_seed is None:
                        _z = tf.random.uniform(tf.shape(probabilities), dtype=dtype) < probabilities
                    else:
                        _z = tf.random.stateless_uniform(
                            tf.shape(probabilities),
                            seed=spike_seed,
                            dtype=dtype
                        ) < probabilities

                yield _z, {'contrast': tf.constant(contrast, dtype=dtype, shape=(1,))}
            sample_idx += 1


    if return_firing_rates or current_input:
        data_dtype = dtype
    else:
        data_dtype = tf.bool

    data_set = tf.data.Dataset.from_generator(
        _guard_generator(_g, _error_handler),
        output_signature=(
            tf.TensorSpec(shape=probabilities.shape, dtype=data_dtype),
            {
                'contrast': tf.TensorSpec(dtype=dtype, shape=(1,))
            }
        )
        # output_signature=(
        #     tf.TensorSpec(shape=(seq_len, lgn.n_nodes)),
        #     # {
        #     #     'gs_value': tf.TensorSpec(dtype=dtype, shape=(1,))
        #     # }
        # )
    )
    return data_set


def compute_grey_screen_probabilities(
    lgn_network,
    row_size,
    col_size,
    seq_len,
    contrast=0.0,
    bmtk_compat=True,
    dtype=tf.float32,
    **kwargs,
):
    if lgn_network is None:
        raise ValueError('lgn_network is required when grey-screen probabilities are not already cached.')

    gray_screen = tf.ones((seq_len, row_size, col_size, 1), dtype=dtype)*contrast
    if hasattr(lgn_network, "firing_rates"):
        firing_rates = lgn_network.firing_rates(gray_screen, bmtk_compat)
    else:
        spatial = lgn_network.spatial_response(gray_screen, bmtk_compat)
        firing_rates = lgn_network.firing_rates_from_spatial(*spatial)
        del spatial
    del gray_screen
    probabilities = 1 - tf.exp(-firing_rates / 1000.0)
    return tf.convert_to_tensor(probabilities, dtype=dtype)
