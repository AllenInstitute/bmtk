"""Shared option parsing without changing individual option contracts."""

import warnings

import numpy as np


UNSET = object()


def timestep_ms(dt):
    """``dt`` without the widening error of narrow NumPy floats (``float32(0.1)`` is 0.1)."""
    if isinstance(dt, np.floating) and not isinstance(dt, float):
        return float(np.format_float_positional(dt))
    return dt


def require_run_timestep(dt, run_dt, setting):
    """Raise when ``setting`` asks for a timestep other than ``run.dt``."""
    if dt is not None and not np.isclose(
            float(timestep_ms(dt)), float(timestep_ms(run_dt)), rtol=1e-9, atol=0):
        raise ValueError(
            f"{setting} dt={dt} ms differs from run.dt={run_dt} ms. Set only run.dt; "
            "the cell and all inputs use it."
        )


def normalize_sonata_compression(compression):
    if compression is None:
        return None
    if isinstance(compression, str):
        if compression.lower() == "none":
            return None
        if compression in ("gzip", "lzf"):
            return compression
    elif isinstance(compression, (int, np.integer)) and not isinstance(compression, (bool, np.bool_)):
        if 1 <= compression <= 9:
            return int(compression)
    raise ValueError(
        "SONATA compression must be 'gzip', 'lzf', 'none', None, or an integer gzip level 1-9."
    )


def warn_clipped_delays(delays, max_delay, limit, steps, edges="recurrent", uncapped_limit=np.inf):
    """Warn when a positive ``max_delay`` shortens any synaptic delay; return the count.

    ``limit`` is the resolved cap in ms, ``uncapped_limit`` the limit the same model
    would use without a cap, and ``steps`` converts ms to the integer delay steps
    actually simulated. Only edges whose step count the cap itself reduces are
    counted, so a cap that changes nothing beyond uncapped quantization stays silent.
    """
    if max_delay is None or max_delay <= 0:
        return 0
    delays = np.asarray(delays, dtype=np.float64)
    over = delays[delays > limit]
    if over.size == 0:
        return 0
    capped = np.asarray(steps(np.full_like(over, limit)))
    uncapped = np.asarray(steps(np.minimum(over, uncapped_limit)))
    shortened = capped < uncapped
    clipped = int(np.count_nonzero(shortened))
    if clipped:
        warnings.warn(
            f"max_delay={max_delay:g} ms shortens {clipped} of {delays.size} {edges} synaptic "
            f"delays (longest {over[shortened].max():g} ms) to {limit:g} ms. Set "
            "rnn_cell_params.max_delay to at least the longest delay, or to null or 0 for "
            "no cap, to keep the network's delays.",
            RuntimeWarning,
            stacklevel=3,
        )
    return clipped


def resolve_renamed_option(
    name, value, legacy_name, legacy_value, default, transform=None, *, stacklevel=2
):
    if value is not UNSET and legacy_value is not UNSET:
        raise ValueError(f"Specify only {name} or its legacy alias {legacy_name}, not both.")
    if legacy_value is not UNSET:
        resolved = transform(legacy_value) if transform else legacy_value
        warnings.warn(
            f"{legacy_name} is deprecated; use {name} instead. "
            "The legacy alias retains its existing value-conversion semantics; "
            "see the gradient-control migration table before renaming it. "
            "No removal version is scheduled.",
            FutureWarning,
            stacklevel=stacklevel,
        )
        return resolved
    return default if value is UNSET else value


def resolve_precision_options(dtype, precision, cell_params):
    options = dict(cell_params)
    if precision is not None and not isinstance(precision, dict):
        raise ValueError("run.precision must be a dictionary of boolean switches.")
    switches = {} if precision is None else dict(precision)
    allowed = {"mixed_precision", "fp32_voltage_and_asc", "fp32_temporal_gradients"}
    unknown = switches.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown precision switches: {sorted(unknown)}")
    for name, value in switches.items():
        validate_bool_option(value, f"precision.{name}")
    resolved_dtype = "float16" if dtype is UNSET else dtype
    if "mixed_precision" in switches:
        selected = "float16" if switches["mixed_precision"] else "float32"
        if dtype is not UNSET and dtype != selected:
            raise ValueError("run.dtype conflicts with precision.mixed_precision.")
        resolved_dtype = selected
    mixed = resolved_dtype == "float16"
    state = options.get("state_precision", "selective" if mixed else "compute")
    temporal = options.get("temporal_gradient_precision", "compute")
    if "fp32_voltage_and_asc" in switches:
        selected = "selective" if mixed and switches["fp32_voltage_and_asc"] else "compute"
        if "state_precision" in options and state != selected:
            raise ValueError("state_precision conflicts with precision.fp32_voltage_and_asc.")
        state = selected
    if "fp32_temporal_gradients" in switches:
        selected = "float32" if mixed and switches["fp32_temporal_gradients"] else "compute"
        if "temporal_gradient_precision" in options and temporal != selected:
            raise ValueError(
                "temporal_gradient_precision conflicts with precision.fp32_temporal_gradients."
            )
        temporal = selected
    if mixed and temporal == "float32" and state != "selective":
        raise ValueError("FP32 temporal gradients require fp32_voltage_and_asc=True.")
    options["state_precision"] = state
    options["temporal_gradient_precision"] = temporal
    report = {
        "compute_dtype": resolved_dtype,
        "state_precision": state,
        "temporal_gradient_precision": temporal,
        "requested_switches": switches,
    }
    return resolved_dtype, options, report


def validate_bool_option(value, name, *, allow_auto=False, unwrap_numpy=False):
    if unwrap_numpy and isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if value is True or value is False:
        return value
    if allow_auto:
        if isinstance(value, (bytes, np.bytes_)):
            try:
                value = value.decode("utf-8")
            except UnicodeDecodeError:
                pass
        if isinstance(value, (str, np.str_)) and value == "auto":
            return "auto"
        raise ValueError(f'{name} must be true, false, or "auto".')
    raise ValueError(f"{name} must be true or false.")


def require_one_ms_timestep(rnn, name):
    """Raise for a component whose arithmetic assumes one timestep per millisecond."""
    dt = getattr(rnn, "dt", None)
    if dt is not None and abs(float(dt) - 1.0) > 1e-9:
        raise ValueError(f"{name} supports only run.dt=1.0 ms; got {dt} ms.")
