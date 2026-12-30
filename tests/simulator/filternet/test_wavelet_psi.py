import numpy as np
import pytest

from bmtk.simulator.filternet.default_setters.cell_loaders import get_wavelet_params


class WaveletNode(object):
    """A node with no per-node overrides, so every value comes from dynamics_params."""

    t_mod_freq = 5.0
    sp_mod_freq = 0.0
    sigma_f = None
    b_t = None
    order_t = None
    amplitude = None
    psi = None
    delay = 5
    direction = None


DYNAMICS_PARAMS = {'b_t': 7, 'order_t': 3, 'amplitude': 150, 'direction': 0, 'sigma_f': 1.0}


def psi_of(value):
    return get_wavelet_params(WaveletNode(), dict(DYNAMICS_PARAMS, psi=value))[5]


@pytest.mark.parametrize('value,expected', [
    ('-pi/2', -np.pi / 2),
    ('pi', np.pi),
    ('3*pi/2', 3 * np.pi / 2),
    ('pi / 4 + 0.5', np.pi / 4 + 0.5),
    ('0', 0.0),
    ('-1.25', -1.25),
    (0.75, 0.75),
])
def test_psi_accepts_numbers_and_pi_arithmetic(value, expected):
    assert psi_of(value) == pytest.approx(expected)


@pytest.mark.parametrize('value', [
    "__import__('os').system('true') or 0",
    "np.pi",
    "abs(-1)",
    "1 if True else 0",
    "2 ** 1000000",
    "",
])
def test_psi_refuses_anything_but_numbers_and_pi(value):
    # A model's psi used to go to eval() (#519).
    with pytest.raises(ValueError, match='psi'):
        psi_of(value)


def test_psi_expression_is_not_evaluated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / 'ran'
    with pytest.raises(ValueError):
        psi_of("open('ran', 'w').close() or 0")
    assert not marker.exists()
