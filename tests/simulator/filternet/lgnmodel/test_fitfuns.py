from math import pi
from unittest.mock import patch

import numpy as np

from bmtk.simulator.filternet.lgnmodel import fitfuns


def _scalar_ff(x, c, dc):
    m = []
    for i in range(np.size(x, 0)):
        val = (np.cos(np.max([-pi, np.min([pi, (x[i] - c[i]) * pi / dc / 2])])) + 1) / 2
        m.append(val)
    return np.array(m)


def test_ff_matches_scalar_reference_across_dtypes_and_edge_shapes():
    x = np.linspace(-10.0, 10.0, 25)
    c = np.zeros_like(x)
    for x_in, c_in, tol in (
        (x, c, 1e-12),
        (x.astype(np.float32), c.astype(np.float32), 1e-6),
        (x.tolist(), c.tolist(), 1e-12),
        (np.array([1.0]), np.array([0.0, 1.0, 2.0]), 1e-12),
        (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 1e-12),
    ):
        actual = fitfuns.ff(x_in, c_in, 2.5)
        expected = _scalar_ff(x_in, c_in, 2.5)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def test_make_basis_stim_kernel_matches_scalar_reference():
    kbasprs = {
        'neye': 2,
        'ncos': 2,
        'kpeaks': [0.0, 5.0],
        'b': 1.0,
        'delays': np.array([[0, 0]]),
    }
    actual = fitfuns.makeBasis_StimKernel(kbasprs, 60)
    with patch.object(fitfuns, 'ff', _scalar_ff):
        expected = fitfuns.makeBasis_StimKernel(kbasprs, 60)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
