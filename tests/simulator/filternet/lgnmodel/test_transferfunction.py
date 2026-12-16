from unittest.mock import patch

import numpy as np
import sympy.abc
import sympy.parsing.sympy_parser as symp

from bmtk.simulator.filternet.lgnmodel import cursor as cursor_mod, transferfunction


def test_heaviside():
    tf = transferfunction.ScalarTransferFunction('Heaviside(s+1.05)*(s+1.05)', symbol=sympy.abc.s)

    assert(tf(1.0) == 1.0+1.05)
    assert(tf(0.0) == 1.05)
    assert(tf(-1.049) > 0)
    assert(tf(-1.05) == 0)
    assert(tf(-2.0) == 0)


def test_heaviside_boundary_vector_vs_scalar():
    tf = transferfunction.ScalarTransferFunction('Heaviside(s)', symbol=sympy.abc.s)
    samples = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    result = transferfunction.evaluate_scalar_samples(tf, samples)
    assert isinstance(result, list)
    assert result == [0.0, 0.5, 1.0]
    assert transferfunction.evaluate_scalar_samples(tf, samples.tolist()) == [0.0, 0.5, 1.0]


def test_transfer_compilation_cache():
    transferfunction._compile_cached_transfer.cache_clear()
    with patch.object(symp, 'parse_expr', wraps=symp.parse_expr) as parse_expr:
        transferfunction.ScalarTransferFunction('Heaviside(s+1.05)*(s+1.05)', symbol=sympy.abc.s)
        transferfunction.ScalarTransferFunction('Heaviside(s+1.05)*(s+1.05)', symbol=sympy.abc.s)
        transferfunction.ScalarTransferFunction('Heaviside(s+2.0)*(s+2.0)', symbol=sympy.abc.s)
        transferfunction.MultiTransferFunction((sympy.abc.s, sympy.abc.t), 's + t')
        transferfunction.MultiTransferFunction((sympy.abc.s, sympy.abc.t), 's + t')
        assert parse_expr.call_count == 3


def test_evaluate_scalar_samples_fallback_for_subclass_and_callable():
    seen = []

    class CustomScalar(transferfunction.ScalarTransferFunction):
        def __call__(self, s):
            seen.append(float(s))
            return super().__call__(s)

    class ScalarOnlyCallable(object):
        def __call__(self, s):
            if isinstance(s, np.ndarray):
                raise AssertionError('Expected scalar element iteration')
            return float(s) * 2.0

    samples = np.array([1.0, 2.0], dtype=np.float64)
    custom = CustomScalar('Heaviside(s) * s', symbol=sympy.abc.s)
    assert transferfunction.evaluate_scalar_samples(custom, samples) == [1.0, 2.0]
    assert seen == [1.0, 2.0]

    assert transferfunction.evaluate_scalar_samples(ScalarOnlyCallable(), samples) == [2.0, 4.0]
    assert cursor_mod.SeparableLNUnitCursor is not None


if __name__ == '__main__':
    tf = transferfunction.ScalarTransferFunction('Heaviside(s+1.05)*(s+1.05)', symbol=sympy.abc.s)
    tf.imshow(np.linspace(-10.0, 10.0), np.linspace(-10.0, 10.0))
