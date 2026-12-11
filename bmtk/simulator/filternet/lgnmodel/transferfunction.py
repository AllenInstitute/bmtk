from functools import lru_cache

from sympy.utilities.lambdify import lambdify
from sympy import Matrix
import sympy.parsing.sympy_parser as symp
import sympy.abc
import numpy as np


def _compile_transfer(symbols, expression):
    modules = [{'Heaviside': lambda x, y=0.5: np.heaviside(x, 0.5)}, 'numpy', 'sympy']
    parsed = symp.parse_expr(expression)
    closure = lambdify(symbols, parsed, modules=modules)
    # Restrict array dispatch to pointwise ops whose NumPy closure matches scalar evaluation.
    if (isinstance(symbols, sympy.Symbol) and isinstance(parsed, sympy.Expr)
            and parsed.free_symbols == {symbols}):
        pointwise = (sympy.Symbol, sympy.Rational, sympy.Float, sympy.Add, sympy.Mul, sympy.Heaviside)
        closure._supports_float64_samples = all(
            isinstance(node, pointwise) for node in sympy.preorder_traversal(parsed)
        )
    return closure


_compile_cached_transfer = lru_cache()(_compile_transfer)


def _transfer_closure(symbols, expression):
    if isinstance(symbols, sympy.Symbol):
        return _compile_cached_transfer(symbols, expression)
    if isinstance(symbols, (tuple, list)) and all(isinstance(symbol, sympy.Symbol) for symbol in symbols):
        return _compile_cached_transfer(tuple(symbols), expression)
    return _compile_transfer(symbols, expression)


class ScalarTransferFunction(object):
    def __init__(self, transfer_function_string, symbol=sympy.abc.s):
        self.symbol = symbol
        self.transfer_function_string = transfer_function_string
        self.closure = _transfer_closure(self.symbol, transfer_function_string)

    def __call__(self, s):
        return self.closure(s)
    
    def to_dict(self):
        return {'class': (__name__, self.__class__.__name__), 'function': self.transfer_function_string}
        
    def imshow(self, rates, times=None, show=True):
        import matplotlib.pyplot as plt

        vals = [self(rate) for rate in rates]
        times = np.linspace(0.0, 1.0, len(rates)) if times is None else times

        fig, ax1 = plt.subplots()
        ax1.set_xlabel('time (seconds)')
        ax1.set_ylabel(str(self.symbol), color='b')
        ax1.plot(times, rates, '--b')
        ax1.tick_params(axis='y', labelcolor='b')

        ax2 = ax1.twinx()
        ax2.set_ylabel('transform', color='r')
        ax2.plot(times, vals, 'r')
        ax2.tick_params(axis='y', labelcolor='r')

        plt.title(self.transfer_function_string)
        if show:
            plt.show()
        

def evaluate_scalar_samples(transfer, samples):
    if (type(transfer) is ScalarTransferFunction and isinstance(samples, np.ndarray)
            and samples.ndim == 1 and samples.dtype == np.float64
            and getattr(transfer.closure, '_supports_float64_samples', False)):
        return list(transfer.closure(samples))
    return [transfer(sample) for sample in samples]


class MultiTransferFunction(object):
    def __init__(self, symbol_tuple, transfer_function_string):
        self.symbol_tuple = symbol_tuple
        self.transfer_function_string = transfer_function_string
        self.closure = _transfer_closure(self.symbol_tuple, transfer_function_string)

    def __call__(self, *s):
        if isinstance(s[0], (float,)):
            return self.closure(*s)
        else:
            return np.array(list(map(lambda x: self.closure(*x), zip(*s))))
    
    def to_dict(self):
        return {'class': (__name__, self.__class__.__name__), 'function': self.transfer_function_string}
