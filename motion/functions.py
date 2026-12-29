"""Time functions with analytic first and second derivatives (motor and force profiles)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline


class Function:
    """f(t) with derivatives. Subclasses override value, d1, d2."""

    def value(self, t): raise NotImplementedError
    def d1(self, t): raise NotImplementedError
    def d2(self, t): raise NotImplementedError
    def __call__(self, t): return self.value(t)


class Constant(Function):
    def __init__(self, c): self.c = float(c)
    def value(self, t): return self.c
    def d1(self, t): return 0.0
    def d2(self, t): return 0.0


class Linear(Function):
    """offset + rate * t (constant-speed motor displacement)."""
    def __init__(self, rate, offset=0.0): self.rate, self.offset = float(rate), float(offset)
    def value(self, t): return self.offset + self.rate * t
    def d1(self, t): return self.rate
    def d2(self, t): return 0.0


class Harmonic(Function):
    """offset + amplitude * sin(2 pi freq t + phase)  (SolidWorks 'oscillating' / 'harmonic')."""
    def __init__(self, amplitude, freq_hz, phase=0.0, offset=0.0):
        self.A, self.w, self.ph, self.c = float(amplitude), 2 * np.pi * float(freq_hz), float(phase), float(offset)
    def value(self, t): return self.c + self.A * np.sin(self.w * t + self.ph)
    def d1(self, t): return self.A * self.w * np.cos(self.w * t + self.ph)
    def d2(self, t): return -self.A * self.w ** 2 * np.sin(self.w * t + self.ph)


class Data(Function):
    """Interpolated data set: 'akima', 'cubic' or 'linear' (the three SolidWorks methods)."""
    def __init__(self, t, y, method="akima"):
        t = np.asarray(t, float); y = np.asarray(y, float)
        self.method = method
        if method == "akima": self._f = Akima1DInterpolator(t, y)
        elif method == "cubic": self._f = CubicSpline(t, y)
        elif method == "linear":
            self._f = lambda x: np.interp(x, t, y)
        else: raise ValueError(method)
        self._t, self._y = t, y
        if method != "linear":
            self._d1, self._d2 = self._f.derivative(1), self._f.derivative(2)
    def value(self, t): return float(self._f(t))
    def d1(self, t):
        if self.method == "linear":
            i = min(max(np.searchsorted(self._t, t) - 1, 0), len(self._t) - 2)
            return float((self._y[i + 1] - self._y[i]) / (self._t[i + 1] - self._t[i]))
        return float(self._d1(t))
    def d2(self, t): return 0.0 if self.method == "linear" else float(self._d2(t))


class Scaled(Function):
    """k*f(t) + offset."""
    def __init__(self, f, k=1.0, offset=0.0): self.f, self.k, self.o = f, k, offset
    def value(self, t): return self.k * self.f.value(t) + self.o
    def d1(self, t): return self.k * self.f.d1(t)
    def d2(self, t): return self.k * self.f.d2(t)


def as_function(x) -> Function:
    return x if isinstance(x, Function) else Constant(x)
