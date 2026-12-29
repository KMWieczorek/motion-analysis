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


class Smoothstep(Function):
    """0 -> D over [t0, t0+T] with a quintic smoothstep (zero velocity and acceleration at both ends).
    Used for the 'distance' motor; the SolidWorks help does not state its profile, so this is our own choice."""
    def __init__(self, D, t0, T): self.D, self.t0, self.T = float(D), float(t0), float(T)
    def _s(self, t): return min(max((t - self.t0) / self.T, 0.0), 1.0)
    def value(self, t):
        s = self._s(t); return self.D * s**3 * (10 - 15 * s + 6 * s * s)
    def d1(self, t):
        s = self._s(t)
        return 0.0 if (t < self.t0 or t > self.t0 + self.T) else self.D / self.T * 30 * s * s * (1 - s) ** 2
    def d2(self, t):
        s = self._s(t)
        return 0.0 if (t < self.t0 or t > self.t0 + self.T) else self.D / self.T**2 * 60 * s * (1 - s) * (1 - 2 * s)


class Expression(Function):
    """Expression of time t, e.g. '0.5*sin(3*t)'; derivatives are symbolic (sympy)."""
    def __init__(self, text):
        import sympy as sp
        t = sp.Symbol("t")
        expr = sp.sympify(text, locals={"t": t})
        if expr.free_symbols - {t}:
            raise ValueError(f"unknown symbols in expression: {sorted(map(str, expr.free_symbols - {t}))}")
        self.text = text
        self._f = sp.lambdify(t, expr, "numpy")
        self._d1 = sp.lambdify(t, sp.diff(expr, t), "numpy")
        self._d2 = sp.lambdify(t, sp.diff(expr, t, 2), "numpy")
    def value(self, t): return float(self._f(t))
    def d1(self, t): return float(self._d1(t))
    def d2(self, t): return float(self._d2(t))
