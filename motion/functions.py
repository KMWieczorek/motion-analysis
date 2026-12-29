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


class CamTable(Function):
    """Cam lift over one turn from (angle, lift) points: periodic cubic spline. x is the cam angle in rad, lift is zero at x = 0."""
    def __init__(self, angle_deg, lift):
        a = np.radians(np.asarray(angle_deg, float)); y = np.asarray(lift, float)
        if len(a) < 3 or np.any(np.diff(a) <= 0) or a[-1] - a[0] > 2 * np.pi + 1e-9:
            raise ValueError("cam table: needs at least 3 rows, rising angles, within one turn")
        if a[-1] - a[0] < 2 * np.pi - 1e-9: a = np.r_[a, a[0] + 2 * np.pi]; y = np.r_[y, y[0]]
        elif abs(y[-1] - y[0]) > 1e-12: raise ValueError("cam table: the lift after one full turn must equal the first lift")
        else: y = np.r_[y[:-1], y[0]]
        self._f = CubicSpline(a, y, bc_type="periodic"); self._d1, self._d2 = self._f.derivative(1), self._f.derivative(2)
        self._y0 = float(self._f(0.0))
    def value(self, x): return float(self._f(x)) - self._y0
    def d1(self, x): return float(self._d1(x))
    def d2(self, x): return float(self._d2(x))


class CamRise(Function):
    """Rise, dwell, fall, dwell cam. Rise and fall are quintic (3-4-5 polynomial: no jumps in speed or acceleration).
    Angles in rad; start = cam angle at which the rise begins."""
    def __init__(self, lift, rise, dwell, fall, start=0.0):
        if min(rise, fall) <= 0 or dwell < 0 or rise + dwell + fall > 2 * np.pi + 1e-9:
            raise ValueError("cam: rise and fall must be above 0 and rise + dwell + fall at most 360 degrees")
        self.p = float(start); self.up = Smoothstep(lift, 0.0, rise); self.dn = Smoothstep(-lift, rise + dwell, fall)
        self._y0 = self._sum("value", 0.0)
    def _sum(self, m, x):
        u = (x - self.p) % (2 * np.pi); return getattr(self.up, m)(u) + getattr(self.dn, m)(u)
    def value(self, x): return self._sum("value", x) - self._y0
    def d1(self, x): return self._sum("d1", x)
    def d2(self, x): return self._sum("d2", x)
