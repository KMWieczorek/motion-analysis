"""Time functions with analytic first and second derivatives (motor and force profiles)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PPoly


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
    """Interpolated data set: 'akima', 'cubic' or 'linear' (the three SolidWorks methods). Outside the data the end value is held."""
    def __init__(self, t, y, method="akima"):
        t = np.asarray(t, float); y = np.asarray(y, float)
        if len(t) < 2 or len(t) != len(y) or np.any(np.diff(t) <= 0): raise ValueError("data points: needs at least 2 rows with rising times")
        self.method = method
        if method == "akima": f = Akima1DInterpolator(t, y)
        elif method == "cubic": f = CubicSpline(t, y)
        elif method == "linear": f = PPoly(np.array([np.diff(y) / np.diff(t), y[:-1]]), t)
        else: raise ValueError(method)
        self._t, self._y, self._f = t, y, f; self._d1, self._d2 = f.derivative(1), f.derivative(2)
    def value(self, t): return float(self._f(min(max(t, self._t[0]), self._t[-1])))
    def d1(self, t): return float(self._d1(t)) if self._t[0] <= t <= self._t[-1] else 0.0
    def d2(self, t): return float(self._d2(t)) if self._t[0] <= t <= self._t[-1] and self.method != "linear" else 0.0
    @property
    def breaks(self): return list(self._t)


# Segment types and shapes from the SolidWorks 2022 help, r_segment_type_function_defs: s(x) from 0 to 1 on x = 0..1.
# "Cycloidal" is listed there with the same formula as Quarter-Cosine; a true cycloid is x - sin(2 pi x)/(2 pi), added here as "Cycloid (true)".
_P = np.polynomial.Polynomial
def _poly(*c): p = _P(c); return p, p.deriv(1), p.deriv(2)
_h, _pi = np.pi / 2, np.pi
_qc = (lambda x: 1 - np.cos(_h * x), lambda x: _h * np.sin(_h * x), lambda x: _h * _h * np.cos(_h * x))
SEGMENTS = {
    "Cubic": _poly(0, 0, 3, -2),
    "Quarter-Sine": (lambda x: np.sin(_h * x), lambda x: _h * np.cos(_h * x), lambda x: -_h * _h * np.sin(_h * x)),
    "Quarter-Cosine": _qc,
    "Half-Cosine": (lambda x: (1 - np.cos(_pi * x)) / 2, lambda x: _pi / 2 * np.sin(_pi * x), lambda x: _pi**2 / 2 * np.cos(_pi * x)),
    "3-4-5-Polynomial": _poly(0, 0, 0, 10, -15, 6),
    "4-5-6-7-Polynomial": _poly(0, 0, 0, 0, 35, -84, 70, -20),
    "5-6-7-8-9-Polynomial": _poly(0, 0, 0, 0, 0, 126, -420, 540, -315, 70),
    "Cycloidal": _qc,
    "Quadratic": _poly(0, 0, 1),
    "Linear": _poly(0, 1),
    "Cycloid (true)": (lambda x: x - np.sin(2 * _pi * x) / (2 * _pi), lambda x: 1 - np.cos(2 * _pi * x), lambda x: 2 * _pi * np.sin(2 * _pi * x)),
}


class Segments(Function):
    """Piecewise profile: starts at (x0, y0); rows = [end x, value at end, type]. Holds the end values outside."""
    def __init__(self, rows, x0=0.0, y0=0.0):
        self.x = np.array([x0] + [r[0] for r in rows], float); self.y = np.array([y0] + [r[1] for r in rows], float)
        if not len(rows) or np.any(np.diff(self.x) <= 0): raise ValueError("segments: every segment must end later than it starts")
        for r in rows:
            if r[2] not in SEGMENTS: raise ValueError(f"unknown segment type '{r[2]}'")
        self.s = [SEGMENTS[r[2]] for r in rows]
    def _at(self, t, n):
        if t < self.x[0] or t > self.x[-1]: return 0.0 if n else float(self.y[0] if t < self.x[0] else self.y[-1])
        k = min(max(int(np.searchsorted(self.x, t, side="right")) - 1, 0), len(self.s) - 1); L = self.x[k + 1] - self.x[k]; d = self.y[k + 1] - self.y[k]
        return float((self.y[k] if n == 0 else 0.0) + d * self.s[k][n]((t - self.x[k]) / L) / L**n)
    def value(self, t): return self._at(t, 0)
    def d1(self, t): return self._at(t, 1)
    def d2(self, t): return self._at(t, 2)
    @property
    def breaks(self): return list(self.x)


class Step(Segments):
    """Force profile 'step': initial value, then a smooth (cubic) change to the final value between start and end time."""
    def __init__(self, initial, final, start, end): super().__init__([[end, final, "Cubic"]], start, initial)


class Cyclic(Function):
    """f as a function of cycle angle (deg), repeated every T seconds."""
    def __init__(self, f, T):
        if T <= 0: raise ValueError("cycle time must be above 0")
        self.f, self.T, self.k = f, float(T), 360.0 / T
    def _x(self, t): return (t % self.T) * self.k
    def value(self, t): return self.f.value(self._x(t))
    def d1(self, t): return self.k * self.f.d1(self._x(t))
    def d2(self, t): return self.k**2 * self.f.d2(self._x(t))
    @property
    def breaks(self): return [b / self.k for b in getattr(self.f, "breaks", [])] + [0.0, self.T]


class Integral(Function):
    """Displacement whose speed is f (n = 1) or whose acceleration is f (n = 2); starts at 0, with speed 0 for n = 2.
    10-point Gauss integration between grid points and the corners of f; results are stored as the time advances."""
    H = 0.01
    _gx, _gw = np.polynomial.legendre.leggauss(10)
    def __init__(self, f, n):
        self.f, self.n = f, n; self.g = [0.0]; self.I = [(0.0, 0.0)]                   # (integral, double integral) at grid points
        self.T = f.T if isinstance(f, Cyclic) else None; self.br = sorted(b for b in getattr(f, "breaks", []) if b > 0)
    def _piece(self, a, b):
        i = j = 0.0; off = 0.0 if self.T is None else self.T * np.floor((0.5 * (a + b)) / self.T)
        cuts = [a] + [c + off for c in self.br if a + 1e-13 < c + off < b - 1e-13] + [b]
        for p, q in zip(cuts, cuts[1:]):
            x = 0.5 * (p + q) + 0.5 * (q - p) * self._gx; w = 0.5 * (q - p) * self._gw; y = np.array([self.f.value(v) for v in x])
            i += float(w @ y); j += float(w @ (y * (b - x)))
        return i, j
    def _both(self, t):
        if t < 0: return 0.0, 0.0
        while self.g[-1] + self._step() <= t:
            a, h = self.g[-1], self._step(); i, j = self._piece(a, a + h); I, J = self.I[-1]; self.I.append((I + i, J + I * h + j)); self.g.append(a + h)
        k = int(np.searchsorted(self.g, t, side="right")) - 1; a = self.g[k]; I, J = self.I[k]
        if t <= a: return I, J
        i, j = self._piece(a, t); return I + i, J + I * (t - a) + j
    def _step(self): return self.H if self.T is None else self.T / np.ceil(self.T / self.H)
    def value(self, t): return self._both(t)[self.n - 1]
    def d1(self, t): return self.f.value(t) if self.n == 1 else self._both(t)[0]
    def d2(self, t): return self.f.d1(t) if self.n == 1 else self.f.value(t)


def corners(f, t_end):
    """Times where the speed of a motor function jumps (infinite force in a rigid model). Checks the corners of tabulated profiles."""
    g = f.f if isinstance(f, Integral) else f; T = g.T if isinstance(g, Cyclic) else None; br = sorted(set(getattr(g, "breaks", []))); out = []
    if T: br = sorted({b + k * T for b in br for k in range(int(t_end / T) + 1)})
    m = f.value if isinstance(f, Integral) and f.n == 2 else f.d1
    if isinstance(f, Integral) and f.n == 2: return []
    for b in br:
        if not 1e-9 < b < t_end - 1e-9: continue
        e = 1e-7 * max(1.0, b); a, c = m(b - e), m(b + e)
        if abs(a - c) > 1e-3 * max(abs(a), abs(c)) and abs(a - c) > 1e-4: out.append(float(b))
    return out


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
