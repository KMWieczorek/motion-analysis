"""Path mate (SolidWorks help: path mate, c_motion_along_path): a point of part B stays on a curve fixed on part A. Options: B keeps its direction to
the curve ("follow path" for pitch and yaw) and does not roll about it. The motor moves the point along the curve, in metres of arc length.

The curve is a quintic spline over points spaced evenly along the arc. Where a drawn path changes its curvature at once (line to arc) the spline
spreads the change over about one point spacing. Past the ends of an open curve the path goes on straight.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline

from .core import Constraint, cross, perpendicular_pair


class Path:
    def __init__(self, points, closed=False):
        P = np.asarray(points, float)
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2: raise ValueError("a path needs at least two points with x, y and z")
        if closed and np.linalg.norm(P[0] - P[-1]) > 1e-9: P = np.vstack([P, P[:1]])
        L = np.linalg.norm(np.diff(P, axis=0), axis=1); size = L.sum()
        if size <= 0: raise ValueError("the path has no length")
        keep = np.r_[True, L > 1e-9 * size]; P = P[keep]
        if closed: P[-1] = P[0]
        if closed and len(P) < 4: raise ValueError("a closed path needs at least three different points")
        x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        f = make_interp_spline(x, P, k=5, bc_type="periodic" if closed else None) if len(P) >= 12 else CubicSpline(x, P, bc_type="periodic" if closed else "natural") if len(P) > 2 else (lambda q: P[0] + np.outer(q / x[-1], P[1] - P[0]))
        n = int(np.clip(2 * len(P), 200, 2000))
        for _ in range(3):                                                   # points at equal arc length
            u = np.linspace(0, x[-1], 20 * n + 1); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f(u), axis=0), axis=1))]; q = f(np.interp(np.linspace(0, s[-1], n + 1), s, u))
            if closed: q[-1] = q[0]
            x = np.linspace(0, s[-1], n + 1); f = make_interp_spline(x, q, k=5, bc_type="periodic" if closed else None)
        self.L, self.closed, self.x, self.p, self.h = float(x[-1]), closed, x, q, float(x[-1]) / n
        c = np.array([(f.derivative(k) if k else f)(x[:-1]) / math.factorial(k) for k in range(6)])         # polynomial of every interval, powers of s - x[k]
        self.c = np.array([[c[p + d] * (math.factorial(p + d) / math.factorial(p)) if p + d < 6 else 0 * c[0] for p in range(6)] for d in range(4)]).transpose(2, 0, 3, 1)

    def at(self, s):
        """Point, first, second and third derivative at the arc length s."""
        if self.closed: s = s % self.L
        elif not 0 <= s <= self.L:
            e = min(max(s, 0.0), self.L); c, d, _, _ = self.at(e); z = np.zeros(3); return c + (s - e) * d, d, z, z
        k = min(int(s / self.h), len(self.c) - 1); q = s - self.x[k]; return self.c[k] @ np.array([1.0, q, q * q, q**3, q**4, q**5])

    def nearest(self, p, near=None):
        """Arc length of the closest point; near: start of the search (stays on this stretch of the curve)."""
        s = self.x[int(np.argmin(np.linalg.norm(self.p - p, axis=1)))] if near is None else near
        for _ in range(30):
            c, d, dd, _ = self.at(s); g = d @ (p - c); h = d @ d - dd @ (p - c); ds = g / (h if h > 0.2 else 1.0); ds = min(max(ds, -0.05 * self.L), 0.05 * self.L); s += ds
            if abs(ds) < 1e-14 * self.L + 1e-15: break
        return s


class PathCoord:
    """Distance travelled along the path, 0 at the start pose. Carried as an extra solver state (S.aux), so laps are counted."""
    kind = "rot"

    def __init__(self, path, i, j, sj, s0): self.path, self.i, self.j, self.sj, self.s0, self.k = path, i, j, sj, s0, None; self.key = None

    def geom(self, S):
        i, j = self.i, self.j; key = (S.r[i].tobytes(), S.A[i].tobytes(), S.r[j].tobytes(), S.A[j].tobytes(), float(S.aux[self.k]))       # asked for several times per step
        if key != self.key: self.last = self._geom(S); self.key = key
        return self.last

    def _geom(self, S):
        A = S.A[self.i]; b = S.A[self.j] @ self.sj; d = S.r[self.j] + b - S.r[self.i]; s = self.path.nearest(A.T @ d, S.aux[self.k] + self.s0)
        c = self.path.at(s); c1 = A @ c[1]; m = np.sqrt(c1 @ c1); return s, b, d, d - A @ c[0], c1 / m, m, A @ c[2], A @ c[3]

    def bias(self, S, b, d):
        """Velocity of the point seen from part A, and its acceleration without the terms that contain body accelerations."""
        wi, wj = S.w[self.i], S.w[self.j]; v = S.v[self.j] + cross(wj, b) - S.v[self.i] - cross(wi, d)
        return v, cross(wj, cross(wj, b)) - cross(wi, cross(wi, d)) - 2 * cross(wi, v)

    def row(self, n, b, d): return [(self.i, np.r_[-n, -cross(d, n)]), (self.j, np.r_[n, cross(b, n)])]
    def value(self, S): return self.geom(S)[0] - self.s0
    def rate(self, S): s, b, d, _, u, m, _, _ = self.geom(S); return u @ self.bias(S, b, d)[0] / m
    def jac(self, S): s, b, d, _, u, m, _, _ = self.geom(S); return [(k, x / m) for k, x in self.row(u, b, d)]
    def quad(self, S): s, b, d, _, u, m, c2, _ = self.geom(S); v, a = self.bias(S, b, d); return (u @ a - u @ c2 * (u @ v / m) ** 2) / m


class OnPath(Constraint):
    rows = 2

    def __init__(self, x): self.x, self.i, self.j = x, x.i, x.j
    def phi(self, S, t): g = self.x.geom(S); return np.array([n @ g[3] for n in perpendicular_pair(g[4])])

    def blocks(self, S, t):
        g = self.x.geom(S); r = [self.x.row(n, g[1], g[2]) for n in perpendicular_pair(g[4])]
        return [(r[0][k][0], np.array([r[0][k][1], r[1][k][1]])) for k in (0, 1)]

    def acc_rhs(self, S, t):
        s, b, d, _, u, m, c2, _ = self.x.geom(S); v, a = self.x.bias(S, b, d); sd = u @ v / m
        return np.array([n @ (c2 * sd * sd - a) for n in perpendicular_pair(u)])


class PathDriver(Constraint):
    """Motor: distance along the path = f(t)."""
    rows = 1

    def __init__(self, x, f): self.x, self.f, self.i, self.j = x, f, x.i, x.j
    def phi(self, S, t): return np.array([self.x.value(S) - self.f.value(t)])
    def blocks(self, S, t): return [(k, r[None]) for k, r in self.x.jac(S)]
    def vel_rhs(self, S, t): return np.array([self.f.d1(t)])
    def acc_rhs(self, S, t): return np.array([self.f.d2(t) - self.x.quad(S)])


class AlongPath(Constraint):
    """The direction bj of part B stays along the path."""
    rows = 2

    def __init__(self, x, bj): self.x, self.bj, self.i, self.j = x, bj, x.i, x.j
    def phi(self, S, t): u = self.x.geom(S)[4]; b = S.A[self.j] @ self.bj; return np.array([n @ b for n in perpendicular_pair(u)])

    def blocks(self, S, t):
        s, _, _, _, u, m, c2, _ = self.x.geom(S); b = S.A[self.j] @ self.bj; J = dict(self.x.jac(S)); out = {self.i: [], self.j: []}
        for n in perpendicular_pair(u):
            k = n @ c2 / m; out[self.j].append(np.r_[0, 0, 0, cross(b, n)] - k * J[self.j]); out[self.i].append(-np.r_[0, 0, 0, cross(u, n)] - k * J[self.i])
        return [(k, np.array(v)) for k, v in out.items()]

    def acc_rhs(self, S, t):
        s, _, _, _, u, m, c2, c3 = self.x.geom(S); b = S.A[self.j] @ self.bj; wi, wj = S.w[self.i], S.w[self.j]; sd, q = self.x.rate(S), self.x.quad(S); c2, c3 = c2 / m, c3 / m
        e = cross(wj, cross(wj, b)) - cross(wi, cross(wi, u)) - 2 * cross(wi, c2 * sd) - c3 * sd * sd - c2 * q
        return np.array([-n @ e for n in perpendicular_pair(u)])


class PointDistance(Constraint):
    """Distance mate between two points: |Pj - Pi| = L."""
    rows = 1

    def __init__(self, i, si, j, sj, L): self.i, self.si, self.j, self.sj, self.L = i, si, j, sj, L
    def _g(self, S): a, b = S.A[self.i] @ self.si, S.A[self.j] @ self.sj; return a, b, S.r[self.j] + b - S.r[self.i] - a
    def phi(self, S, t): _, _, d = self._g(S); return np.array([(d @ d / self.L - self.L) / 2])
    def blocks(self, S, t): a, b, d = self._g(S); n = d / self.L; return [(self.i, np.r_[-n, -cross(a, n)][None]), (self.j, np.r_[n, cross(b, n)][None])]

    def acc_rhs(self, S, t):
        a, b, d = self._g(S); wi, wj = S.w[self.i], S.w[self.j]; v = S.v[self.j] + cross(wj, b) - S.v[self.i] - cross(wi, a)
        return np.array([-(v @ v + d @ (cross(wj, cross(wj, b)) - cross(wi, cross(wi, a)))) / self.L])
