"""Curve-to-curve contact in a plane (SolidWorks help: c_curve_curve_contact). Two curves, one on each part, in the same or in parallel planes.

CurveTouch: the curves always touch, as a cam and its follower do ("continual" contact). One constraint: at the point where the tangents are parallel
the distance is zero. Its reaction acts along the common normal and can also pull; the engine says so when it does.

CurvePair: the curves can touch and separate ("intermittent"). It lists the points where they are close, for the rigid solver (Point) or for the
elastic law (CurveForce). A curve may have corners: it is then a chain of smooth pieces. Two corners are not tested against each other.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .contact import ContactForce
from .core import Constraint, cross, perpendicular_pair
from .path import Path


def plane_normal(points):
    """Normal of the plane through the points, None for a straight line. ValueError if they do not lie in a plane."""
    P = np.asarray(points, float); X = P - P.mean(axis=0); _, s, V = np.linalg.svd(X, full_matrices=False); s = s / math.sqrt(len(P)); size = s[0]
    if size <= 0: raise ValueError("the curve has no length")
    if len(s) < 3 or s[1] < 1e-6 * size: return None
    if s[2] > 1e-4 * size: raise ValueError("the curve does not lie in a plane")
    return V[2]


def common_plane(p1, p2, name):
    try: a, b = plane_normal(p1), plane_normal(p2)
    except ValueError as ex: raise ValueError(f"'{name}': {ex}") from None
    if a is None and b is None:                             # two straight lines: the plane they span
        u, v = (np.subtract(p[-1], p[0]) for p in (p1, p2)); a = cross(u, v)
        if np.linalg.norm(a) < 1e-6 * np.linalg.norm(u) * np.linalg.norm(v): a = cross(u, np.subtract(p2[0], p1[0]))
        if np.linalg.norm(a) < 1e-9 * np.linalg.norm(u): raise ValueError(f"'{name}': two straight lines on one line have no common plane")
    if a is not None and b is not None and abs(a @ b) < 1 - 1e-6: raise ValueError(f"'{name}': the planes of the two curves are not parallel")
    n = a if a is not None else b; n = n / np.linalg.norm(n)
    for p in (p1, p2):
        if np.ptp(np.asarray(p) @ n) > 1e-4 * np.ptp(np.asarray(p), axis=0).max(): raise ValueError(f"'{name}': the two curves do not lie in parallel planes")
    return n


class CurveTouch(Constraint):
    rows = 1

    def __init__(self, c1, c2, i, j, N, R, d):
        """c1, c2: Path in the frames of bodies i and j. N: plane normal in the frame of i. R, d: start pose of j seen from i."""
        self.c1, self.c2, self.i, self.j, self.N = c1, c2, i, j, N; self.key = None; self.params = (_Param(self, 0), _Param(self, 1))
        P, Q = c1.p, c2.p @ R.T + d; f, g = perpendicular_pair(N); E = np.array([f, g]).T; D, k = cKDTree(P @ E).query(Q @ E); best = None
        for m in np.argsort(D)[:: max(1, len(D) // 200)][:200]:          # start from many near pairs, keep the solution with the smallest gap
            try: s, u, q = self._solve(R, d, c1.x[k[m]], c2.x[m])
            except ArithmeticError: continue
            if not all(c.closed or -1e-6 * c.L <= z <= c.L * (1 + 1e-6) for c, z in ((c1, s), (c2, u))): continue
            h = abs(q["phi"])
            if best is None or h < best[0]: best = (h, s, u, q)
            if h < 1e-9: break
        if best is None: raise ValueError("no point found where the two curves could touch; if both are straight or match each other, use solid contact or another joint")
        self.gap, self.s0, self.u0, q = best; self.side = 1.0 if q["bend"] > 0 else -1.0                 # the curve of j bends away from that of i on this side

    def _solve(self, R, d, s, u):
        N = self.N; c1, c2 = self.c1, self.c2; size = min(c1.L, c2.L)
        for it in range(40):
            C, t1, k1, _ = c1.at(s); q, t2, k2, _ = c2.at(u); Q = d + R @ q; t2 = R @ t2; k2 = R @ k2; n = cross(N, t1); e = Q - C; e = e - (e @ N) * N
            F = np.array([e @ t1, t2 @ n]); J = np.array([[e @ k1 - t1 @ t1, t2 @ t1], [t2 @ cross(N, k1), k2 @ n]]); det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            if abs(det) * size < 1e-6: raise ArithmeticError("the curves match each other here, so the contact point is not defined")
            x = np.array([J[1, 1] * F[0] - J[0, 1] * F[1], J[0, 0] * F[1] - J[1, 0] * F[0]]) / -det; m = np.abs(x / [c1.L, c2.L]).max()
            if m > 0.05: x *= 0.05 / m
            s += x[0]; u += x[1]
            if m < 1e-13: break
        else: raise ArithmeticError("no common tangent found")
        m = math.sqrt(t1 @ t1); nn = n / m; dn = cross(N, k1 - t1 * (t1 @ k1) / m**2) / m
        return s, u, dict(phi=float(e @ nn), n=nn, dn=dn, t1=t1, t2=t2, J=J, nr=n, q=q, Q=Q, bend=float(k2 @ nn / (t2 @ t2) - k1 @ nn / m**2))

    def geom(self, S):
        i, j = self.i, self.j; a, b = self.params; key = (S.r[i].tobytes(), S.A[i].tobytes(), S.r[j].tobytes(), S.A[j].tobytes(), float(S.aux[a.k]), float(S.aux[b.k]))
        if key != self.key:
            A = S.A[i]
            try: self.last = self._solve(A.T @ S.A[j], A.T @ (S.r[j] - S.r[i]), S.aux[a.k] + self.s0, S.aux[b.k] + self.u0)
            except ArithmeticError as ex: raise RuntimeError(f"curve contact: {ex}") from None
            self.key = key
        return self.last

    def _world(self, S):
        s, u, g = self.geom(S); A = S.A[self.i]; return g, A @ g["n"], S.A[self.j] @ g["q"], A @ g["Q"]       # normal, contact point from the centres of j and i

    def _motion(self, S):
        """Velocity and acceleration (without body accelerations) of j's point seen from i, in the axes of i, and the speeds of both curve parameters."""
        g, n, b, d = self._world(S); A = S.A[self.i]; wi, wj = S.w[self.i], S.w[self.j]; v = S.v[self.j] + cross(wj, b) - S.v[self.i] - cross(wi, d); a = cross(wj, cross(wj, b)) - cross(wi, cross(wi, d)) - 2 * cross(wi, v)
        v = A.T @ v; turn = cross(A.T @ (wj - wi), g["t2"]); return g, v, A.T @ a, turn, np.linalg.solve(g["J"], [-(v @ g["t1"]), -(turn @ g["nr"])])

    def point(self, S): g, n, b, d = self._world(S); return S.r[self.j] + b
    def phi(self, S, t): return np.array([self.geom(S)[2]["phi"]])
    def blocks(self, S, t): g, n, b, d = self._world(S); return [(self.i, np.r_[-n, -cross(d, n)][None]), (self.j, np.r_[n, cross(b, n)][None])]
    def acc_rhs(self, S, t): g, v, a, turn, x = self._motion(S); return np.array([-(g["n"] @ a + x[0] * (g["dn"] @ v) + x[1] * (g["n"] @ turn))])
    def pull(self, S, force): """Force on j that pushes the parts apart; negative: only a constraint could hold them together."""; return self.side * float(force @ (S.A[self.i] @ self.geom(S)[2]["n"]))


class _Param:
    """Arc length of the contact point on one of the curves, carried as an extra solver state like the travel of a path joint."""
    kind = "rot"

    def __init__(self, c, which): self.c, self.w, self.k = c, which, None
    def value(self, S): return self.c.geom(S)[self.w] - (self.c.u0 if self.w else self.c.s0)
    def rate(self, S): return float(self.c._motion(S)[4][self.w])


class _Chain:
    """Curve as smooth pieces, flattened into the plane: samples, tangents and end points."""

    def __init__(self, pieces, closed, E):
        self.p = [Path(p, closed and len(pieces) == 1) for p in pieces]; self.E = E; X, T, S, I = [], [], [], []
        for k, c in enumerate(self.p):
            m = int(np.clip(len(c.x) - 1, 40, 400)); s = np.linspace(0, c.L, m + 1); s = s[:-1] if c.closed else s; q = [c.at(z) for z in s]
            X.append([z[0] for z in q]); T.append([z[1] for z in q]); S.append(s); I.append(np.full(len(s), k))
        self.X, self.T, self.S, self.I = np.concatenate(X) @ E, np.concatenate(T) @ E, np.concatenate(S), np.concatenate(I); self.T /= np.linalg.norm(self.T, axis=1)[:, None]
        self.tree = cKDTree(self.X); self.ds = max(c.L / max(1, (self.I == k).sum() - 1) for k, c in enumerate(self.p)); self.size = float(np.ptp(self.X, axis=0).max())
        self.ends = [c.at(z)[0] for c in self.p if not c.closed for z in (0.0, c.L)]; self.ends = [e for k, e in enumerate(self.ends) if all(np.linalg.norm(e - o) > 1e-9 for o in self.ends[:k])]
        n = len(self.S); self.next = np.arange(n) + 1; self.prev = np.arange(n) - 1
        for k, c in enumerate(self.p): r = np.nonzero(self.I == k)[0]; self.next[r[-1]], self.prev[r[0]] = (r[0], r[-1]) if c.closed else (-1, -1)

        near = lambda k: np.linalg.norm(self.p[k].at(self.p[k].L)[0] - self.p[(k + 1) % len(self.p)].at(0.0)[0]) < 1e-6
        x, y = self.X.T; a = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))); self.area = math.copysign(1.0, a) if self.p[0].closed or (len(self.p) > 1 and all(near(k) for k in range(len(self.p)))) else 0.0     # +1: closed, runs anticlockwise

    def inside(self, P):
        a, b = self.X, np.roll(self.X, -1, axis=0); x, y = P[:, None, 0], P[:, None, 1]; cut = (a[:, 1] > y) != (b[:, 1] > y); dy = np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1])
        return (cut & (x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / dy)).sum(1) % 2 == 1

    def signed(self, P):
        """For points P (n,2): distance to the nearest sample, its index, signed distance along the normal (tangent turned by +90 deg), and whether the foot lies on the curve."""
        D, k = self.tree.query(P); e = P - self.X[k]; T = self.T[k]; tau = (e * T).sum(1); g = T[:, 0] * e[:, 1] - T[:, 1] * e[:, 0]
        return D, k, g, ~(((self.next[k] < 0) & (tau > 1e-9)) | ((self.prev[k] < 0) & (tau < -1e-9))), tau


class CurvePair:
    def __init__(self, name, part1, part2, b1, b2, shape1, shape2):
        """part: {'pieces': [points...], 'closed': bool} in world axes at the start; b1, b2: bodies."""
        self.name, self.i, self.j = name, b1.index, b2.index; N = common_plane(np.concatenate(shape1), np.concatenate(shape2), name); f, g = perpendicular_pair(N); g = cross(N, f)
        self.E1 = np.array([b1.local_vec(f), b1.local_vec(g)]).T; self.E2 = np.array([b2.local_vec(f), b2.local_vec(g)]).T; loc = lambda b, P: [[b.local_point(p) for p in q] for q in P]
        self.a = _Chain(loc(b1, shape1), part1.get("closed", False), self.E1); self.b = _Chain(loc(b2, shape2), part2.get("closed", False), self.E2); self.N = b1.local_vec(N)
        self.h1, self.h2 = float(self.a.p[0].p[0] @ self.N), float(self.b.p[0].p[0] @ b2.local_vec(N)); self.band = max(3 * max(self.a.ds, self.b.ds), 0.05 * min(self.a.size, self.b.size)); self.side1 = self.side2 = 1.0
        R, o = self._pose(b1.r, b1.A, b2.r, b2.A); s = []
        for c, P in ((self.a, self.b.X @ R.T + o), (self.b, (self.a.X - o) @ R)):
            D, k, g, ok, _ = c.signed(P)
            if c.area:                                                   # closed line: inside or outside
                e = np.where(c.inside(P), 1.0, -1.0) * np.where(ok, np.abs(g), D); lo, hi = -min(e.min(), 0.0), max(e.max(), 0.0); bad = min(lo, hi) > 0.01 * min(self.a.size, self.b.size) or lo == hi; x = (hi - lo) * c.area
            else: x = g[ok].sum(); y = np.abs(g[ok]).sum(); bad = y == 0 or abs(x) < 0.02 * y
            if bad: raise ValueError(f"'{name}': the curves cross each other at the start, or it is not clear on which side of each other they lie")
            s.append(math.copysign(1.0, x))
        self.side1, self.side2 = s; self.reach = [max(np.linalg.norm(c.X, axis=1).max(), 1e-9) for c in (self.a, self.b)]; self.key = None

    def _pose(self, ri, Ai, rj, Aj): return self.E1.T @ Ai.T @ Aj @ self.E2, self.E1.T @ (Ai.T @ (rj - ri))

    def near(self, S):
        """[(point, normal that pushes j away from i, gap)] in world axes, for all places closer than about one sample spacing; also stores the smallest distance."""
        i, j = self.i, self.j; key = (S.r[i].tobytes(), S.A[i].tobytes(), S.r[j].tobytes(), S.A[j].tobytes())
        if key != self.key: self.last = self._near(S); self.key = key
        return self.last

    def _near(self, S):
        a, b = self.a, self.b; i, j = self.i, self.j; R, o = self._pose(S.r[i], S.A[i], S.r[j], S.A[j]); P = b.X @ R.T + o; D, k, g, ok, tau = a.signed(P); self.least = float(D.min()); out = []
        if self.least > self.band: return out
        g = self.side1 * g; ok &= D < self.band; lim = 2 * max(a.ds, b.ds); G = np.where(ok, g, 1e9); nx = np.where(b.next >= 0, G[b.next], 1e9); pv = np.where(b.prev >= 0, G[b.prev], 1e9)
        def add(p, n, gap):
            if gap < lim and all(np.linalg.norm(p - q[0]) > 1e-7 or n @ q[1] < 0.999 for q in out): out.append((p, n, gap))
        low = ok & (G <= nx + 1e-10) & (G <= pv + 1e-10) & (G < lim); flat = low & (np.abs(G - nx) < 1e-10) & (np.abs(G - pv) < 1e-10); cand = np.nonzero(low & ~flat)[0]      # of a stretch that lies flat only its ends
        if not len(cand): cand = np.nonzero(low)[0]; cand = cand[::max(1, len(cand) // 8)]
        for l in cand:
            c1, c2 = a.p[a.I[k[l]]], b.p[b.I[l]]; s, u = a.S[k[l]] + tau[l], b.S[l]; s, u, good = self._tangent(c1, c2, R, o, s, u, 3 * a.ds, 3 * b.ds)
            if good is None: continue                                    # leaves the piece: its end is tested below
            C, t, _, _ = c1.at(s); C, t = C @ self.E1, t @ self.E1; t = t / math.sqrt(t @ t); n = self.side1 * np.array([-t[1], t[0]]); Q = R @ (c2.at(u)[0] @ self.E2) + o; add(0.5 * (C + Q), n, float((Q - C) @ n))
        for e in b.ends:                                                  # corners and ends of j on the curve of i
            q = R @ (e @ self.E2) + o; f = self._foot(a, q)
            if f: add(0.5 * (f[0] + q), self.side1 * f[1], self.side1 * float((q - f[0]) @ f[1]))
        for e in a.ends:                                                  # and the other way round
            q = e @ self.E1; f = self._foot(b, R.T @ (q - o))
            if f: x, n = R @ f[0] + o, self.side2 * (R @ f[1]); add(0.5 * (x + q), -n, float((q - x) @ n))
        h = 0.5 * (self.h1 + float(self.N @ (S.A[i].T @ (S.r[j] - S.r[i]))) + self.h2); A = S.A[i]
        return [(S.r[i] + A @ (self.E1 @ p + h * self.N), A @ (self.E1 @ n), gap) for p, n, gap in out]

    def _tangent(self, c1, c2, R, o, s, u, ds, du):
        """Newton for the place where the tangents are parallel. Returns (s, u, True), the start values where the curves match, or None outside the pieces."""
        s0, u0 = s, u; E1, E2 = self.E1, self.E2
        for _ in range(20):
            C, t1, k1, _ = c1.at(s); Q, t2, k2, _ = c2.at(u); C, t1, k1 = C @ E1, t1 @ E1, k1 @ E1; Q, t2, k2 = R @ (Q @ E2) + o, R @ (t2 @ E2), R @ (k2 @ E2); n = np.array([-t1[1], t1[0]]); m = np.array([-k1[1], k1[0]]); e = Q - C
            a, b, c, d = e @ k1 - t1 @ t1, t2 @ t1, t2 @ m, k2 @ n; det = a * d - b * c; f, g = e @ t1, t2 @ n
            if abs(det) * min(self.a.size, self.b.size) < 1e-4: s, u = s0, u0; break
            x, y = (b * g - d * f) / det, (c * f - a * g) / det; s += x; u += y
            if abs(s - s0) > ds or abs(u - u0) > du: s, u = s0, u0; break
            if abs(x) + abs(y) < 1e-12 * (c1.L + c2.L): break
        inside = all(c.closed or -1e-12 <= z <= c.L + 1e-12 for c, z in ((c1, s), (c2, u))); return s, u, True if inside else None

    def _foot(self, c, q):
        D, k, g, ok, tau = c.signed(q[None])
        if D[0] > self.band or not ok[0]: return None
        p = c.p[c.I[k[0]]]; x = c.S[k[0]] + tau[0]
        for _ in range(20):
            C, t, d, _ = p.at(x); C, t, d = C @ c.E, t @ c.E, d @ c.E; h = t @ t - d @ (q - C); z = t @ (q - C) / (h if h > 0.2 else 1.0); z = max(-c.ds, min(c.ds, z)); x += z
            if abs(z) < 1e-13 * p.L: break
        if not p.closed and not -1e-12 <= x <= p.L + 1e-12: return None
        C, t, _, _ = p.at(x); C, t = C @ c.E, t @ c.E; t = t / math.sqrt(t @ t); return C, np.array([-t[1], t[0]])


class CurveForce(ContactForce):
    """Elastic law of the solid contact, applied at every point where the curves overlap. Several points share the load as springs side by side."""

    def __init__(self, pair, **law): self.pair = pair; z = np.zeros(1); super().__init__({}, [(pair.i, pair.j)], **law)

    def apply(self, S, t, F, T, model):
        from .contact import smooth_step
        i, j = self.pairs[0]; tot, fr, mom, wp, wt = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), 0.0; self.last, self.where, self.tang = {}, {}, {}
        for p, n, gap in self.pair.near(S):
            if gap >= 0: continue
            vr = S.v[j] + cross(S.w[j], p - S.r[j]) - S.v[i] - cross(S.w[i], p - S.r[i]); vn = vr @ n; Fn = max(self.k * (-gap) ** self.e - smooth_step(-gap, 0.0, 0.0, self.dmax, self.cmax) * vn, 0.0); vt = vr - vn * n; s = np.linalg.norm(vt)
            f = Fn * n
            if s > 0: f = f - self.mu(s) * Fn * vt / s
            F[j] += f; T[j] += cross(p - S.r[j], f); F[i] -= f; T[i] -= cross(p - S.r[i], f); tot -= f; fr -= f - Fn * n; mom -= cross(p, f); L = np.linalg.norm(f); wp += L * p; wt += L       # totals: on i
        self.last[i, j], self.tang[i, j] = tot, fr
        if wt > 0: self.where[i, j] = (wp / wt, mom - cross(wp / wt, tot))

    def max_step(self, S, a, al):
        i, j = self.pairs[0]; self.pair.near(S); D = max(0.0, self.pair.least - self.pair.band) + 0.25 * self.pair.band; nm = np.linalg.norm; r = self.pair.reach
        v = nm(S.v[i] - S.v[j]) + nm(S.w[i]) * r[0] + nm(S.w[j]) * r[1]; c = nm(a[i] - a[j]) + nm(al[i]) * r[0] + nm(al[j]) * r[1]; return 2 * D / (v + math.sqrt(v * v + 2 * c * D) + 1e-30)
