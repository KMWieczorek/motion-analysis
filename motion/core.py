"""Rigid body dynamics core: maximal coordinates, Lagrange multiplier DAE solver.

State per body: position r (world, centre of mass), unit quaternion q = [w, x, y, z]
(body -> world), linear velocity v (world), angular velocity w (world).

Equations (per dynamic body, world frame):
    m a                       + sum G_v^T lam = F
    I_w alpha + w x (I_w w)   + sum G_w^T lam = T          (T about the centre of mass)
    G [a; alpha] = rhs_acc                                  (constraints differentiated twice)
Constraint force on a body is -G^T lam. Dependent constraint rows are dropped (their
multipliers are zero), the same convention SolidWorks Motion states for redundant mates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math

import numpy as np
from scipy.integrate import solve_ivp, BDF

from . import fast
from .functions import Function, as_function, Constant, Linear


def cross(a, b):                             # np.cross is about 10 times slower for single vectors
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


# ---------------------------------------------------------------- math helpers
def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_from_mat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_from_rotvec(rv):
    th = np.linalg.norm(rv)
    if th < 1e-14:
        q = np.array([1.0, *(0.5 * rv)])
    else:
        q = np.array([np.cos(th / 2), *(np.sin(th / 2) * rv / th)])
    return q / np.linalg.norm(q)


def perpendicular_pair(h):
    """Two unit vectors f, g with f x g = h (h unit)."""
    h = np.asarray(h, float) / np.linalg.norm(h)
    a = np.array([1.0, 0, 0]) if abs(h[0]) < 0.9 else np.array([0, 1.0, 0])
    f = cross(a, h); f /= np.linalg.norm(f)
    g = cross(h, f)
    return f, g


# ---------------------------------------------------------------- bodies / state
@dataclass
class Body:
    name: str
    mass: float = 1.0
    inertia: np.ndarray = field(default_factory=lambda: np.eye(3))   # body frame, about COM
    r: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fixed: bool = False
    index: int = -1

    @property
    def A(self):
        return quat_to_mat(self.q)

    def local_point(self, p_world):
        return self.A.T @ (np.asarray(p_world, float) - self.r)

    def local_vec(self, v_world):
        return self.A.T @ np.asarray(v_world, float)


class State:
    """Arrays over ALL bodies (fixed ones have v = w = 0)."""
    def __init__(self, r, q, v, w):
        self.r, self.q, self.v, self.w = r, q, v, w
        self.aux = np.zeros(0)
        self.A = np.array([quat_to_mat(qi) for qi in q])


# ---------------------------------------------------------------- constraints
class Constraint:
    rows = 0
    name = ""

    def phi(self, S, t): raise NotImplementedError
    def blocks(self, S, t): raise NotImplementedError          # [(body_index, rows x 6)]
    def vel_rhs(self, S, t): return np.zeros(self.rows)         # G u = vel_rhs
    def acc_rhs(self, S, t): raise NotImplementedError          # G acc = acc_rhs


class Spherical(Constraint):
    rows = 3

    def __init__(self, i, si, j, sj): self.i, self.si, self.j, self.sj = i, np.asarray(si, float), j, np.asarray(sj, float)

    def phi(self, S, t):
        return S.r[self.i] + S.A[self.i] @ self.si - S.r[self.j] - S.A[self.j] @ self.sj

    def blocks(self, S, t):
        a, b = S.A[self.i] @ self.si, S.A[self.j] @ self.sj
        Gi = np.hstack([np.eye(3), -skew(a)]); Gj = np.hstack([-np.eye(3), skew(b)])
        return [(self.i, Gi), (self.j, Gj)]

    def acc_rhs(self, S, t):
        a, b = S.A[self.i] @ self.si, S.A[self.j] @ self.sj
        wi, wj = S.w[self.i], S.w[self.j]
        return -(cross(wi, cross(wi, a)) - cross(wj, cross(wj, b)))


class Dot1(Constraint):
    """a . b = c with a fixed on body i and b fixed on body j."""
    rows = 1

    def __init__(self, i, a, j, b, c=0.0):
        self.i, self.a, self.j, self.b, self.c = i, np.asarray(a, float), j, np.asarray(b, float), c

    def phi(self, S, t):
        return np.array([(S.A[self.i] @ self.a) @ (S.A[self.j] @ self.b) - self.c])

    def blocks(self, S, t):
        a, b = S.A[self.i] @ self.a, S.A[self.j] @ self.b
        return [(self.i, np.hstack([np.zeros(3), cross(a, b)])[None, :]),
                (self.j, np.hstack([np.zeros(3), cross(b, a)])[None, :])]

    def acc_rhs(self, S, t):
        a, b = S.A[self.i] @ self.a, S.A[self.j] @ self.b
        wi, wj = S.w[self.i], S.w[self.j]
        g = (cross(wi, cross(wi, a)) @ b + 2 * cross(wi, a) @ cross(wj, b)
             + a @ cross(wj, cross(wj, b)))
        return np.array([-g])


class Dot2(Constraint):
    """a . d = f(t); a fixed on body i, d = (point sj on j) - (point si on i)."""
    rows = 1

    def __init__(self, i, a, si, j, sj, f: Function | None = None):
        self.i, self.a, self.si, self.j, self.sj = i, np.asarray(a, float), np.asarray(si, float), j, np.asarray(sj, float)
        self.f = f if f is not None else Constant(0.0)

    def _geom(self, S):
        a = S.A[self.i] @ self.a
        si, sj = S.A[self.i] @ self.si, S.A[self.j] @ self.sj
        d = S.r[self.j] + sj - S.r[self.i] - si
        return a, si, sj, d

    def phi(self, S, t):
        a, si, sj, d = self._geom(S)
        return np.array([a @ d - self.f.value(t)])

    def blocks(self, S, t):
        a, si, sj, d = self._geom(S)
        return [(self.i, np.hstack([-a, cross(a, d + si)])[None, :]),
                (self.j, np.hstack([a, cross(sj, a)])[None, :])]

    def vel_rhs(self, S, t): return np.array([self.f.d1(t)])

    def acc_rhs(self, S, t):
        a, si, sj, d = self._geom(S)
        wi, wj, vi, vj = S.w[self.i], S.w[self.j], S.v[self.i], S.v[self.j]
        dv = vj + cross(wj, sj) - vi - cross(wi, si)
        g = (cross(wi, cross(wi, a)) @ d + 2 * cross(wi, a) @ dv
             + a @ (cross(wj, cross(wj, sj)) - cross(wi, cross(wi, si))))
        return np.array([self.f.d2(t) - g])


class RevoluteDriver(Constraint):
    """Relative rotation of body j w.r.t. body i about axis h = f x g (all fixed on i)
    equals phi(t): enforced as  f_j . w(phi) = 0,  w = -sin(phi) f + cos(phi) g."""
    rows = 1

    def __init__(self, i, f, g, j, fj, phi: Function):
        self.i, self.f, self.g, self.j, self.fj, self.p = i, np.asarray(f, float), np.asarray(g, float), j, np.asarray(fj, float), phi

    def _w_u(self, S, t):
        ph = self.p.value(t)
        F, G = S.A[self.i] @ self.f, S.A[self.i] @ self.g
        return -np.sin(ph) * F + np.cos(ph) * G, np.cos(ph) * F + np.sin(ph) * G

    def phi(self, S, t):
        w, u = self._w_u(S, t)
        return np.array([(S.A[self.j] @ self.fj) @ w])

    def blocks(self, S, t):
        w, u = self._w_u(S, t)
        b = S.A[self.j] @ self.fj
        return [(self.i, np.hstack([np.zeros(3), cross(w, b)])[None, :]),
                (self.j, np.hstack([np.zeros(3), cross(b, w)])[None, :])]

    def vel_rhs(self, S, t):
        w, u = self._w_u(S, t)
        return np.array([self.p.d1(t) * ((S.A[self.j] @ self.fj) @ u)])

    def acc_rhs(self, S, t):
        w, u = self._w_u(S, t)
        b = S.A[self.j] @ self.fj
        wi, wj = S.w[self.i], S.w[self.j]
        p1, p2 = self.p.d1(t), self.p.d2(t)
        wdot = cross(wi, w) - p1 * u
        wdd = cross(wi, cross(wi, w)) - 2 * p1 * cross(wi, u) - p2 * u - p1 ** 2 * w
        g = cross(wj, cross(wj, b)) @ w + 2 * cross(wj, b) @ wdot + b @ wdd
        return np.array([-g])


# ---------------------------------------------------------------- joint coordinates and couplings
def _unwrap(wrapped, near):
    return near + (wrapped - near + np.pi) % (2 * np.pi) - np.pi


class RotCoord:
    """Angle of body j about the joint axis relative to body i, zero at the start pose. The number of turns comes from
    S.aux[k], the integral of the angular rate, which the solver carries as an extra state."""
    kind = "rot"

    def __init__(self, i, h, f, g, j, fj): self.i, self.h, self.f, self.g, self.j, self.fj, self.k = i, h, f, g, j, fj, None

    def value(self, S):
        b = S.A[self.j] @ self.fj; A = S.A[self.i]
        return _unwrap(np.arctan2(b @ (A @ self.g), b @ (A @ self.f)), S.aux[self.k])

    def rate(self, S): return (S.A[self.i] @ self.h) @ (S.w[self.j] - S.w[self.i])

    def jac(self, S):
        h = S.A[self.i] @ self.h; z = np.zeros(3)
        return [(self.i, np.r_[z, -h]), (self.j, np.r_[z, h])]

    def quad(self, S):                              # d/dt(rate) without the acceleration terms
        return cross(S.w[self.i], S.A[self.i] @ self.h) @ (S.w[self.j] - S.w[self.i])


class TransCoord:
    """Displacement of body j along the joint axis relative to body i, zero at the start pose."""
    kind = "trans"

    def __init__(self, i, h, si, j, sj): self.c = Dot2(i, h, si, j, sj); self.i, self.j, self.k, self.x0 = i, j, None, 0.0

    def value(self, S): return float(self.c.phi(S, 0.0)[0]) - self.x0
    def rate(self, S): return sum(b[0] @ np.r_[S.v[i], S.w[i]] for i, b in self.c.blocks(S, 0.0))
    def jac(self, S): return [(i, b[0]) for i, b in self.c.blocks(S, 0.0)]
    def quad(self, S): return -float(self.c.acc_rhs(S, 0.0)[0])


class Coupler(Constraint):
    """out = f(inp): ratio, screw and cam couplings between two joint coordinates. f is a Function of the input coordinate."""
    rows = 1

    def __init__(self, out, inp, f: Function): self.out, self.inp, self.f = out, inp, f

    def phi(self, S, t): return np.array([self.out.value(S) - self.f.value(self.inp.value(S))])

    def blocks(self, S, t):
        s = self.f.d1(self.inp.value(S))
        return [(i, b[None, :]) for i, b in self.out.jac(S)] + [(i, -s * b[None, :]) for i, b in self.inp.jac(S)]

    def acc_rhs(self, S, t):
        x = self.inp.value(S)
        return np.array([-self.out.quad(S) + self.f.d1(x) * self.inp.quad(S) + self.f.d2(x) * self.inp.rate(S) ** 2])


class MeshAngle:
    """Angle of gear body b about h from the line e of its GearMesh."""
    kind = "rot"

    def __init__(self, mesh, b, ref): self.m, self.b, self.ref, self.k = mesh, b, ref, None

    def value(self, S):
        h, e, t, _ = self.m.geom(S)[:4]; q = S.A[self.b] @ self.ref
        return _unwrap(np.arctan2(q @ t, q @ e), S.aux[self.k])

    def rate(self, S):
        h, e, t, ed = self.m.geom(S)[:4]
        return S.w[self.b] @ h - ed @ t


class GearMesh(Constraint):
    """No slip at the pitch point P of gear 1 and gear 2 (or a rack). The multiplier is the tangential tooth force, applied
    at P together with the separating force |Ft| tan(pressure angle), so the pivots carry the real tooth load.
    P = c1 + a1 e, and for a gear also c2 + a2 e; c1, c2 are the centres and e the unit vector from c1 to c2.
    For a rack e is fixed on the rack and points from the pinion centre to the rack."""
    rows = 1

    def __init__(self, b1, h1, s1, a1, b2, s2, a2, sep, tan_pa, e_rack=None):
        self.b1, self.h1, self.s1, self.a1, self.b2, self.s2, self.a2 = b1, h1, s1, a1, b2, s2, a2
        self.sep, self.tp, self.er, self.sg, self.x0 = sep, tan_pa, e_rack, 1.0, 0.0
        self.ang = []

    def orient(self, lam):
        """Choose the tooth flank from the load direction; True if it changed."""
        sg = -self.sep if lam[0] > 0 else self.sep
        ch = sg != self.sg and self.tp > 0 and abs(lam[0]) > 0; self.sg = sg if ch else self.sg
        return ch

    def geom(self, S):
        A1, A2 = S.A[self.b1], S.A[self.b2]; w1, w2 = S.w[self.b1], S.w[self.b2]
        h = A1 @ self.h1; s1, s2 = A1 @ self.s1, A2 @ self.s2
        v1, v2 = S.v[self.b1] + cross(w1, s1), S.v[self.b2] + cross(w2, s2)
        if self.er is None:
            d = S.r[self.b2] + s2 - S.r[self.b1] - s1; C = np.linalg.norm(d); e = d / C
            dd = v2 - v1; ed = (dd - (dd @ e) * e) / C
            p2 = s2 + self.a2 * e; p2d = cross(w2, s2) + self.a2 * ed
        else:
            e = A2 @ self.er; ed = cross(w2, e)
            p2 = S.r[self.b1] + s1 + self.a1 * e - S.r[self.b2]; p2d = v1 + self.a1 * ed - S.v[self.b2]
        p1 = s1 + self.a1 * e; p1d = cross(w1, s1) + self.a1 * ed
        return h, e, cross(h, e), ed, p1, p1d, p2, p2d

    def point(self, S): return S.r[self.b1] + self.geom(S)[4]

    def phi(self, S, t):
        x = -self.a1 * self.ang[0].value(S)
        if self.er is None: x += self.a2 * self.ang[1].value(S)
        else: x += self.geom(S)[2] @ (S.r[self.b2] + S.A[self.b2] @ self.s2 - S.r[self.b1] - S.A[self.b1] @ self.s1)
        return np.array([x - self.x0])

    def blocks(self, S, t):
        h, e, tn, ed, p1, _, p2, _ = self.geom(S); u = tn + self.sg * self.tp * e
        return [(self.b1, np.r_[-u, -cross(p1, u)][None, :]), (self.b2, np.r_[u, cross(p2, u)][None, :])]

    def acc_rhs(self, S, t):
        h, e, tn, ed, p1, p1d, p2, p2d = self.geom(S); w1, w2 = S.w[self.b1], S.w[self.b2]
        k = self.sg * self.tp; u = tn + k * e; ud = cross(cross(w1, h), e) + cross(h, ed) + k * ed
        slip = S.v[self.b2] + cross(w2, p2) - S.v[self.b1] - cross(w1, p1)
        return np.array([-(ud @ slip + u @ (cross(w2, p2d) - cross(w1, p1d)))])


# ---------------------------------------------------------------- joints (groups of constraints)
@dataclass
class Joint:
    name: str
    kind: str
    i: int                       # body index of the first (reference) body
    j: int                       # body index of the second body (reaction is reported on j)
    constraints: list
    s_i: np.ndarray              # joint point in body i frame
    s_j: np.ndarray
    axis_i: np.ndarray | None = None   # joint axis in body i frame
    driver: Constraint | None = None   # motor / actuator constraint, if any
    f_i: np.ndarray | None = None
    g_i: np.ndarray | None = None
    flex: object = None                # FlexibleJoint when the joint is a bushing
    coord: object = None               # path joints: distance along the path


# ---------------------------------------------------------------- forces
class Force:
    def apply(self, S, t, F, T, model): ...


class Gravity(Force):
    def __init__(self, g=(0.0, -9.80665, 0.0)): self.g = np.asarray(g, float)

    def apply(self, S, t, F, T, model):
        for b in model.dynamic:
            F[b.index] += b.mass * self.g


V_LOW, W_LOW = 1e-3, math.pi / 180          # m/s, rad/s: slowest speed at which a damper with a negative exponent follows its formula


def damping(c, v, e, low):
    """c |v|^e with the sign of v. For e < 0 this grows without limit towards standstill; below the speed `low` it is held and falls smoothly to 0."""
    x = abs(v)
    if e < 0 and x < low: x /= low; return math.copysign(c * low ** e * x * (1.5 - 0.5 * x * x), v)
    return c * np.sign(v) * x ** e


class SpringDamper(Force):
    """Linear spring-damper between a point on body i and a point on body j.
    Force on j along the line: -(k (L - L0)^e sign + c Ldot^e sign)... exponent 1 gives the usual law."""

    def __init__(self, i, si, j, sj, k=0.0, c=0.0, L0=0.0, k_exp=1.0, c_exp=1.0):
        self.i, self.si, self.j, self.sj = i, np.asarray(si, float), j, np.asarray(sj, float)
        self.k, self.c, self.L0, self.ke, self.ce = k, c, L0, k_exp, c_exp
        self.last = (0.0, 0.0)

    def apply(self, S, t, F, T, model):
        a, b = S.A[self.i] @ self.si, S.A[self.j] @ self.sj
        pi, pj = S.r[self.i] + a, S.r[self.j] + b
        d = pj - pi
        L = np.linalg.norm(d)
        n = d / L if L > 1e-12 else np.array([1.0, 0, 0])
        vi = S.v[self.i] + cross(S.w[self.i], a)
        vj = S.v[self.j] + cross(S.w[self.j], b)
        Ld = (vj - vi) @ n
        x = L - self.L0
        fs = self.k * np.sign(x) * abs(x) ** self.ke
        fd = damping(self.c, Ld, self.ce, V_LOW)
        f = -(fs + fd) * n                       # force on j
        F[self.j] += f; T[self.j] += cross(b, f)
        F[self.i] -= f; T[self.i] -= cross(a, f)

    def ends(self): return [(self.i, self.si), (self.j, self.sj)]

    def rate(self, S):
        a, b = S.A[self.i] @ self.si, S.A[self.j] @ self.sj; d = S.r[self.j] + b - S.r[self.i] - a
        return float((S.v[self.j] + cross(S.w[self.j], b) - S.v[self.i] - cross(S.w[self.i], a)) @ d / max(np.linalg.norm(d), 1e-12))


class Compiled:
    """The joint equations of a list of constraints, evaluated by the compiled code in fast.py. Other kinds of constraint are left in `rest`."""
    KINDS = {Spherical: (0, ("si", "sj")), Dot1: (1, ("a", "b")), Dot2: (2, ("a", "si", "sj")), RevoluteDriver: (3, ("f", "g", "fj"))}

    def __init__(self, cs, rows):
        self.all = [(c, r) for c, r in zip(cs, rows) if type(c) in self.KINDS]; self.rest = [(c, r) for c, r in zip(cs, rows) if type(c) not in self.KINDS]
        n = len(self.all); I = np.int64; self.m = max([r + c.rows for c, r in self.all], default=0); K = [self.KINDS[type(c)] for c, _ in self.all]
        self.kind = np.array([k for k, _ in K], I); self.i = np.array([c.i for c, _ in self.all], I); self.j = np.array([c.j for c, _ in self.all], I)
        self.row = np.array([r for _, r in self.all], I); self.X = np.zeros((n, 3, 3)); self.f = np.zeros((n, 3)); self.fun = []
        for a, (c, _) in enumerate(self.all):
            for b, name in enumerate(K[a][1]): self.X[a, b] = getattr(c, name)
            if K[a][0] == 1: self.f[a, 0] = c.c
            elif K[a][0] == 2 and type(c.f) is Constant: self.f[a, 0] = c.f.c
            elif K[a][0] >= 2: self.fun.append((a, c.f if K[a][0] == 2 else c.p))

    def eval(self, S, t):
        for a, f in self.fun: self.f[a] = f.value(t), f.d1(t), f.d2(t)
        return fast.joints(self.kind, self.i, self.j, self.row, self.X, self.f, S.r, S.A, S.v, S.w, self.m)


class FlexibleJoint(Force):
    """Bushing: the conditions of a joint act as spring-dampers instead of rigid constraints. Force on the bodies
    = -G^T (k (phi - phi0) + c dphi/dt), so each locked direction gets its own stiffness and free directions stay free."""

    def __init__(self, constraints, kt, ct, kr, cr):
        self.cs = constraints
        self.k = [kr if isinstance(c, Dot1) else kt for c in constraints]
        self.c = [cr if isinstance(c, Dot1) else ct for c in constraints]
        self.phi0 = [np.zeros(c.rows) for c in constraints]       # as assembled: no preload
        self.fc = Compiled(constraints, np.cumsum([0] + [c.rows for c in constraints])[:-1])
        self.kk, self.cc = (np.concatenate([np.full(c.rows, float(x)) for c, x in zip(constraints, X)]) for X in (self.k, self.c))

    def stiffness(self, x, E, S):
        """Values per direction (rows of E, on body i) for every row, and the offsets for the pose S and the preload."""
        pick = lambda key, n: float(np.broadcast_to(np.asarray(x.get(key, 0.0), float), 3)[n]); self.k, self.c, self.phi0 = [], [], []
        for c in self.cs:
            if isinstance(c, Dot1): v = E @ (S.A[c.i].T @ cross(S.A[c.j] @ c.b, S.A[c.i] @ c.a)); kind = "r"        # turning about v changes this row
            elif isinstance(c, Dot2): v = E @ c.a; kind = "t"
            else: self.k.append(float(np.max(x["kt"]))); self.c.append(float(np.max(x["ct"]))); self.phi0.append(c.phi(S, 0.0)); continue
            n = int(np.argmax(np.abs(v))); k = max(pick("k" + kind, n), 1e-9); self.k.append(k); self.c.append(pick("c" + kind, n))
            self.phi0.append(c.phi(S, 0.0) + np.sign(v[n]) * pick("f" + kind, n) / k)
        self.kk, self.cc = (np.concatenate([np.full(c.rows, float(y)) for c, y in zip(self.cs, X)]) for X in (self.k, self.c))

    def lam(self, S, t):
        out = []
        for c, k, d, p0 in zip(self.cs, self.k, self.c, self.phi0):
            vel = sum(b @ np.r_[S.v[i], S.w[i]] for i, b in c.blocks(S, t))
            out.append(k * (c.phi(S, t) - p0) + d * vel)
        return out

    def apply(self, S, t, F, T, model):
        if not self.fc.rest:
            x = self.fc; phi, Bi, Bj, _, _ = x.eval(S, t)
            return fast.bushing(x.kind, x.i, x.j, x.row, Bi, Bj, phi, np.concatenate(self.phi0), self.kk, self.cc, S.v, S.w, F, T)
        for c, l in zip(self.cs, self.lam(S, t)):
            for i, b in c.blocks(S, t):
                f = -b.T @ l; F[i] += f[:3]; T[i] += f[3:]


class TorsionalSpringDamper(Force):
    """Torsion spring and damper between bodies i and j about an axis fixed on body i. coord: RotCoord, the angle turned since the start pose,
    full turns included. Torque on j about the axis = -(k (angle - theta0)^ke + c rate^ce), always against the sign of the base."""

    def __init__(self, coord, si, sj, k=0.0, c=0.0, theta0=0.0, k_exp=1.0, c_exp=1.0):
        self.x, self.i, self.j, self.si, self.sj, self.k, self.c, self.th0, self.ke, self.ce = coord, coord.i, coord.j, si, sj, k, c, theta0, k_exp, c_exp

    def apply(self, S, t, F, T, model):
        a = self.x.value(S) - self.th0; w = self.x.rate(S)
        tq = -(self.k * np.sign(a) * abs(a) ** self.ke + damping(self.c, w, self.ce, W_LOW)) * (S.A[self.i] @ self.x.h)
        T[self.j] += tq; T[self.i] -= tq

    def ends(self): return [(self.i, self.si), (self.j, self.sj)]
    def rate(self, S): return self.x.rate(S)


class AppliedForce(Force):
    """Force (or torque) on a body: constant/time function times a direction.
    frame: 'world', 'body' or the index of the body the direction is fixed to. torque=True applies a pure moment.
    reaction: (body index, local point) that gets the opposite load. A force then acts along the line from the reaction point to the
    point of application (positive pushes the two apart), so that the pair has no moment; a torque keeps its direction."""

    def __init__(self, body, direction, func: Function, point_local=(0, 0, 0), frame="world", torque=False, reaction=None):
        self.b, self.d, self.f = body, np.asarray(direction, float), as_function(func)
        self.s, self.frame, self.torque, self.re = np.asarray(point_local, float), body if frame == "body" else frame, torque, reaction

    def apply(self, S, t, F, T, model):
        a = S.A[self.b] @ self.s
        if self.re: rb, rs = self.re; ra = S.A[rb] @ rs
        if self.re and not self.torque:
            d = S.r[self.b] + a - S.r[rb] - ra; L = np.linalg.norm(d)
            if L < 1e-9: raise RuntimeError(f"action-reaction force on '{model.bodies[self.b].name}': its two points meet at t = {t:.4g} s, so it has no direction")
            d = d / L
        else: d = self.d if self.frame == "world" else S.A[self.frame] @ self.d
        val = (self.f.at(t, S) if self.refs else self.f.value(t)) * d
        if self.torque:
            T[self.b] += val
            if self.re: T[rb] -= val
        else:
            F[self.b] += val; T[self.b] += cross(a, val)
            if self.re: F[rb] -= val; T[rb] -= cross(ra, val)

    refs = False               # True: the function also depends on the state (results in an expression)
    def ends(self): return [(self.b, self.s)] + ([self.re] if self.re else [])


# ---------------------------------------------------------------- model
class Model:
    def __init__(self):
        self.bodies: list[Body] = []
        self.constraints: list[Constraint] = []
        self.joints: list[Joint] = []
        self.forces: list[Force] = []
        self.loop = None                           # loop.Loop: accelerations and loads used in expressions
        self.driven = ()                           # joints whose motor is added later
        self.off: set = set()                      # ids of constraints that events have switched off
        self.coords: list = []                     # coordinates that carry a turn count (extra solver states)
        self.ground = self.add_body("ground", fixed=True)

    # -- construction
    def add_body(self, name, mass=1.0, inertia=None, r=(0, 0, 0), q=(1, 0, 0, 0), v=(0, 0, 0), w=(0, 0, 0), fixed=False):
        b = Body(name, float(mass), np.eye(3) if inertia is None else np.asarray(inertia, float), np.array(r, float),
                 np.array(q, float) / np.linalg.norm(q), np.array(v, float), np.array(w, float), fixed, len(self.bodies))
        self.bodies.append(b)
        return b

    @property
    def dynamic(self):
        return [b for b in self.bodies if not b.fixed]

    def body(self, name):
        return next(b for b in self.bodies if b.name == name)

    def _joint_frames(self, bi, bj, point, axis):
        si, sj = bi.local_point(point), bj.local_point(point)
        h = np.asarray(axis, float) / np.linalg.norm(axis)
        f, g = perpendicular_pair(h)
        return si, sj, bi.local_vec(h), bi.local_vec(f), bi.local_vec(g), bj.local_vec(h), bj.local_vec(f), bj.local_vec(g)

    def _add_joint(self, jt):
        """self.flex = dict(kt, ct, kr, cr, ft, fr) makes the joints added next flexible; motors stay rigid. The values are numbers, or lists for the
        directions f, g and axis of the joint (world X, Y, Z for a joint without an axis). ft, fr: preload force and torque on part B."""
        self.joints.append(jt)
        if self.flex and jt.kind not in ("gear", "rack", "coupler", "curve"):
            soft = [c for c in jt.constraints if c is not jt.driver and not isinstance(c, Coupler)]
            S = self._state0(); x = self.flex; A = S.A[jt.i]; E = np.array([jt.f_i, jt.g_i, jt.axis_i]) if jt.axis_i is not None else A.T      # rows: directions on body i
            if any(np.ndim(x.get(k, 0)) for k in ("kt", "ct", "ft")):
                new = [q for c in soft for q in ([Dot2(c.i, e, c.si, c.j, c.sj) for e in E] if isinstance(c, Spherical) else [c])]; jt.constraints = new + [c for c in jt.constraints if c not in soft]; soft = new
            jt.flex = self.add_force(FlexibleJoint(soft, 0.0, 0.0, 0.0, 0.0)); jt.flex.stiffness(x, E, S)
            self.constraints.extend(c for c in jt.constraints if c not in soft)
        else:
            self.constraints.extend(jt.constraints)
        return jt

    flex = None
    friction = ()               # JointFriction of every joint that has friction (motion/friction.py)

    def _state0(self):
        S = State(*(np.array([getattr(b, k) for b in self.bodies]) for k in "rqvw"))
        S.aux = np.zeros(len(self.coords)); return S

    def _coord(self, c):
        if c.kind == "rot": c.k = len(self.coords); self.coords.append(c)
        else: c.x0 = c.value(self._state0())
        return c

    def rot_coord(self, jt):
        bi, bj = self.bodies[jt.i], self.bodies[jt.j]
        return self._coord(RotCoord(jt.i, jt.axis_i, jt.f_i, jt.g_i, jt.j, bj.local_vec(bi.A @ jt.f_i)))

    def trans_coord(self, jt): return self._coord(TransCoord(jt.i, jt.axis_i, jt.s_i, jt.j, jt.s_j))

    def joint_coord(self, jt):
        if jt.kind in ("revolute", "screw"): return self.rot_coord(jt)
        if jt.kind == "prismatic": return self.trans_coord(jt)
        raise ValueError(f"joint '{jt.name}' ({jt.kind}) has no single motion to couple; use a revolute, screw or prismatic joint")

    def add_coupler(self, name, inp: Joint, out: Joint, f: Function):
        """Motion of `out` = f(motion of `inp`), both zero at the start pose (rad or m). Only force along, or torque about,
        the joint axes is transmitted."""
        c = Coupler(self.joint_coord(out), self.joint_coord(inp), f)
        return self._add_joint(Joint(name, "coupler", out.i, out.j, [c], out.s_i, out.s_j, out.axis_i, None, out.f_i, out.g_i))

    def add_gear(self, name, j1: Joint, j2: Joint, z1, z2, internal=False, pressure_angle=np.radians(20)):
        """Spur gears on part B of two parallel revolute joints; z1, z2 are teeth numbers (or pitch radii), the pitch radii follow
        from the distance between the axes. The tooth force acts in the plane of the first joint's point."""
        b1, b2 = self.bodies[j1.j], self.bodies[j2.j]
        for j in (j1, j2):
            if j.kind != "revolute": raise ValueError(f"gear '{name}': joint '{j.name}' must be a revolute joint")
        if b1 is b2: raise ValueError(f"gear '{name}': the two joints must carry different parts")
        h, h2 = self.bodies[j1.i].A @ j1.axis_i, self.bodies[j2.i].A @ j2.axis_i
        if np.linalg.norm(cross(h, h2)) > 1e-4: raise ValueError(f"gear '{name}': the two axes are not parallel")
        c1 = b1.r + b1.A @ j1.s_j; c2 = b2.r + b2.A @ j2.s_j; c2 = c2 - ((c2 - c1) @ h) * h
        C = np.linalg.norm(c2 - c1)
        if min(z1, z2) <= 0 or C < 1e-9 or (internal and z1 == z2): raise ValueError(f"gear '{name}': needs two different axes and valid teeth numbers")
        if not internal: a1, a2, sep = C * z1 / (z1 + z2), -C * z2 / (z1 + z2), 1.0
        elif z2 > z1: a1, a2, sep = -C * z1 / (z2 - z1), -C * z2 / (z2 - z1), -1.0
        else: a1, a2, sep = C * z1 / (z1 - z2), C * z2 / (z1 - z2), -1.0
        e = (c2 - c1) / C
        m = GearMesh(b1.index, b1.local_vec(h), b1.local_point(c1), a1, b2.index, b2.local_point(c2), a2, sep, np.tan(pressure_angle))
        m.ang = [self._coord(MeshAngle(m, b.index, b.local_vec(e))) for b in (b1, b2)]
        P = c1 + a1 * e
        return self._add_joint(Joint(name, "gear", b1.index, b2.index, [m], b1.local_point(P), b2.local_point(P)))

    def add_rack(self, name, pinion: Joint, rack: Joint, radius, pressure_angle=np.radians(20), flip=False):
        """Pinion on part B of a revolute joint, rack on part B of a prismatic joint. The rack lies on the side of the pinion
        where the rack joint's point (or, if that is on the axis, its centre of mass) is; flip selects the other side."""
        if pinion.kind != "revolute" or rack.kind != "prismatic": raise ValueError(f"rack '{name}': needs a revolute joint (pinion) and a prismatic joint (rack)")
        b1, b2 = self.bodies[pinion.j], self.bodies[rack.j]
        h, u = self.bodies[pinion.i].A @ pinion.axis_i, self.bodies[rack.i].A @ rack.axis_i
        if abs(h @ u) > 1e-4: raise ValueError(f"rack '{name}': the rack must move at right angles to the pinion axis")
        if radius <= 0: raise ValueError(f"rack '{name}': the pitch radius must be above 0")
        c1 = b1.r + b1.A @ pinion.s_j; e = cross(u, h); e /= np.linalg.norm(e)
        side = (b2.r + b2.A @ rack.s_j - c1) @ e
        if abs(side) < 1e-9: side = (b2.r - c1) @ e
        if (side < 0) != flip: e = -e
        m = GearMesh(b1.index, b1.local_vec(h), b1.local_point(c1), radius, b2.index, b2.local_point(c1), 0.0, 1.0, np.tan(pressure_angle), b2.local_vec(e))
        m.ang = [self._coord(MeshAngle(m, b1.index, b1.local_vec(e)))]
        P = c1 + radius * e
        return self._add_joint(Joint(name, "rack", b1.index, b2.index, [m], b1.local_point(P), b2.local_point(P)))

    def add_revolute(self, name, bi, bj, point, axis, motor=None):
        """motor: Function giving the relative rotation of j about the axis (rad) in addition to the initial angle."""
        si, sj, hi, fi, gi, hj, fj, gj = self._joint_frames(bi, bj, point, axis)
        i, j = bi.index, bj.index
        cs = [Spherical(i, si, j, sj), Dot1(i, hi, j, fj), Dot1(i, hi, j, gj)]
        drv = None
        if motor is not None:
            ang0 = np.arctan2(bj.A @ fj @ (bi.A @ gi), (bj.A @ fj) @ (bi.A @ fi))
            drv = RevoluteDriver(i, fi, gi, j, fj, _Offset(motor, ang0))
            cs.append(drv)
        return self._add_joint(Joint(name, "revolute", i, j, cs, si, sj, hi, drv, fi, gi))

    def add_prismatic(self, name, bi, bj, point, axis, motor=None):
        """motor: Function giving the extra displacement of j along the axis."""
        si, sj, hi, fi, gi, hj, fj, gj = self._joint_frames(bi, bj, point, axis)
        i, j = bi.index, bj.index
        cs = [Dot2(i, fi, si, j, sj), Dot2(i, gi, si, j, sj),
              Dot1(i, hi, j, fj), Dot1(i, hi, j, gj), Dot1(i, fi, j, gj)]
        drv = None
        if motor is not None:
            d0 = (bj.r + bj.A @ sj - bi.r - bi.A @ si) @ (bi.A @ hi)
            drv = Dot2(i, hi, si, j, sj, _Offset(motor, d0))
            cs.append(drv)
        return self._add_joint(Joint(name, "prismatic", i, j, cs, si, sj, hi, drv, fi, gi))

    def add_spherical(self, name, bi, bj, point):
        si, sj = bi.local_point(point), bj.local_point(point)
        return self._add_joint(Joint(name, "spherical", bi.index, bj.index, [Spherical(bi.index, si, bj.index, sj)], si, sj))

    def add_fixed(self, name, bi, bj, point=None):
        point = 0.5 * (bi.r + bj.r) if point is None else point
        si, sj, hi, fi, gi, hj, fj, gj = self._joint_frames(bi, bj, point, (0, 0, 1))
        i, j = bi.index, bj.index
        cs = [Spherical(i, si, j, sj), Dot1(i, hi, j, fj), Dot1(i, hi, j, gj), Dot1(i, fi, j, gj)]
        return self._add_joint(Joint(name, "fixed", i, j, cs, si, sj, hi, None, fi, gi))

    def add_universal(self, name, bi, bj, point, axis, axis2):
        """axis: direction of shaft i, axis2: direction of shaft j. The cross pin on i is normal to both shafts at the start
        pose (any normal when they are in line); the pin on j is at right angles to it."""
        a, b = np.asarray(axis, float) / np.linalg.norm(axis), np.asarray(axis2, float) / np.linalg.norm(axis2)
        if abs(a @ b) < 1e-3: raise ValueError(f"universal joint '{name}': the shafts must not be at right angles")
        pi = cross(a, b); pi = pi / np.linalg.norm(pi) if np.linalg.norm(pi) > 1e-6 else perpendicular_pair(a)[0]
        pj = cross(b, pi)
        si, sj = bi.local_point(point), bj.local_point(point)
        cs = [Spherical(bi.index, si, bj.index, sj), Dot1(bi.index, bi.local_vec(pi), bj.index, bj.local_vec(pj))]
        return self._add_joint(Joint(name, "universal", bi.index, bj.index, cs, si, sj, bi.local_vec(a), None, bi.local_vec(pi), bi.local_vec(cross(a, pi))))

    def add_primitive(self, name, kind, bi, bj, point, axis, axis2=None, motor=None):
        """planar: faces stay flush (3 rows, axis = normal). inplane: point of j stays in a plane of i (1). inline: point of j stays
        on a line of i (2). parallel: axes stay parallel (2). perpendicular: axis on i and axis2 on j stay at right angles (1).
        angle: the angle between them stays as drawn, or changes by motor(t) (1)."""
        si, sj, hi, fi, gi, hj, fj, gj = self._joint_frames(bi, bj, point, axis)
        i, j = bi.index, bj.index
        par = lambda: [Dot1(i, hi, j, fj), Dot1(i, hi, j, gj)]
        if kind == "planar": cs = [Dot2(i, hi, si, j, sj)] + par()
        elif kind == "inplane": cs = [Dot2(i, hi, si, j, sj)]
        elif kind == "inline": cs = [Dot2(i, fi, si, j, sj), Dot2(i, gi, si, j, sj)]
        elif kind == "parallel": cs = par()
        elif kind == "angle":
            b = np.asarray(axis2, float) / np.linalg.norm(axis2); c = float(bi.A @ hi @ b)
            if abs(c) > 0.9998: raise ValueError(f"joint '{name}': the two axes are almost parallel; use a parallel joint")
            from .mates import AngleCoord
            from .path import PathDriver
            x = self._coord(AngleCoord(i, hi, j, bj.local_vec(b))); drv = PathDriver(x, motor) if motor is not None else None
            return self._add_joint(Joint(name, kind, i, j, [drv or Dot1(i, hi, j, bj.local_vec(b), c)], si, sj, hi, drv, fi, gi, coord=x))
        elif kind == "perpendicular":
            b = np.asarray(axis2, float) / np.linalg.norm(axis2)
            if abs(bi.A @ hi @ b) > 1e-3: raise ValueError(f"joint '{name}': the two axes are not at right angles")
            cs = [Dot1(i, hi, j, bj.local_vec(b))]
        else: raise ValueError(kind)
        return self._add_joint(Joint(name, kind, i, j, cs, si, sj, hi, None, fi, gi))

    def add_distance(self, name, bi, bj, point, point2, motor=None):
        """The distance between a point of i and point2 of j stays as drawn, or changes by motor(t) (m)."""
        from .mates import DistCoord
        from .path import PathDriver, PointDistance
        L = float(np.linalg.norm(np.subtract(point2, point)))
        if L < 1e-6: raise ValueError(f"joint '{name}': the two points are the same; use a spherical joint")
        si, sj = bi.local_point(point), bj.local_point(point2)
        x = self._coord(DistCoord(bi.index, si, bj.index, sj)); drv = PathDriver(x, motor) if motor is not None else None
        return self._add_joint(Joint(name, "distance", bi.index, bj.index, [drv or PointDistance(bi.index, si, bj.index, sj, L)], si, sj, None, drv, coord=x))

    def add_path(self, name, bi, bj, point, points, closed=False, follow=False, up=None, motor=None):
        """The point of j stays on the curve through `points` (world, start pose) on i. follow: j keeps its direction to the curve; up: and does not
        roll against this direction of i. motor: distance along the curve (m) from the start pose."""
        from .path import AlongPath, OnPath, Path, PathCoord, PathDriver
        pt = Path([bi.local_point(p) for p in points], closed); s0 = pt.nearest(bi.local_point(point)); u = bi.A @ pt.at(s0)[1]; u /= np.linalg.norm(u)
        x = self._coord(PathCoord(pt, bi.index, bj.index, bj.local_point(point), s0)); cs = [OnPath(x)]
        if follow: cs.append(AlongPath(x, bj.local_vec(u)))
        if follow and up is not None:
            side = cross(u, np.asarray(up, float)); n = np.linalg.norm(side)
            if n < 1e-3 * np.linalg.norm(up): raise ValueError(f"path '{name}': the path starts along the up direction")
            cs.append(Dot1(bi.index, bi.local_vec(np.asarray(up, float) / np.linalg.norm(up)), bj.index, bj.local_vec(side / n)))
        drv = PathDriver(x, motor) if motor is not None else None
        return self._add_joint(Joint(name, "path", bi.index, bj.index, cs + ([drv] if drv else []), bi.local_point(point), bj.local_point(point), None, drv, coord=x))

    def add_curves(self, name, bi, bj, p1, p2, closed1=False, closed2=False):
        """Curves through p1 on i and p2 on j (world, start pose, in parallel planes) always touch."""
        from .curves import CurveTouch, common_plane
        from .path import Path
        N = common_plane(p1, p2, name)
        try: c = CurveTouch(Path([bi.local_point(p) for p in p1], closed1), Path([bj.local_point(p) for p in p2], closed2), bi.index, bj.index, bi.local_vec(N), bi.A.T @ bj.A, bi.A.T @ (bj.r - bi.r))
        except ValueError as ex: raise ValueError(f"joint '{name}': {ex}") from None
        for x in c.params: self._coord(x)
        P = bj.r + bj.A @ c.c2.at(c.u0)[0]; return self._add_joint(Joint(name, "curve", bi.index, bj.index, [c], bi.local_point(P), bj.local_point(P)))

    def add_screw(self, name, bi, bj, point, axis, lead, motor=None):
        """lead: advance of j along the axis per turn (m), positive = right-hand thread. motor drives the rotation."""
        jt = self.add_cylindrical(name, bi, bj, point, axis, motor)
        jt.kind = "screw"
        c = Coupler(self.trans_coord(jt), self.rot_coord(jt), Linear(lead / (2 * np.pi)))
        jt.constraints.append(c); self.constraints.append(c)
        return jt

    def add_cylindrical(self, name, bi, bj, point, axis, motor=None):
        si, sj, hi, fi, gi, hj, fj, gj = self._joint_frames(bi, bj, point, axis)
        i, j = bi.index, bj.index
        cs = [Dot2(i, fi, si, j, sj), Dot2(i, gi, si, j, sj), Dot1(i, hi, j, fj), Dot1(i, hi, j, gj)]
        drv = None
        if motor is not None:
            drv = RevoluteDriver(i, fi, gi, j, fj, _Offset(motor, 0.0)); cs.append(drv)
        return self._add_joint(Joint(name, "cylindrical", i, j, cs, si, sj, hi, drv, fi, gi))

    def add_force(self, f): self.forces.append(f); return f

    # -- layout
    def _layout(self):
        self.dyn_idx = [b.index for b in self.bodies if not b.fixed]
        self.col = {bi: 6 * k for k, bi in enumerate(self.dyn_idx)}
        self.nd = 6 * len(self.dyn_idx)
        self.row0, m = [], 0
        for c in self.constraints:
            self.row0.append(m); m += c.rows
        self.row_at = {id(c): r for c, r in zip(self.constraints, self.row0)}
        self.m = m; self.compiled = Compiled(self.constraints, self.row0)
        self.colv = np.array([self.col.get(b.index, -1) for b in self.bodies], np.int64); self.idx = np.array(self.dyn_idx, np.int64)
        self.massv = np.array([float(b.mass) for b in self.bodies]); self.inert = np.array([np.asarray(b.inertia, float) for b in self.bodies])

    # -- state packing
    def pack(self):
        d = self.dynamic
        return np.concatenate([np.concatenate([b.r for b in d]), np.concatenate([b.q for b in d]),
                               np.concatenate([b.v for b in d]), np.concatenate([b.w for b in d]), np.zeros(len(self.coords))])

    def unpack(self, y):
        n = len(self.dyn_idx)
        N = len(self.bodies)
        r = np.zeros((N, 3)); q = np.tile([1.0, 0, 0, 0], (N, 1)); v = np.zeros((N, 3)); w = np.zeros((N, 3))
        for b in self.bodies:
            if b.fixed:
                r[b.index], q[b.index] = b.r, b.q
        R = y[:3 * n].reshape(n, 3); Q = y[3 * n:7 * n].reshape(n, 4)
        V = y[7 * n:10 * n].reshape(n, 3); W = y[10 * n:13 * n].reshape(n, 3)
        for k, bi in enumerate(self.dyn_idx):
            r[bi], v[bi], w[bi] = R[k], V[k], W[k]
            q[bi] = Q[k] / np.linalg.norm(Q[k])
        S = State(r, q, v, w); S.aux = y[13 * n:]
        return S

    def write_back(self, S):
        for b in self.dynamic:
            b.r, b.q, b.v, b.w = S.r[b.index].copy(), S.q[b.index].copy(), S.v[b.index].copy(), S.w[b.index].copy()

    # -- constraint assembly
    def _assemble(self, S, t, need_acc=True, need_vel=True):
        G = np.zeros((self.m, self.nd)); phi = np.zeros(self.m)
        acc = np.zeros(self.m) if need_acc else None
        vel = np.zeros(self.m) if need_vel else None
        x = self.compiled
        if x.all:
            p, Bi, Bj, ve, ac = x.eval(S, t); fast.scatter(x.kind, x.i, x.j, x.row, self.colv, Bi, Bj, G); n = len(p); phi[:n] = p
            if need_acc: acc[:n] = ac
            if need_vel: vel[:n] = ve
            for c, r0 in x.all if self.off else ():
                if id(c) in self.off:
                    for z in (phi, G, vel, acc):
                        if z is not None: z[r0:r0 + c.rows] = 0
        for c, r0 in x.rest:
            if id(c) in self.off: continue         # zero row: no condition, no reaction
            sl = slice(r0, r0 + c.rows)
            phi[sl] = c.phi(S, t)
            for bi, blk in c.blocks(S, t):
                if bi in self.col:
                    G[sl, self.col[bi]:self.col[bi] + 6] += blk
            if need_acc: acc[sl] = c.acc_rhs(S, t)
            if need_vel: vel[sl] = c.vel_rhs(S, t)
        return phi, G, vel, acc

    @staticmethod
    def _independent_rows(G, tol=1e-7):
        """Greedy in constraint order: a row is kept if it is independent of the rows kept before it.
        Dropped rows get zero multipliers (reaction zero); which row of a dependent set is dropped is therefore
        the later one in the order the joints were added."""
        return fast.independent_rows(np.ascontiguousarray(G), tol)

    def row_of(self, c): return next(r for r, x in zip(self.row0, self.constraints) if x is c)

    def shared_load(self, S, t=0.0, extra=None):
        """Which reactions rigid bodies do not determine: loads that can be changed without changing the motion.
        extra: list of (key, rows on the generalized velocities) for closed contacts. Returns (joint names, keys)."""
        _, G, _, _ = self._assemble(S, t, False, False); extra = extra or []
        A = np.vstack([G] + [r for _, r in extra]) if extra else G
        if not len(A): return [], []
        A = A / np.maximum(np.linalg.norm(A, axis=1), 1e-30)[:, None]
        U, s, _ = np.linalg.svd(A); N = U[:, int((s > 1e-7 * max(s[0], 1e-30)).sum()):]       # A^T N = 0
        def free(rows, B): return N.shape[1] > 0 and np.abs(B.T @ N[rows]).max() > 1e-6
        jn = []
        for jt in self.joints:
            for b in {jt.i, jt.j} & set(self.col):
                o = self.col[b]; idx = [self.row_of(c) + k for c in jt.constraints if not (jt.flex and any(c is x for x in jt.flex.cs)) for k in range(c.rows)]
                if idx and free(idx, A[idx][:, o:o + 6]): jn.append(jt.name); break
        keys, k0 = [], len(G); per = {}
        for key, rows in extra: per.setdefault(key, []).extend(range(k0, k0 + len(rows))); k0 += len(rows)
        for key, idx in per.items():
            for b in set(key) & set(self.col):
                o = self.col[b]
                if free(idx, A[idx][:, o:o + 6]): keys.append(key); break
        return jn, keys

    def reflected_inertia(self, joint, frames):
        """Inertia (kg m2) or mass (kg) felt by the motor of this joint: effort per unit of motor acceleration, other motors holding
        their own motion. For a mechanism with one motor and no other freedom this is 2 x kinetic energy / speed^2.
        Gravity, applied forces, contacts and flexible joints are not included. nan where the motion is locked or the motor is redundant."""
        out = np.full(len(frames), np.nan); d = self.row_of(joint.driver)
        for k, fr in enumerate(frames):
            self.off = set(fr.off); _, G, _, _ = self._assemble(fr.S, fr.t, False, False); H = G.copy()                     # H = G M^-1/2
            for bi in self.dyn_idx:
                b = self.bodies[bi]; c = self.col[bi]; e, Q = np.linalg.eigh(fr.S.A[bi] @ b.inertia @ fr.S.A[bi].T)
                H[:, c:c + 3] /= math.sqrt(b.mass); H[:, c + 3:c + 6] = H[:, c + 3:c + 6] @ (Q / np.sqrt(e))
            g = H[d]; R = np.delete(H, d, axis=0); R = R[np.linalg.norm(R, axis=1) > 1e-14]
            if len(R):
                _, s, V = np.linalg.svd(R / np.linalg.norm(R, axis=1)[:, None], full_matrices=False); V = V[s > 1e-8 * s[0]]; p = g - V.T @ (V @ g); p -= V.T @ (V @ p)
            else: p = g
            if np.linalg.norm(p) > 1e-6 * np.linalg.norm(g): out[k] = 1 / (p @ p)
        return out

    def redundancy_report(self):
        """{joint name: (rows dropped, rows total)} at the initial configuration (only joints with dropped rows)."""
        self._layout()
        S = self.unpack(self.pack())
        _, G, _, _ = self._assemble(S, 0.0, False, False)
        keep = set(self._independent_rows(G).tolist())
        out = {}
        for jt in self.joints:
            rows = [self.row0[self.constraints.index(c)] + k for c in jt.constraints if c in self.constraints for k in range(c.rows)]
            dropped = sum(1 for r in rows if r not in keep)
            if dropped: out[jt.name] = (dropped, len(rows))
        return out

    # -- dynamics
    def dynamics(self, S, t, stab=0.0):
        """Accelerations, angular accelerations, multipliers and constraint matrix."""
        if self.loop is None: return self._dynamics(S, t, stab)
        def run(): x = self._dynamics(S, t, stab); return Frame(t, S, *x[:3], frozenset(self.off), self.last_friction), x
        return self.loop.solve(S, t, run)

    def _dynamics(self, S, t, stab=0.0, again=False):
        """stab (1/s) > 0 adds Baumgarte terms that pull the state back onto the constraints."""
        N = len(self.bodies)
        F = np.zeros((N, 3)); T = np.zeros((N, 3))
        for f in self.forces:
            f.apply(S, t, F, T, self)
        phi, G, vel, acc = self._assemble(S, t, need_vel=stab > 0)
        nd = self.nd
        if stab > 0 and self.m:
            u = np.zeros(nd)
            for bi in self.dyn_idx:
                c = self.col[bi]; u[c:c + 3] = S.v[bi]; u[c + 3:c + 6] = S.w[bi]
            acc = acc - 2 * stab * (G @ u - vel) - stab ** 2 * phi
        Q = np.zeros((nd, 0)); fs = None; self.last_friction = {}
        if self.friction:
            from .friction import System, fixed_point
            fs = System(self, S, t, G); dirs = fs.directions(np.concatenate([np.r_[S.v[b], S.w[b]] for b in self.dyn_idx]))
            if fs.n: Q = np.array([J.T @ d for J, d in zip(fs.J, dirs)]).T.copy()
            else: fs = None
        sol, keep = fast.solve(self.massv, self.inert, self.idx, S.A, S.w, F, T, G, acc, 1e-7, Q)
        if fs is not None:
            D = np.zeros((self.m, fs.n)); D[keep] = sol[nd:, 1:]; l0 = np.zeros(self.m); l0[keep] = sol[nd:, 0]; b = fixed_point(fs, l0, D)
            self.last_friction = fs.loads([x * d for x, d in zip(b, dirs)]); sol = sol[:, 0] + sol[:, 1:] @ b
        else: sol = sol[:, 0]
        lam = np.zeros(self.m); lam[keep] = sol[nd:]
        if not again and any([c.orient(lam[r0:r0 + 1]) for c, r0 in zip(self.constraints, self.row0) if isinstance(c, GearMesh)]):
            return self._dynamics(S, t, stab, True)                    # load on the other tooth flank
        a = np.zeros((N, 3)); al = np.zeros((N, 3))
        for bi in self.dyn_idx:
            c = self.col[bi]; a[bi] = sol[c:c + 3]; al[bi] = sol[c + 3:c + 6]
        return a, al, lam, G

    def rhs(self, t, y, stab=0.0):
        S = self.unpack(y)
        a, al, _, _ = self.dynamics(S, t, stab)
        self._last_acc = (a, al)
        n = len(self.dyn_idx)
        out = np.zeros_like(y)
        for k, bi in enumerate(self.dyn_idx):
            out[3 * k:3 * k + 3] = S.v[bi]
            out[3 * n + 4 * k:3 * n + 4 * k + 4] = 0.5 * quat_mul(np.array([0.0, *S.w[bi]]), S.q[bi])
            out[7 * n + 3 * k:7 * n + 3 * k + 3] = a[bi]
            out[10 * n + 3 * k:10 * n + 3 * k + 3] = al[bi]
        for c in self.coords: out[13 * n + c.k] = c.rate(S)
        return out

    # -- consistent initial conditions / drift correction
    def project(self, y, t, tol=1e-12, maxit=25):
        S = self.unpack(y)
        for _ in range(maxit):
            phi, G, _, _ = self._assemble(S, t, False, False)
            if np.max(np.abs(phi), initial=0.0) < tol:
                break
            keep = self._independent_rows(G)
            dx = -np.linalg.lstsq(G[keep], phi[keep], rcond=None)[0]
            self._apply_dx(S, dx)
        else:
            if np.max(np.abs(phi)) > 1e-8:
                raise RuntimeError(f"position projection failed, |phi|={np.max(np.abs(phi)):.2e}")
        phi, G, vel, _ = self._assemble(S, t, False, True)
        keep = self._independent_rows(G)
        u = np.zeros(self.nd)
        for bi in self.dyn_idx:
            c = self.col[bi]; u[c:c + 3] = S.v[bi]; u[c + 3:c + 6] = S.w[bi]
        if len(keep):
            du = -np.linalg.lstsq(G[keep], G[keep] @ u - vel[keep], rcond=None)[0]
            u = u + du
        for bi in self.dyn_idx:
            c = self.col[bi]; S.v[bi] = u[c:c + 3]; S.w[bi] = u[c + 3:c + 6]
        return self._repack(S)

    def _apply_dx(self, S, dx):
        for bi in self.dyn_idx:
            c = self.col[bi]
            S.r[bi] += dx[c:c + 3]
            S.q[bi] = quat_mul(quat_from_rotvec(dx[c + 3:c + 6]), S.q[bi])
            S.q[bi] /= np.linalg.norm(S.q[bi])
            S.A[bi] = quat_to_mat(S.q[bi])

    def _repack(self, S):
        d = self.dyn_idx
        S.aux = np.array([c.value(S) for c in self.coords])
        return np.concatenate([S.r[d].ravel(), S.q[d].ravel(), S.v[d].ravel(), S.w[d].ravel(), S.aux])

    # -- analysis
    def dof(self):
        """Degrees of freedom (6 n - rank G) and number of redundant constraint rows."""
        self._layout()
        S = self.unpack(self.pack())
        _, G, _, _ = self._assemble(S, 0.0, False, False)
        rank = len(self._independent_rows(G))
        return self.nd - rank, self.m - rank

    def simulate(self, t_end, dt=0.01, rtol=1e-9, atol=1e-11, method="DOP853", t0=0.0, max_step=None, callback=None, events=None):
        """callback(t, t_end) is called after every frame; return True from it to cancel. events: see motion/events.py."""
        self._layout()
        y0 = self.pack()
        S0 = self.unpack(y0)
        init_res = float(np.max(np.abs(self._assemble(S0, t0, False, False)[0]), initial=0.0))
        y = self.project(y0, t0)
        ts = np.arange(t0, t_end + 0.5 * dt, dt)
        res = Result(self, [])
        res.initial_residual = init_res
        ev = events
        if ev is not None: y = self.project(self._repack(ev.begin(self.unpack(y))), t0)
        for k, t in enumerate(ts):
            a0 = ts[k - 1] if k else t
            while a0 < t:                                       # one pass, or one per event inside the output step
                b0 = min(t, ev.next_time()) if ev is not None else t
                if b0 > a0:
                    sol = solve_ivp(self.rhs, (a0, b0), y, method=method, rtol=rtol, atol=atol,
                                    max_step=max_step if max_step else np.inf, dense_output=ev is not None)
                    if not sol.success:
                        raise RuntimeError(f"integration failed at t={b0}: {sol.message}")
                    te = ev.first(lambda s: self.unpack(sol.sol(s)), a0, b0) if ev is not None else None
                    y = self.project(sol.y[:, -1] if te is None or te >= b0 else sol.sol(te), b0 if te is None else te)
                    a0 = b0 if te is None else te
                if ev is not None and ev.next_time() <= a0 + 1e-12:
                    y = self.project(self._repack(ev.fire(self.unpack(y), a0)), a0)
                    if ev.stopped is not None: break
            if ev is not None and ev.stopped is not None and (ev.stopped < t or k == 0): break
            S = self.unpack(y)
            a, al, lam, _ = self.dynamics(S, t)
            res.frames.append(Frame(t, S, a, al, lam, frozenset(self.off))); self.last_state = S
            if callback is not None and callback(t, t_end):
                res.cancelled = True
                break
            if ev is not None and ev.stopped is not None: break
        return res

    def simulate_stiff(self, t_end, dt=0.01, rtol=1e-5, atol=1e-7, step_limit=None, drift_tol=1e-6, stab=50.0, jac_step=None, callback=None, events=None, atol_v=None):
        """atol_v: absolute tolerance of the speeds (m/s, rad/s), default atol. Near round-off (1e-9) the solver restarts over and over.
        For contact and friction: one continuous implicit (BDF) run instead of a restart at every output frame.
        Baumgarte terms (rate stab, 1/s) hold the constraints during the run, with a restart if the drift exceeds drift_tol.
        Output frames are projected exactly onto the constraints and their reactions are computed without those terms. step_limit(S, a, alpha) -> longest step."""
        self._layout()
        y = self.pack()
        res = Result(self, [])
        res.initial_residual = float(np.max(np.abs(self._assemble(self.unpack(y), 0.0, False, False)[0]), initial=0.0))
        y = self.project(y, 0.0)
        ts = np.arange(0.0, t_end + 0.5 * dt, dt)
        def frame(t, y):
            S = self.unpack(y); a, al, lam, _ = self.dynamics(S, t)
            res.frames.append(Frame(t, S, a, al, lam, frozenset(self.off), self.last_friction)); self.last_state = S
            res.cancelled = bool(callback is not None and callback(t, t_end))
            return res.cancelled
        ev = events
        if ev is not None: y = self.project(self._repack(ev.begin(self.unpack(y))), 0.0)
        if frame(ts[0], y) or len(ts) == 1 or (ev is not None and ev.stopped is not None): return res
        def start(t, y, h):
            f = lambda tt, yy: self.rhs(tt, yy, stab)
            def jac(tt, yy):                                   # fixed increment: scipy's shrinks with atol and drowns in round-off
                f0 = f(tt, yy); J = np.empty((len(yy), len(yy)))
                for c in range(len(yy)):
                    z = yy.copy(); z[c] += jac_step; J[:, c] = (f(tt, z) - f0) / (z[c] - yy[c])
                return J
            return BDF(f, t, y, ts[-1], rtol=rtol, atol=atol, first_step=min(h, ts[-1] - t) if h else None, jac=jac if jac_step else None)
        if atol_v is not None: n = len(self.dyn_idx); atol = np.full(len(y), atol); atol[7 * n:13 * n] = atol_v
        k = 1; s = start(0.0, y, min(dt, 1e-4))
        while s.status == "running":
            if step_limit is not None: s.max_step = max(step_limit(self.unpack(s.y), *self._last_acc), 1e-9)
            msg = s.step()
            if s.status == "failed": raise RuntimeError(f"integration failed at t={s.t}: {msg}")
            te = None
            if ev is not None:                                 # go back to the event if the step went past one
                f = s.dense_output(); b0 = min(s.t, ev.next_time()); te = ev.first(lambda q: self.unpack(f(q)), s.t_old, b0) if b0 > s.t_old else None
                if te is None and b0 <= s.t and ev.next_time() <= b0: te = b0
            upto = s.t if te is None else te
            if k < len(ts) and ts[k] <= upto:
                f = s.dense_output()
                while k < len(ts) and ts[k] <= upto:
                    if frame(ts[k], self.project(f(ts[k]), ts[k])): return res
                    k += 1
            if te is not None:
                y = self.project(self._repack(ev.fire(self.unpack(self.project(f(te), te)), te)), te)
                if ev.stopped is not None or te >= ts[-1]: return res
                s = start(te, y, min(dt, 1e-4)); continue
            if s.status == "running" and self.m and np.max(np.abs(self._assemble(self.unpack(s.y), s.t, False, False)[0])) > drift_tol:
                s = start(s.t, self.project(s.y, s.t), s.h_abs)
        return res


class _Offset(Function):
    def __init__(self, f, off): self.f, self.off = as_function(f), off
    def value(self, t): return self.off + self.f.value(t)
    def d1(self, t): return self.f.d1(t)
    def d2(self, t): return self.f.d2(t)


# ---------------------------------------------------------------- results
@dataclass
class Frame:
    t: float
    S: State
    a: np.ndarray
    alpha: np.ndarray
    lam: np.ndarray
    off: frozenset = frozenset()
    friction: dict = field(default_factory=dict)      # joint name -> (point, force, moment about the point) on body j
    mean: dict | None = None    # averaged runs: id(constraint) or joint name (friction) -> [(body, mean force and moment about its centre of mass)]
    joint_mean: dict | None = None      # averaged runs: joint name -> mean (force, moment about the moving joint point) on body j in world axes, then both in joint axes
    mean_forces: list | None = None      # averaged runs: per entry of model.forces (force, moment about the centre of mass) on every body

    def acting(self, c, S, lam):
        """Force and moment about the centre of mass on every body constraint c acts on."""
        return self.mean.get(id(c), []) if self.mean is not None else [(b, -blk.T @ lam) for b, blk in c.blocks(S, self.t)]


class Result:
    def __init__(self, model, frames):
        self.model, self.frames = model, frames
        self.initial_residual = 0.0
        self.cancelled = False

    @property
    def t(self): return np.array([f.t for f in self.frames])

    def _bi(self, body): return body if isinstance(body, int) else body.index

    def position(self, body, s_local=(0, 0, 0)):
        bi = self._bi(body); s = np.asarray(s_local, float)
        return np.array([f.S.r[bi] + f.S.A[bi] @ s for f in self.frames])

    def velocity(self, body, s_local=(0, 0, 0)):
        bi = self._bi(body); s = np.asarray(s_local, float)
        return np.array([f.S.v[bi] + np.cross(f.S.w[bi], f.S.A[bi] @ s) for f in self.frames])

    def acceleration(self, body, s_local=(0, 0, 0)):
        bi = self._bi(body); s = np.asarray(s_local, float)
        out = []
        for f in self.frames:
            sw = f.S.A[bi] @ s; w = f.S.w[bi]
            out.append(f.a[bi] + np.cross(f.alpha[bi], sw) + np.cross(w, np.cross(w, sw)))
        return np.array(out)

    def angular_velocity(self, body): return np.array([f.S.w[self._bi(body)] for f in self.frames])
    def angular_acceleration(self, body): return np.array([f.alpha[self._bi(body)] for f in self.frames])

    def constraint_residual(self):
        out = []
        for f in self.frames: self.model.off = set(f.off); out.append(np.max(np.abs(self.model._assemble(f.S, f.t, False, False)[0]), initial=0.0))
        return np.array(out)

    def joint_loads(self, joint: Joint):
        """{body index: (force[n,3], moment about the centre of mass[n,3])} on every body the joint or coupling acts on."""
        m, out = self.model, {}; n = len(self.frames)
        for k, fr in enumerate(self.frames):
            soft = dict(zip(map(id, joint.flex.cs), joint.flex.lam(fr.S, fr.t))) if joint.flex else {}
            for c in joint.constraints:
                if id(c) in soft: lam = soft[id(c)]
                else: r0 = m.row_of(c); lam = fr.lam[r0:r0 + c.rows]
                if isinstance(c, GearMesh): c.orient(lam)
                for bi, f in fr.acting(c, fr.S, lam):
                    F, T = out.setdefault(bi, (np.zeros((n, 3)), np.zeros((n, 3)))); F[k] += f[:3]; T[k] += f[3:]
            if fr.mean is not None:
                for bi, f in fr.mean.get(joint.name, []): F, T = out.setdefault(bi, (np.zeros((n, 3)), np.zeros((n, 3)))); F[k] += f[:3]; T[k] += f[3:]
            elif joint.name in fr.friction:
                P, f, mo = fr.friction[joint.name]
                for bi, s in ((joint.j, 1.0), (joint.i, -1.0)): F, T = out.setdefault(bi, (np.zeros((n, 3)), np.zeros((n, 3)))); F[k] += s * f; T[k] += s * (mo + cross(P - fr.S.r[bi], f))
        return out

    def joint_reaction(self, joint: Joint, frame="world"):
        """Force and moment exerted ON body j BY the joint, moment taken about the joint point.
        frame='world' or 'joint' (axes: f_i, g_i, axis, attached to body i). Returns (force[n,3], moment[n,3])."""
        m = self.model
        Fs, Ms = [], []
        for fr in self.frames:
            if fr.joint_mean is not None:                         # averaged step by step, so that turning during an output step does no harm
                x = fr.joint_mean.get(joint.name, np.zeros(12)); x = x[6:] if frame == "joint" and joint.axis_i is not None else x[:6]
                Fs.append(x[:3]); Ms.append(np.zeros(3) if joint.kind in ("gear", "rack", "curve") else x[3:]); continue
            Ft = np.zeros(3); Tt = np.zeros(3)
            soft = dict(zip(map(id, joint.flex.cs), joint.flex.lam(fr.S, fr.t))) if joint.flex else {}
            for c in joint.constraints:
                if id(c) in soft: lam = soft[id(c)]
                else:
                    r0 = m.row0[m.constraints.index(c)]
                    lam = fr.lam[r0:r0 + c.rows]
                if isinstance(c, GearMesh): c.orient(lam)
                for bi, f in fr.acting(c, fr.S, lam):
                    if bi == joint.j: Ft += f[:3]; Tt += f[3:]
            for bi, f in (fr.mean or {}).get(joint.name, []):
                if bi == joint.j: Ft += f[:3]; Tt += f[3:]
            P = fr.S.r[joint.j] + fr.S.A[joint.j] @ joint.s_j      # joint point as carried by body j
            Tp = Tt + np.cross(fr.S.r[joint.j] - P, Ft)
            if fr.mean is None and joint.name in fr.friction: _, x, y = fr.friction[joint.name]; Ft = Ft + x; Tp = Tp + y
            if joint.kind in ("gear", "rack", "curve"): Tp = np.zeros(3)        # the force acts at the pitch point or contact point
            if frame == "joint":
                A = fr.S.A[joint.i]
                E = np.array([A @ joint.f_i, A @ joint.g_i, A @ joint.axis_i]) if joint.axis_i is not None else np.eye(3)
                Ft, Tp = E @ Ft, E @ Tp
            Fs.append(Ft); Ms.append(Tp)
        return np.array(Fs), np.array(Ms)

    def driver_effort(self, joint: Joint):
        """Motor torque (revolute) or actuator force (prismatic) acting on body j along the joint axis."""
        m = self.model
        c = joint.driver
        if c is None:
            raise ValueError("joint has no motor")
        r0 = m.row0[m.constraints.index(c)]
        if joint.kind == "path": return np.array([-fr.lam[r0] / joint.coord.geom(fr.S)[5] for fr in self.frames])
        if joint.kind in ("distance", "angle"): return np.array([-fr.lam[r0] for fr in self.frames])
        out = []
        for fr in self.frames:
            lam = fr.lam[r0:r0 + 1]
            for bi, blk in c.blocks(fr.S, fr.t):
                if bi == joint.j:
                    h = fr.S.A[joint.i] @ joint.axis_i
                    comp = (-blk[:, 3:].T @ lam) if joint.kind != "prismatic" else (-blk[:, :3].T @ lam)
                    out.append(float(comp @ h))
        return np.array(out)

    def joint_motion(self, joint: Joint):
        """(displacement from the start pose, rate) of j against i: rotation about the axis, or travel for a prismatic joint."""
        if joint.coord is not None: return np.array([joint.coord.value(f.S) for f in self.frames]), np.array([joint.coord.rate(f.S) for f in self.frames])
        F = self.frames; i, j = joint.i, joint.j; S0 = F[0].S
        h = np.array([f.S.A[i] @ joint.axis_i for f in F])
        if joint.kind == "prismatic":
            d = np.array([f.S.r[j] + f.S.A[j] @ joint.s_j - f.S.r[i] - f.S.A[i] @ joint.s_i for f in F])
            x = np.einsum("ij,ij->i", d, h)
            v = np.array([f.S.v[j] + cross(f.S.w[j], f.S.A[j] @ joint.s_j) - f.S.v[i] - cross(f.S.w[i], f.S.r[j] + f.S.A[j] @ joint.s_j - f.S.r[i]) for f in F])
            return x - x[0], np.einsum("ij,ij->i", v, h)
        fj = S0.A[j].T @ S0.A[i] @ joint.f_i
        th = np.array([np.arctan2((f.S.A[j] @ fj) @ (f.S.A[i] @ joint.g_i), (f.S.A[j] @ fj) @ (f.S.A[i] @ joint.f_i)) for f in F])
        rate = np.array([f.S.w[j] - f.S.w[i] for f in F]); rate = np.einsum("ij,ij->i", rate, h)
        for k in range(1, len(F)):                          # turns between frames from the average speed
            th[k] = _unwrap(th[k], th[k - 1] + 0.5 * (rate[k] + rate[k - 1]) * (F[k].t - F[k - 1].t))
        return th, rate

    def coupling_effort(self, joint: Joint):
        """Gear, rack: tangential tooth force on part 2 (N, sign along the pitch direction). Ratio, cam: force along or torque
        about the driven joint's axis, on the driven part."""
        r0 = self.model.row0[self.model.constraints.index(joint.constraints[-1])]
        return np.array([-fr.lam[r0] for fr in self.frames])

    def kinetic_energy(self):
        out = []
        for f in self.frames:
            e = 0.0
            for b in self.model.dynamic:
                Iw = f.S.A[b.index] @ b.inertia @ f.S.A[b.index].T
                e += 0.5 * b.mass * f.S.v[b.index] @ f.S.v[b.index] + 0.5 * f.S.w[b.index] @ Iw @ f.S.w[b.index]
            out.append(e)
        return np.array(out)

    def potential_energy(self, g=(0.0, -9.80665, 0.0)):
        g = np.asarray(g)
        return np.array([-sum(b.mass * g @ f.S.r[b.index] for b in self.model.dynamic) for f in self.frames])
