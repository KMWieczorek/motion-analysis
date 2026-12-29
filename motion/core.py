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

import numpy as np
from scipy.integrate import solve_ivp, BDF

from .functions import Function, as_function, Constant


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


# ---------------------------------------------------------------- forces
class Force:
    def apply(self, S, t, F, T, model): ...


class Gravity(Force):
    def __init__(self, g=(0.0, -9.80665, 0.0)): self.g = np.asarray(g, float)

    def apply(self, S, t, F, T, model):
        for b in model.dynamic:
            F[b.index] += b.mass * self.g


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
        fd = self.c * np.sign(Ld) * abs(Ld) ** self.ce
        f = -(fs + fd) * n                       # force on j
        F[self.j] += f; T[self.j] += cross(b, f)
        F[self.i] -= f; T[self.i] -= cross(a, f)


class TorsionalSpringDamper(Force):
    """Torsion spring/damper about an axis fixed on body i (j = None -> ground-fixed second end).
    Angle measured with reference vectors f (on i) and fj (on j); valid for |angle| < pi."""

    def __init__(self, i, f, g, j, fj, k=0.0, c=0.0, theta0=0.0):
        self.i, self.f, self.g, self.j, self.fj, self.k, self.c, self.th0 = i, np.asarray(f, float), np.asarray(g, float), j, np.asarray(fj, float), k, c, theta0

    def apply(self, S, t, F, T, model):
        Fi, Gi = S.A[self.i] @ self.f, S.A[self.i] @ self.g
        fj = S.A[self.j] @ self.fj
        th = np.arctan2(fj @ Gi, fj @ Fi)
        h = cross(Fi, Gi)
        thd = (S.w[self.j] - S.w[self.i]) @ h
        tq = -(self.k * (th - self.th0) + self.c * thd) * h      # torque on j
        T[self.j] += tq; T[self.i] -= tq


class AppliedForce(Force):
    """Force (or torque) on a body: constant/time function times a direction.
    frame: 'world' or 'body'. torque=True applies a pure moment."""

    def __init__(self, body, direction, func: Function, point_local=(0, 0, 0), frame="world", torque=False):
        self.b, self.d, self.f = body, np.asarray(direction, float), as_function(func)
        self.s, self.frame, self.torque = np.asarray(point_local, float), frame, torque

    def apply(self, S, t, F, T, model):
        d = S.A[self.b] @ self.d if self.frame == "body" else self.d
        val = self.f.value(t) * d
        if self.torque:
            T[self.b] += val
        else:
            F[self.b] += val; T[self.b] += cross(S.A[self.b] @ self.s, val)


# ---------------------------------------------------------------- model
class Model:
    def __init__(self):
        self.bodies: list[Body] = []
        self.constraints: list[Constraint] = []
        self.joints: list[Joint] = []
        self.forces: list[Force] = []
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
        self.joints.append(jt)
        self.constraints.extend(jt.constraints)
        return jt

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

    def add_cylindrical(self, name, bi, bj, point, axis):
        si, sj, hi, fi, gi, hj, fj, gj = self._joint_frames(bi, bj, point, axis)
        i, j = bi.index, bj.index
        cs = [Dot2(i, fi, si, j, sj), Dot2(i, gi, si, j, sj), Dot1(i, hi, j, fj), Dot1(i, hi, j, gj)]
        return self._add_joint(Joint(name, "cylindrical", i, j, cs, si, sj, hi, None, fi, gi))

    def add_force(self, f): self.forces.append(f); return f

    # -- layout
    def _layout(self):
        self.dyn_idx = [b.index for b in self.bodies if not b.fixed]
        self.col = {bi: 6 * k for k, bi in enumerate(self.dyn_idx)}
        self.nd = 6 * len(self.dyn_idx)
        self.row0, m = [], 0
        for c in self.constraints:
            self.row0.append(m); m += c.rows
        self.m = m

    # -- state packing
    def pack(self):
        d = self.dynamic
        return np.concatenate([np.concatenate([b.r for b in d]), np.concatenate([b.q for b in d]),
                               np.concatenate([b.v for b in d]), np.concatenate([b.w for b in d])])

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
        return State(r, q, v, w)

    def write_back(self, S):
        for b in self.dynamic:
            b.r, b.q, b.v, b.w = S.r[b.index].copy(), S.q[b.index].copy(), S.v[b.index].copy(), S.w[b.index].copy()

    # -- constraint assembly
    def _assemble(self, S, t, need_acc=True, need_vel=True):
        G = np.zeros((self.m, self.nd)); phi = np.zeros(self.m)
        acc = np.zeros(self.m) if need_acc else None
        vel = np.zeros(self.m) if need_vel else None
        for c, r0 in zip(self.constraints, self.row0):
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
        m = G.shape[0]
        if m == 0:
            return np.array([], int)
        keep, Q = [], np.zeros((0, G.shape[1]))
        for i in range(m):
            g = G[i]; n = np.linalg.norm(g)
            if n < 1e-14:
                continue
            r = g - Q.T @ (Q @ g)
            r = r - Q.T @ (Q @ r)                      # re-orthogonalise
            rn = np.linalg.norm(r)
            if rn > tol * n:
                keep.append(i); Q = np.vstack([Q, r / rn])
        return np.array(keep, int)

    def redundancy_report(self):
        """{joint name: (rows dropped, rows total)} at the initial configuration (only joints with dropped rows)."""
        self._layout()
        S = self.unpack(self.pack())
        _, G, _, _ = self._assemble(S, 0.0, False, False)
        keep = set(self._independent_rows(G).tolist())
        out = {}
        for jt in self.joints:
            rows = [self.row0[self.constraints.index(c)] + k for c in jt.constraints for k in range(c.rows)]
            dropped = sum(1 for r in rows if r not in keep)
            if dropped: out[jt.name] = (dropped, len(rows))
        return out

    # -- dynamics
    def dynamics(self, S, t, stab=0.0):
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
        Mmat = np.zeros((nd, nd)); rhs = np.zeros(nd)
        for bi in self.dyn_idx:
            b = self.bodies[bi]; c = self.col[bi]
            Iw = S.A[bi] @ b.inertia @ S.A[bi].T
            Mmat[c:c + 3, c:c + 3] = b.mass * np.eye(3)
            Mmat[c + 3:c + 6, c + 3:c + 6] = Iw
            rhs[c:c + 3] = F[bi]
            rhs[c + 3:c + 6] = T[bi] - cross(S.w[bi], Iw @ S.w[bi])
        keep = self._independent_rows(G)
        k = len(keep)
        K = np.zeros((nd + k, nd + k)); K[:nd, :nd] = Mmat
        if k:
            K[:nd, nd:] = G[keep].T; K[nd:, :nd] = G[keep]
        sol = np.linalg.solve(K, np.concatenate([rhs, acc[keep]]))
        lam = np.zeros(self.m); lam[keep] = sol[nd:]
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
        return np.concatenate([S.r[d].ravel(), S.q[d].ravel(), S.v[d].ravel(), S.w[d].ravel()])

    # -- analysis
    def dof(self):
        """Degrees of freedom (6 n - rank G) and number of redundant constraint rows."""
        self._layout()
        S = self.unpack(self.pack())
        _, G, _, _ = self._assemble(S, 0.0, False, False)
        rank = len(self._independent_rows(G))
        return self.nd - rank, self.m - rank

    def simulate(self, t_end, dt=0.01, rtol=1e-9, atol=1e-11, method="DOP853", t0=0.0, max_step=None, callback=None):
        """callback(t, t_end) is called after every frame; return True from it to cancel."""
        self._layout()
        y0 = self.pack()
        S0 = self.unpack(y0)
        init_res = float(np.max(np.abs(self._assemble(S0, t0, False, False)[0]), initial=0.0))
        y = self.project(y0, t0)
        ts = np.arange(t0, t_end + 0.5 * dt, dt)
        res = Result(self, [])
        res.initial_residual = init_res
        for k, t in enumerate(ts):
            if k > 0:
                sol = solve_ivp(self.rhs, (ts[k - 1], t), y, method=method, rtol=rtol, atol=atol,
                                max_step=max_step if max_step else np.inf)
                if not sol.success:
                    raise RuntimeError(f"integration failed at t={t}: {sol.message}")
                y = self.project(sol.y[:, -1], t)
            S = self.unpack(y)
            a, al, lam, _ = self.dynamics(S, t)
            res.frames.append(Frame(t, S, a, al, lam))
            if callback is not None and callback(t, t_end):
                res.cancelled = True
                break
        return res

    def simulate_stiff(self, t_end, dt=0.01, rtol=1e-5, atol=1e-7, step_limit=None, drift_tol=1e-6, stab=50.0, callback=None):
        """For contact and friction: one continuous implicit (BDF) run instead of a restart at every output frame.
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
            res.frames.append(Frame(t, S, a, al, lam))
            res.cancelled = bool(callback is not None and callback(t, t_end))
            return res.cancelled
        if frame(ts[0], y) or len(ts) == 1: return res
        def start(t, y, h):
            return BDF(lambda tt, yy: self.rhs(tt, yy, stab), t, y, ts[-1], rtol=rtol, atol=atol, first_step=min(h, ts[-1] - t) if h else None)
        k = 1; s = start(0.0, y, min(dt, 1e-4))
        while s.status == "running":
            if step_limit is not None: s.max_step = max(step_limit(self.unpack(s.y), *self._last_acc), 1e-9)
            msg = s.step()
            if s.status == "failed": raise RuntimeError(f"integration failed at t={s.t}: {msg}")
            if k < len(ts) and ts[k] <= s.t:
                f = s.dense_output()
                while k < len(ts) and ts[k] <= s.t:
                    if frame(ts[k], self.project(f(ts[k]), ts[k])): return res
                    k += 1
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
        return np.array([np.max(np.abs(self.model._assemble(f.S, f.t, False, False)[0]), initial=0.0) for f in self.frames])

    def joint_reaction(self, joint: Joint, frame="world"):
        """Force and moment exerted ON body j BY the joint, moment taken about the joint point.
        frame='world' or 'joint' (axes: f_i, g_i, axis, attached to body i). Returns (force[n,3], moment[n,3])."""
        m = self.model
        Fs, Ms = [], []
        for fr in self.frames:
            Ft = np.zeros(3); Tt = np.zeros(3)
            for c in joint.constraints:
                r0 = m.row0[m.constraints.index(c)]
                lam = fr.lam[r0:r0 + c.rows]
                for bi, blk in c.blocks(fr.S, fr.t):
                    if bi == joint.j:
                        Ft += -blk[:, :3].T @ lam; Tt += -blk[:, 3:].T @ lam
            P = fr.S.r[joint.j] + fr.S.A[joint.j] @ joint.s_j      # joint point as carried by body j
            Tp = Tt + np.cross(fr.S.r[joint.j] - P, Ft)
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
        out = []
        for fr in self.frames:
            lam = fr.lam[r0:r0 + 1]
            for bi, blk in c.blocks(fr.S, fr.t):
                if bi == joint.j:
                    h = fr.S.A[joint.i] @ joint.axis_i
                    comp = (-blk[:, 3:].T @ lam) if joint.kind == "revolute" else (-blk[:, :3].T @ lam)
                    out.append(float(comp @ h))
        return np.array(out)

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
