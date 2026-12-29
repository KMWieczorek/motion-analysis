"""Coulomb friction in joints, from the joint's own reaction load (SolidWorks: "Friction" on the Analysis tab of a mate; one dynamic coefficient).

The help names the joint types and says that dimensions matter, but gives no formulas. The formulas here are own choices from statics:
- revolute, cylindrical: the pin is carried at both ends of the bearing length, centred on the joint point. End loads
  |F/2 +- (axis x M)/length|, their sum is the normal load at the pin radius. Revolute adds the axial load at the thrust radius.
- prismatic: the same with the guide length; a moment about the slide axis is carried by a pair of forces one guide width apart.
- universal: both pins of the cross carry the force of the joint, half at each end of the pin length, and the torque between the shafts as a pair of forces.
- spherical: normal load = |F| at the ball radius. planar: normal load = |F along the normal|; turning on the spot acts at 2/3 of the face radius.

Between runs with and without rigid contact the treatment of standstill differs: with rigid contact joints truly stick (rigid.py). Otherwise
friction rises smoothly from 0 to its full value at the surface speed V_STICK, so a held joint creeps slower than that speed.
"""
from __future__ import annotations

import math

import numpy as np

from .core import cross, skew

V_STICK = 1e-4          # m/s; the help's static transition velocity for contact friction
FIELDS = {"revolute": ("radius", "length", "thrust_radius"), "cylindrical": ("radius", "length"), "prismatic": ("length", "width"), "spherical": ("radius",), "planar": ("radius",), "universal": ("radius", "length")}


def rise(x):
    """0 to 1 for x = 0 to 1, with a slope at 0 so that a small speed already gives resistance."""
    return 1.0 if x >= 1 else x * (1.5 - 0.5 * x * x)


class JointFriction:
    def __init__(self, joint, params):
        if joint.kind not in FIELDS: raise ValueError(f"joint '{joint.name}': friction is not available for {joint.kind} joints")
        self.jt, self.mu = joint, float(params.get("mu", 0.0)); self.p = {k: float(params.get(k, 0.0)) for k in FIELDS[joint.kind]}
        if joint.kind == "revolute" and "thrust_radius" not in params: self.p["thrust_radius"] = self.p["radius"]
        if self.mu < 0: raise ValueError(f"joint '{joint.name}': the friction coefficient cannot be negative")
        for k, v in self.p.items():
            if v < 0 or (v == 0 and k != "thrust_radius" and joint.kind != "planar"): raise ValueError(f"joint '{joint.name}': friction needs a {k.replace('_', ' ')} above 0")

    def frame(self, S):
        jt = self.jt; A = S.A[jt.i]
        if jt.kind == "universal":                        # the two pins of the cross and the direction at right angles to both
            c = next(c for c in jt.constraints if hasattr(c, "b")); a, b = A @ c.a, S.A[jt.j] @ c.b; return S.r[jt.j] + S.A[jt.j] @ jt.s_j, np.array([a, b, cross(a, b)])
        return S.r[jt.j] + S.A[jt.j] @ jt.s_j, np.array([A @ jt.f_i, A @ jt.g_i, A @ jt.axis_i]) if jt.axis_i is not None else np.eye(3)

    def slip(self, P, E):
        """Per group: matrix (k x 6) from (velocity of j against i at P, angular velocity of j against i) to surface sliding speeds in m/s."""
        k = self.jt.kind; z = np.zeros(3); h = E[2]
        if k == "universal": return [np.r_[z, self.p["radius"] * E[n]][None] for n in (0, 1)]
        if k == "revolute": return [np.r_[z, self.p["radius"] * h][None]]
        if k == "cylindrical": return [np.array([np.r_[z, self.p["radius"] * h], np.r_[h, z]])]
        if k == "prismatic": return [np.r_[h, z][None]]
        if k == "spherical": return [np.hstack([np.zeros((3, 3)), self.p["radius"] * np.eye(3)])]
        return [np.hstack([E[:2], np.zeros((2, 3))]), np.r_[z, 2 / 3 * self.p["radius"] * h][None]]

    def normal(self, F, M):
        """Normal load of each group from the joint load on j (force, moment about P) in joint axes."""
        k, p = self.jt.kind, self.p
        if k == "spherical": return [math.sqrt(F @ F)]
        if k == "planar": return [abs(F[2])] * 2
        if k == "universal":                              # pin n carries half the load at each end, plus the pair of forces of the torque about axis 3
            e = M[2] / p["length"]; return [math.hypot(F[2] / 2, F[q] / 2 + s * e) + math.hypot(F[2] / 2, F[q] / 2 - s * e) for q, s in ((1, 1.0), (0, -1.0))]
        cx, cy = -M[1] / p["length"], M[0] / p["length"]; N = math.hypot(F[0] / 2 + cx, F[1] / 2 + cy) + math.hypot(F[0] / 2 - cx, F[1] / 2 - cy)
        if k == "revolute": N += abs(F[2]) * p["thrust_radius"] / p["radius"]
        if k == "prismatic": N += 2 * abs(M[2]) / p["width"]
        return [N]


class System:
    """All friction joints of a model at one state: sliding rows and the joint loads as linear functions of the multipliers."""

    def __init__(self, M, S, t, G):
        self.items = []; self.J = []; nd = M.nd
        for jf in M.friction:
            jt = jf.jt
            if jf.mu == 0 or any(id(c) in M.off for c in jt.constraints): continue
            P, E = jf.frame(S); B = np.zeros((6, nd))
            for b, s in ((jt.j, 1.0), (jt.i, -1.0)):
                if b in M.col: c = M.col[b]; B[:3, c:c + 3] = s * np.eye(3); B[:3, c + 3:c + 6] = -s * skew(P - S.r[b]); B[3:, c + 3:c + 6] = s * np.eye(3)
            H = np.zeros((6, M.m)); x0 = np.zeros(6)                                  # load on j about P, joint axes = x0 + H lam
            rows = [r0 + k for c in jt.constraints for r0 in (M.row_at.get(id(c)),) if r0 is not None for k in range(c.rows)]
            b, s = (jt.j, 1.0) if jt.j in M.col else (jt.i, -1.0); c = M.col[b]; X = skew(S.r[b] - P)
            if rows: g = -s * G[rows, c:c + 6].T; H[:3, rows] = E @ g[:3]; H[3:, rows] = E @ (g[3:] + X @ g[:3])
            if jt.flex:
                F, T = np.zeros((2, len(M.bodies), 3)); jt.flex.apply(S, t, F, T, M); x0[:3] = E @ (s * F[b]); x0[3:] = E @ (s * (T[b] + X @ F[b]))
            W = jf.slip(P, E); self.items.append((jf, P, W, H, x0, len(self.J))); self.J += [w @ B for w in W]
        self.n = len(self.J)

    def bounds(self, lam):
        """Largest friction force of every group for these multipliers."""
        out = np.zeros(self.n)
        for jf, P, W, H, x0, o in self.items: x = x0 + H @ lam; out[o:o + len(W)] = [jf.mu * N for N in jf.normal(x[:3], x[3:])]
        return out

    def loads(self, f):
        """{joint name: (P, force on j, moment on j about P)}, world axes, from the friction forces of the groups."""
        out = {}
        for jf, P, W, H, x0, o in self.items: y = sum(w.T @ f[o + k] for k, w in enumerate(W)); out[jf.jt.name] = (P, y[:3], y[3:])
        return out

    def directions(self, u):
        """Friction force per unit of its largest value, against the sliding speeds."""
        out = []
        for J in self.J: s = J @ u; v = math.sqrt(s @ s); out.append(-rise(v / V_STICK) / v * s if v > 0 else 0 * s)
        return out


def fixed_point(fs, lam0, D):
    """Friction limits b with b = bounds(lam0 + D b): the friction changes the joint loads that cause it."""
    b = fs.bounds(lam0); x = b
    for n in range(500):
        y = fs.bounds(lam0 + D @ b); d = np.abs(y - b).max()
        if d <= 1e-12 * (1 + np.abs(y).max()): return y
        if n > 60: y = 0.5 * (y + b)                                                # damped when plain steps swing back and forth
        if not np.isfinite(d) or d > 1e15: break
        b = y
    names = ", ".join(sorted({jf.jt.name for jf, *_ in fs.items}))
    raise RuntimeError(f"joint friction locks the mechanism ({names}): with these coefficients and dimensions the friction grows without limit with the load. Reduce the coefficient, or make the bearing or guide longer.")
