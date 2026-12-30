"""Accelerations and reaction loads in expressions. They depend on the forces and motors that use them at the same moment, so they are unknowns of the
equations of motion: the values given to the expressions must equal the values that come out. Newton's method finds them; one pass is enough as long
as the expressions are linear in them, because loads and accelerations are linear in the forces.
"""
from __future__ import annotations

import math

import numpy as np

from .core import Frame, Result

LOADS = ("force", "fx", "fy", "fz", "moment", "mx", "my", "mz")            # of a joint on part B, world axes, moment about the joint point


class Loop:
    def __init__(self, model): self.M, self.names, self.get, self.z, self.J, self.start = model, [], [], np.zeros(0), None, []

    def add(self, name, get):
        """get(result with one frame) -> number. Returns the function of the state that expressions read."""
        if name not in self.names: self.names.append(name); self.get.append(get); self.z = np.zeros(len(self.names)); self.J = None
        k = self.names.index(name)
        def read(S): z = getattr(S, "given", None); return float((self.z if z is None else z)[k])
        return read

    def solve(self, S, t, run):
        """run() solves the equations with the values S.given and returns (Frame, anything)."""
        n = len(self.z)
        def out(z): S.given = z; fr, x = run(); R = Result(self.M, [fr]); return np.array([float(g(R)) for g in self.get]), x
        z = self.z.copy(); y, x = out(z); r = y - z; J = self.J; fresh = False
        for _ in range(40):
            err = np.abs(r).max(); top = np.abs(np.r_[y, z]).max()
            if err <= 1e-10 * (1 + top): break
            if J is None:
                J = np.empty((n, n)); fresh = True
                for k in range(n): d = 1e-3 * (1 + abs(z[k])); q = z.copy(); q[k] += d; J[:, k] = (out(q)[0] - y) / d
            A = np.eye(n) - J
            if np.linalg.svd(A, compute_uv=False)[-1] < 1e-8 * (1 + np.abs(J).max()): self._fail(t)
            dz = np.linalg.solve(A, r); better = False
            for s in (1.0, 0.5, 0.2, 0.05):
                q = z + s * dz; y2, x2 = out(q); e = np.abs(y2 - q).max()
                if e < 0.5 * err or (fresh and e < err): z, y, x, r, better = q, y2, x2, y2 - q, True; break
            if not better:
                if fresh:
                    if err <= 1e-7 * (1 + top): break                      # round-off
                    self._fail(t)
                J = None; continue
            fresh = False
        else: self._fail(t)
        if S.given is not z: y, x = out(z)                                 # the last solution belongs to the accepted values
        self.z, self.J = z, J
        for f in self.start: f(S, t)
        if self.start: self.start = []; return self.solve(S, t, run)
        return x

    def _fail(self, t):
        raise RuntimeError(f"no clear solution at t = {t:.4g} s for the expressions that use {', '.join('{' + n + '}' for n in self.names)}: the value depends on itself. "
                           "Reduce the factor in front of the result, or smooth jumps (IF, SIGN) with STEP.")


def meter(M, joint_map, kind, names, q, bodies, lin):
    """Function of a one-frame Result for an acceleration or a load (mm, deg, N, N m)."""
    deg = 180 / math.pi
    if kind == "part":
        i = bodies[0]; c = "xyz".index(q[-1]); return (lambda R: deg * R.frames[0].alpha[i][c]) if q.startswith("al") else (lambda R: 1e3 * R.frames[0].a[i][c])
    jt = joint_map[names[0]]
    if q in LOADS:
        k = 0 if q[0] == "f" else 1
        if len(q) > 2: return lambda R: np.linalg.norm(R.joint_reaction(jt)[k][0])
        c = "xyz".index(q[1]); return lambda R: R.joint_reaction(jt)[k][0][c]
    if q in ("motor", "power"):
        def effort(R):
            if jt.driver is None: raise ValueError(f"'{{{names[0]}.{q}}}': this joint has no motor")
            return R.driver_effort(jt)[0]
        return effort if q == "motor" else (lambda R: effort(R) * R.joint_motion(jt)[1][0])
    x = jt.coord or (M.trans_coord(jt) if lin else M.rot_coord(jt)); u = 1e3 if lin else deg
    def acc(R):
        f = R.frames[0]; return u * (sum(b[:3] @ f.a[k] + b[3:] @ f.alpha[k] for k, b in x.jac(f.S)) + x.quad(f.S))
    return acc
