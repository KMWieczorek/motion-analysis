"""Distance and angle between two parts as coordinates (mates whose value can change during the motion), and motors that follow a result."""
import math
import numpy as np
from .core import Constraint, cross


class DistCoord:
    """|Pj - Pi| minus its value at the start (m)."""
    kind = "trans"; what = "distance"
    def __init__(self, i, si, j, sj): self.i, self.si, self.j, self.sj, self.k, self.x0 = i, si, j, sj, None, 0.0

    def _g(self, S):
        i, j = self.i, self.j; a, b = S.A[i] @ self.si, S.A[j] @ self.sj; d = S.r[j] + b - S.r[i] - a; L = math.sqrt(d @ d)
        if L < 1e-7: raise RuntimeError("a distance mate has reached 0, where its force has no direction")
        return a, b, d / L, L, S.v[j] + cross(S.w[j], b) - S.v[i] - cross(S.w[i], a)

    def value(self, S): return self._g(S)[3] - self.x0
    def rate(self, S): _, _, n, _, v = self._g(S); return float(n @ v)
    def jac(self, S): a, b, n, _, _ = self._g(S); return [(self.i, np.r_[-n, -cross(a, n)]), (self.j, np.r_[n, cross(b, n)])]

    def quad(self, S):
        a, b, n, L, v = self._g(S); wi, wj = S.w[self.i], S.w[self.j]
        return float(n @ (cross(wj, cross(wj, b)) - cross(wi, cross(wi, a))) + (v @ v - (n @ v)**2) / L)


class AngleCoord:
    """Angle (0 to 180 deg) between a direction a of body i and b of body j, minus its value at the start (rad)."""
    kind = "trans"; what = "angle"
    def __init__(self, i, a, j, b): self.i, self.a, self.j, self.b, self.k, self.x0 = i, np.asarray(a, float), j, np.asarray(b, float), None, 0.0

    def _g(self, S):
        a, b = S.A[self.i] @ self.a, S.A[self.j] @ self.b; n = cross(a, b); s = math.sqrt(n @ n)
        if s < 1e-3: raise RuntimeError("an angle mate has reached 0 or 180 degrees, where the axis of its moment is undefined. Use a hinge with a motor for larger angles")
        return a, b, n / s, s, a @ b

    def value(self, S): *_, s, c = self._g(S); return math.atan2(s, c) - self.x0
    def rate(self, S): return float(self._g(S)[2] @ (S.w[self.j] - S.w[self.i]))
    def jac(self, S): u = self._g(S)[2]; z = np.zeros(3); return [(self.i, np.r_[z, -u]), (self.j, np.r_[z, u])]

    def quad(self, S):
        a, b, u, s, c = self._g(S); wi, wj = S.w[self.i], S.w[self.j]; x = float(u @ (wj - wi))
        dd = cross(wi, cross(wi, a)) @ b + 2 * cross(wi, a) @ cross(wj, b) + a @ cross(wj, cross(wj, b))       # second derivative of a . b = cos
        return float(-(dd + c * x * x) / s)


class Follower(Constraint):
    """Motor whose value depends on results. It drives its own coordinate x only and does not push on what it measures, like a real servo:
    order 0: x'' = (E - x) / T^2 - 2 x' / T; order 1: x'' = (E - x') / T; order 2: x'' = E. T is the time constant of the drive."""
    rows = 1; T = 1e-3

    def __init__(self, x, f, order): self.x, self.f, self.order, self.i, self.j, self.e0 = x, f, order, x.i, x.j, 0.0 if order else None
    def start(self, S, t=0.0):                                                                 # a displacement starts from the pose drawn
        if self.order == 0: self.e0 = self.f.at(0.0, S)
    def phi(self, S, t): return np.zeros(1)
    def blocks(self, S, t): return [(k, b[None]) for k, b in self.x.jac(S)]
    def vel_rhs(self, S, t): return np.array([self.x.rate(S)])

    def acc_rhs(self, S, t):
        E, T = self.f.at(t, S), self.T
        a = E if self.order == 2 else (E - self.x.rate(S)) / T if self.order else (E - (E if self.e0 is None else self.e0) - self.x.value(S)) / T**2 - 2 * self.x.rate(S) / T
        return np.array([a - self.x.quad(S)])
