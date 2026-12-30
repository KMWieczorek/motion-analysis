"""Rigid contact: no penetration, no contact stiffness.

At a contact the gap cannot become negative, the normal force only pushes, and it acts only while the gap is closed (Signorini);
friction is Coulomb: a point sticks until mu_s Fn is reached and slides against mu_d Fn. Time stepping after Moreau: every step
solves the end velocities, joint impulses and contact impulses together, so contact forces need no stiffness or damping value.

Impacts: a rigid impact takes no time. When parts meet faster than v_impact, the motion stops at the moment of touching, the
speeds jump (Newton's law with restitution e) and the impulse is stored in `impacts`. Impulses are never mixed into the forces.

Forces at an output time are the mean over one output interval centred on it, so m a = sum of forces holds exactly for the
reported (mean) acceleration. Contacts are found by overlapping part a, enlarged by MARGIN, with part b (Manifold library).
How several points of one contact share a load is not determined for rigid bodies; the solver returns the most even split.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import Frame, GearMesh, Result, cross, perpendicular_pair, quat_from_rotvec, quat_mul, quat_to_mat
from .friction import System, V_STICK, rise
from .scene import LIMITS

MARGIN = 2e-5           # m, search distance; contacts are held at zero gap, not at this distance
TOUCH = 2e-7            # m, gap error accepted without correction


@dataclass
class Point:
    i: int; j: int
    p: np.ndarray       # world
    n: np.ndarray       # unit normal, pushes j away from i
    gap: float
    law: dict
    stop: object = None  # (JointLimit, sign) for the stop of a joint; then there is no face, only a row on the speeds
    reg: int = 0         # which separate patch of the overlap it belongs to


class JointLimit:
    """Rigid stops of a joint. Angles are turned into lengths with the radius of gyration about the axis, so the impact speed means the same for both."""

    def __init__(self, M, jt, what, lo, hi, e):
        n = jt.name
        if what not in LIMITS.get(jt.kind, ()): raise ValueError(f"joint '{n}': a {jt.kind} joint has no {what} limit")
        if not 0 <= e <= 1: raise ValueError(f"joint '{n}': the bounce must be between 0 and 1")
        self.jt, self.what = jt, what; self.x = jt.coord or (M.rot_coord(jt) if what == "turn" else M.trans_coord(jt))
        self.lo, self.hi = -math.inf if lo is None else lo, math.inf if hi is None else hi
        if self.lo > 1e-9 or self.hi < -1e-9: raise ValueError(f"joint '{n}': the start position (0) is outside the limits")
        if self.lo >= self.hi: raise ValueError(f"joint '{n}': the lower limit must be below the upper one")
        self.law = dict(e=e, mu_s=0.0, mu_d=0.0, v_slide=1e-3, v_impact=0.01); self.ell = 1.0
        if what == "turn":
            b = M.bodies[jt.j] if not M.bodies[jt.j].fixed else M.bodies[jt.i]; o = M.bodies[jt.j]; h = M.bodies[jt.i].A @ jt.axis_i; d = np.cross(o.r + o.A @ jt.s_j - b.r, h)
            self.ell = math.sqrt(h @ b.A @ b.inertia @ b.A.T @ h / b.mass + d @ d)

    def points(self, M, S):
        x = self.x.value(S); out = []; jt = self.jt; driven = jt.driver is not None and id(jt.driver) not in M.off
        for s, g in ((1.0, x - self.lo), (-1.0, self.hi - x)):
            if g * self.ell > MARGIN: continue
            if driven:
                if g * self.ell < -1e-6: raise RuntimeError(f"the motor drives joint '{jt.name}' beyond its limit")
                continue
            out.append(Point(jt.i, jt.j, S.r[jt.j] + S.A[jt.j] @ jt.s_j, s * (S.A[jt.i] @ jt.axis_i if jt.axis_i is not None else self.x.geom(S)[4]), g * self.ell, self.law, (self, s)))
        return out


def inflate(shape, by=MARGIN):
    """The part's solid with every face moved outwards by `by`. Kept on the shape, one for each `by`: a part that touches several others needs several."""
    have = shape.__dict__.setdefault("inflated", {})
    if by not in have:
        import manifold3d
        import trimesh
        m = trimesh.Trimesh(shape.verts, shape.faces, process=False)
        d = np.zeros_like(shape.verts); inc = [[] for _ in d]
        for f, n in zip(m.faces, m.face_normals):
            for v in f: inc[v].append(n)
        for v, N in enumerate(inc):
            N = np.array(N); keep = []
            for n in N:
                if all(n @ k < 1 - 1e-9 for k in keep): keep.append(n)
            d[v] = np.linalg.lstsq(np.array(keep), np.ones(len(keep)), rcond=1e-4)[0]
            L = np.linalg.norm(d[v])
            if L > 5: d[v] *= 5 / L
        big = manifold3d.Manifold(manifold3d.Mesh64(shape.verts + by * d, shape.faces.astype(np.uint64))).as_original()
        if big.status() != manifold3d.Error.NoError or big.is_empty(): raise ValueError(f"could not prepare '{shape.name}' for rigid contact")
        have[by] = big
    return have[by]


def _pick(P, t, n, m=MARGIN):
    """Few points that hold the same load: the closest one and the outermost ones in the contact plane."""
    k = np.nonzero(t > 0.5 * min(m, t.max()))[0]
    if len(k) <= 4: return k
    f, g = perpendicular_pair(n); q = P[k] @ np.array([f, g]).T; q = q - q.mean(axis=0); out = [int(np.argmax(t[k]))]
    for a in np.arange(8) * math.pi / 4 + 0.1:
        out.append(int(np.argmax(q @ [math.cos(a), math.sin(a)])))
    return k[sorted(set(out))]


def _thickness(o, d, T):
    """Distance from the points o along d to the triangles T (n,3,3); 0 where nothing is hit."""
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; h = np.cross(d, e2); det = np.einsum("ij,ij->i", e1, h); ok = np.abs(det) > 1e-30
    if not ok.any(): return np.zeros(len(o))
    e1, e2, h, det, v0 = e1[ok], e2[ok], h[ok], det[ok], T[ok, 0]
    s = o[:, None] - v0[None]; u = np.einsum("abi,bi->ab", s, h) / det; q = np.cross(s, e1[None]); v = q @ d / det
    w = np.einsum("abi,bi->ab", q, e2) / det
    return np.where((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (w > 0), w, 0).max(axis=1)


def find(a, ra, Aa, b, rb, Ab, i, j, law, grow=MARGIN, seeds=False):
    """Contact points between shape a (body i) and shape b (body j) with a gap below grow; negative gap = penetration. seeds: more points, to start precise contact from."""
    d = rb + Ab @ b.centre - ra - Aa @ a.centre
    if np.any(np.abs(d) > np.abs(Aa) @ a.half + np.abs(Ab) @ b.half + 2 * grow): return []
    big = inflate(a, grow); both = big ^ b.solid.transform(np.column_stack([Aa.T @ Ab, Aa.T @ (rb - ra)]))
    if both.is_empty(): return []
    out = []; ida = big.original_id(); patch = 0
    def add(P, n, t, sel):
        for k in sel: out.append(Point(i, j, ra + Aa @ P[k], Aa @ n, grow - float(t[k]), law, None, patch))
    for reg in both.decompose():
        patch += 1
        me = reg.to_mesh64(); V = np.asarray(me.vert_properties)[:, :3]; f = np.asarray(me.tri_verts).astype(np.int64)
        isa = np.repeat(np.asarray(me.run_original_id), np.diff(np.asarray(me.run_index).astype(np.int64)) // 3) == ida
        o = V.mean(axis=0); X = V - o; T = X[f]; cr = 0.5 * np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ar = np.linalg.norm(cr, axis=1)
        av = cr[isa].sum(axis=0); L = np.linalg.norm(av); Sa, Sb = ar[isa].sum(), ar[~isa].sum()
        if min(Sa, Sb) <= 0: continue
        vol = abs(np.einsum("ij,ij->", T[:, 0], cr)) / 3
        wrapped = L < 0.97 * Sa and reg.hull().volume() > 1.3 * vol
        if not wrapped and L > 1e-12 * Sa:
            n = av / L; s = X @ n
            if L > (1 - 1e-5) * Sa: t = s.max() - s                                       # flat face of a, corners of b
            elif L > (1 - 1e-5) * Sb: t = s - s.min()                                     # flat face of b, corners of a
            else:                                                                         # edge on edge, or two curved faces
                c = (T.mean(axis=1) * ar[:, None]).sum(axis=0) / ar.sum(); add((c + o)[None], n, np.array([s.max() - s.min()]), [0])
                if seeds: add(V, n, s - s.min(), _pick(X, np.full(len(X), s.max() - s.min()), n, grow))
                continue
            add(V, n, t, _pick(X, t, n, grow)); continue
        rest = np.nonzero(isa & (ar > 0))[0]; N = cr / np.maximum(ar, 1e-300)[:, None]       # wrapped contact: one normal per face direction
        rest = rest[np.argsort(-ar[rest])]
        while len(rest):
            g = N[rest] @ N[rest[0]] > 0.996; grp = rest[g]; rest = rest[~g]
            if ar[grp].sum() < 0.02 * Sa: continue
            n = cr[grp].sum(axis=0); n /= np.linalg.norm(n); P = T[grp].reshape(-1, 3); P = P + 0.05 * (P.mean(axis=0) - P)
            t = _thickness(P, -n, T[~isa])
            if t.max() > 0: add(P + o - n * t[:, None], n, t, _pick(P, t, n, grow))
    return out


def find_precise(a, ra, Aa, b, rb, Ab, i, j, law, count):
    """find() on the true surfaces: the triangles are searched a little wider and every point found is moved to the true contact."""
    from .precise import refine
    grow = MARGIN + 1.2 * (a.exact.off + b.exact.off) + 1e-6; raw = find(a, ra, Aa, b, rb, Ab, i, j, law, grow, True)
    if not raw: return []
    got, lost = refine(a.exact, ra, Aa, b.exact, rb, Ab, [(P.p, P.n, P.gap) for P in raw], grow); out = []; count[0] += 1
    found = len(got); got = [g for g in got if g[2] < MARGIN]
    if not found:                                                                           # nothing precise here: the triangles
        got = [g for g in lost if g[2] < MARGIN]; count[1] += bool(got)
    while got:                                                                              # few points for every direction of the normal
        same = [g for g in got if g[1] @ got[0][1] > 0.9999]; got = [g for g in got if g[1] @ got[0][1] <= 0.9999]; k = range(len(same)) if len(same) <= 4 else _pick(np.array([g[0] for g in same]), np.array([MARGIN - g[2] for g in same]), same[0][1])
        out += [Point(i, j, same[m][0], same[m][1], same[m][2], law) for m in k]
    return out


def solve_contacts(W, q, b, mu, tol=1e-11):
    """Impulses r (normal, two tangential per contact) with v = W r + q: vn >= b, rn >= 0, one of them at its limit; friction in
    the disc mu rn against the sliding direction. Newton on the Alart-Curnier equations; projected Gauss-Seidel if that stalls."""
    m = len(b); d = np.maximum(np.einsum("ii->i", W).reshape(m, 3).mean(axis=1), 1e-300); W = W + np.diag(np.repeat(1e-9 * d.max() + 0 * d, 3))
    rho = np.repeat(1 / d, 3); q = q.copy(); q[::3] -= b; scale = max(np.abs(q).max(), 1e-9)
    def residual(r):
        x = r - rho * (W @ r + q); z = np.empty_like(r); z[::3] = np.maximum(x[::3], 0); lim = mu * z[::3]
        T = x.reshape(m, 3)[:, 1:]; s = np.linalg.norm(T, axis=1); k = np.where(s > lim, lim / np.maximum(s, 1e-300), 1.0)
        z.reshape(m, 3)[:, 1:] = T * k[:, None]
        return r - z, x, s, lim
    r = np.zeros(3 * m); F, x, s, lim = residual(r); err = np.abs(F / rho).max(); I = np.eye(3 * m)
    for _ in range(40):
        if err < tol * scale: return r
        B = I - rho[:, None] * W; Z = np.zeros_like(B)                                  # Z = d(projection)/dr
        for c in range(m):
            k = 3 * c
            if x[k] > 0: Z[k] = B[k]
            if s[c] <= lim[c]: Z[k + 1:k + 3] = B[k + 1:k + 3]
            elif s[c] > 0:
                e = x[k + 1:k + 3] / s[c]
                Z[k + 1:k + 3] = lim[c] / s[c] * (B[k + 1:k + 3] - np.outer(e, e @ B[k + 1:k + 3])) + mu[c] * np.outer(e, Z[k])
        try: dr = -np.linalg.solve(I - Z, F)
        except np.linalg.LinAlgError: break
        for a in (1.0, 0.5, 0.25, 0.1, 0.02):
            new = residual(r + a * dr); e2 = np.abs(new[0] / rho).max()
            if e2 < err: r = r + a * dr; F, x, s, lim = new; err = e2; break
        else: break
    for _ in range(3000):
        old = r.copy()
        for c in range(m):
            k = 3 * c; r[k] = max(0.0, r[k] - (W[k] @ r + q[k]) / W[k, k]); wt = max(W[k + 1, k + 1], W[k + 2, k + 2])
            t = r[k + 1:k + 3] - (W[k + 1:k + 3] @ r + q[k + 1:k + 3]) / wt; L = np.linalg.norm(t); lim_ = mu[c] * r[k]
            r[k + 1:k + 3] = t if L <= lim_ else t * lim_ / L
        if np.abs((r - old) / rho).max() < 1e-8 * scale: break
    return r


class RigidStepper:
    """laws: list of (pairs, law); law = dict(e, mu_s, mu_d, v_slide, v_impact)."""

    def __init__(self, model, shapes, laws, limits=()):
        self.M, self.shapes, self.laws, self.limits = model, shapes, laws, limits
        model._layout(); self.impacts = []; self.last = ([], np.zeros(0), None); self.fs = None; self.warm = {}; self.seen = [0, 0]; self.parts_of = []; C = model.compiled
        at = {id(c): (k, r) for k, (c, r) in enumerate(C.all)}                          # per joint: its rows of the compiled equations on body j, and the keys of the others
        for jt in model.joints:
            own = [(s, slice(at[id(c)][1], at[id(c)][1] + c.rows)) for c in jt.constraints if id(c) in at for s, bs in ((0, C.i), (1, C.j)) if bs[at[id(c)][0]] == jt.j]
            self.parts_of.append((jt, own, [id(c) for c in jt.constraints if id(c) not in at] + [jt.name]))
        self.damped = any(getattr(f, "c", 0) or getattr(f, "refs", False) for f in model.forces)

    # -- linear algebra in generalized velocities (6 per moving body)
    def setup(self, S, t):
        M = self.M; nd = M.nd; Mi = np.zeros((nd, nd)); F = np.zeros((len(M.bodies), 3)); T = np.zeros_like(F)
        self.ff = []
        for f in M.forces:
            Fk, Tk = np.zeros_like(F), np.zeros_like(F); f.apply(S, t, Fk, Tk, M); F += Fk; T += Tk; self.ff.append((Fk, Tk))
        fr = np.zeros(nd)
        for bi in M.dyn_idx:
            b = M.bodies[bi]; c = M.col[bi]; Iw = S.A[bi] @ b.inertia @ S.A[bi].T
            Mi[c:c + 3, c:c + 3] = np.eye(3) / b.mass; Mi[c + 3:c + 6, c + 3:c + 6] = np.linalg.inv(Iw)
            fr[c:c + 3] = F[bi]; fr[c + 3:c + 6] = T[bi] - cross(S.w[bi], Iw @ S.w[bi])
        phi, G, vel, _ = M._assemble(S, t, False, True); self.fs = System(M, S, t, G) if M.friction else None
        keep = M._independent_rows(G); self.Mi, self.fr, self.phi, self.G, self.vel, self.keep = Mi, fr, phi, G[keep], vel[keep], keep
        self.MG = Mi @ self.G.T; self.Ai = np.linalg.inv(self.G @ self.MG) if len(keep) else np.zeros((0, 0))

    def jac(self, pts, S):
        J = np.zeros((3 * len(pts), self.M.nd))
        for c, P in enumerate(pts):
            if P.stop:
                l, s = P.stop
                for b, row in l.x.jac(S):
                    if b in self.M.col: o = self.M.col[b]; J[3 * c, o:o + 6] += s * l.ell * row
                continue
            f, g = perpendicular_pair(P.n)
            for k, d in enumerate((P.n, f, g)):
                for b, s in ((P.j, 1.0), (P.i, -1.0)):
                    if b in self.M.col: o = self.M.col[b]; J[3 * c + k, o:o + 3] = s * d; J[3 * c + k, o + 3:o + 6] = s * cross(P.p - S.r[b], d)
        return J

    def solve(self, u_free, vel, J, b, mu):
        """End velocities, joint impulses (all rows, zero for dropped ones) and contact impulses."""
        ub = u_free - self.MG @ (self.Ai @ (self.G @ u_free - vel)); r = np.zeros(0)
        if len(b):
            MJ = self.Mi @ J.T; X = MJ - self.MG @ (self.Ai @ (self.G @ MJ))
            r = solve_contacts(J @ X, J @ ub, b, mu); ub = ub + X @ r; u_free = u_free + MJ @ r
        L = np.zeros(self.M.m); L[self.keep] = self.Ai @ (self.G @ u_free - vel)
        return ub, L, r

    def solve_joints(self, u_free, vel, J, b, mu, h):
        """solve() with friction in the joints: every sliding direction stands still unless that needs more than the friction limit.
        Block Gauss-Seidel over the joints around the contact solve; also returns the friction forces of the groups."""
        fs = self.fs; n = fs.n; key = tuple(x[0].jt.name for x in fs.items)
        MJ = [self.Mi @ A.T for A in fs.J]; X = [m - self.MG @ (self.Ai @ (self.G @ m)) for m in MJ]
        w = [np.linalg.norm(A @ x, 2) for A, x in zip(fs.J, X)]; free = [a > 1e-9 * np.linalg.norm(A @ m, 2) for a, A, m in zip(w, fs.J, MJ)]
        p = self.warm.get(key) or [np.zeros(len(A)) for A in fs.J]; tol = None
        for it in range(2000):
            un, L, r = self.solve(u_free + sum(m @ q for m, q in zip(MJ, p)), vel, J, b, mu); lim = fs.bounds(L / h) * h; u = un.copy(); err = 0.0
            for k in range(n):
                s = fs.J[k] @ u
                if free[k]: q = p[k] - s / w[k]; c = math.sqrt(q @ q); q = q if c <= lim[k] else q * (lim[k] / c)
                else: v = math.sqrt(s @ s); q = -lim[k] * rise(v / V_STICK) / v * s if v > 0 else 0 * s        # speed set by a motor
                d = q - p[k]; u = u + X[k] @ d; p[k] = q; dm = np.abs(d).max(); err = max(err, dm if dm * w[k] > 1e-11 or not free[k] else 0.0)      # below 1e-11 m/s: at rest
            top = max([np.abs(q).max() for q in p] + [0.0])
            if err <= 1e-10 * (top + 1e-9 * h) or err < 1e-13 * h: self.warm[key] = p; return un, L, r, [q / h for q in p]
            if not np.isfinite(top) or top > 1e12: break
        names = ", ".join(sorted(set(key)))
        raise RuntimeError(f"joint friction locks the mechanism or finds no steady solution ({names}). Reduce the coefficient, or make the bearing or guide longer.")

    # -- state helpers
    def vel_of(self, S): return np.concatenate([np.r_[S.v[b], S.w[b]] for b in self.M.dyn_idx])

    def set_vel(self, S, u):
        for b in self.M.dyn_idx: c = self.M.col[b]; S.v[b], S.w[b] = u[c:c + 3], u[c + 3:c + 6]

    def copy(self, S):
        n = type(S)(S.r.copy(), S.q.copy(), S.v.copy(), S.w.copy()); n.aux = S.aux.copy(); return n

    def drift(self, S, h):
        """Move the positions with the current speeds for h."""
        aux = np.array([S.aux[c.k] + h * c.rate(S) for c in self.M.coords])
        for b in self.M.dyn_idx:
            S.r[b] = S.r[b] + h * S.v[b]; S.q[b] = quat_mul(quat_from_rotvec(h * S.w[b]), S.q[b]); S.q[b] /= np.linalg.norm(S.q[b]); S.A[b] = quat_to_mat(S.q[b])
        S.aux = aux

    def contacts(self, S):
        out = []
        for pairs, law in self.laws:
            if "curves" in law: i, j = pairs[0]; out += [Point(i, j, p, n, g, law) for p, n, g in law["curves"].near(S) if g < MARGIN]; continue
            for i, j in pairs:
                a, b = self.shapes[i], self.shapes[j]; x = (a, S.r[i], S.A[i], b, S.r[j], S.A[j], i, j, law)
                out += find_precise(*x, self.seen) if getattr(a, "exact", None) and getattr(b, "exact", None) else find(*x)
        for l in self.limits: out += l.points(self.M, S)
        return out

    def correct(self, S, t, pts, J):
        """Remove joint drift and any remaining overlap by moving the parts, without changing their speeds."""
        phi, G, _, _ = self.M._assemble(S, t, False, False); k = self.keep
        n = [c for c, P in enumerate(pts) if P.gap < -TOUCH]
        if not n and np.abs(phi).max(initial=0) < 1e-10: return
        R = np.vstack([G[k]] + [J[3 * c][None] for c in n]); y = np.r_[-phi[k], [-pts[c].gap for c in n]]
        MR = self.Mi @ R.T; dx = MR @ np.linalg.lstsq(R @ MR, y, rcond=1e-9)[0]
        self.M._apply_dx(S, dx); S.aux = np.array([c.value(S) for c in self.M.coords])

    # -- one step of length h from (S, t); returns the time really advanced
    def step(self, S, t, h, rec):
        M = self.M; mid = self.copy(S); self.drift(mid, h / 2); pts = self.contacts(mid); u = self.vel_of(S)
        J = self.jac(pts, mid) if pts else np.zeros((0, M.nd)); v = (J @ u).reshape(-1, 3)
        hit = [c for c, P in enumerate(pts) if v[c, 0] < -P.law["v_impact"] and P.gap + h / 2 * v[c, 0] < 0]
        if hit:
            tau = min(h / 2 + pts[c].gap / -v[c, 0] for c in hit)
            if tau > 1e-3 * h and tau > 1e-9:                               # go to the moment of touching first
                h = min(tau, h); mid = self.copy(S); self.drift(mid, h / 2)
                pts = [P for c, P in enumerate(pts) if c not in hit]; J = self.jac(pts, mid) if pts else np.zeros((0, M.nd)); v = (J @ u).reshape(-1, 3)
            else: self.impact(S, t, pts, J, v, u); return 0.0
        mu = np.array([P.law["mu_s"] if np.hypot(*v[c, 1:]) < P.law["v_slide"] else P.law["mu_d"] for c, P in enumerate(pts)])
        b = np.array([-2 * max(P.gap, 0) / h for P in pts])
        def attempt():
            un = u
            for again in range(4):
                if again and self.damped: self.set_vel(mid, (u + un) / 2)
                self.setup(mid, t + h / 2); jl = {}
                if self.fs is not None and self.fs.n: un, L, r, f = self.solve_joints(u + h * self.Mi @ self.fr, self.vel, J, b, mu, h); jl = self.fs.loads(f)
                else: un, L, r = self.solve(u + h * self.Mi @ self.fr, self.vel, J, b, mu)
                turn = [c for c, k in zip(M.constraints, M.row0) if isinstance(c, GearMesh) and again < 3 and c.orient(L[k:k + 1])]
                if not turn and (again or not self.damped): break               # again: load on the other tooth flank, or dampers with the mean speeds of the step
            C = M.compiled; ml = [np.zeros((0, 6))] * 2; rest = {}                    # joint impulses on the bodies, about their centres of mass
            if C.all: _, Bi, Bj, _, _ = C.eval(mid, t + h / 2); x = L[:len(Bi), None]; ml = [-Bi * x, -Bj * x]
            for c, r0 in C.rest: rest[id(c)] = [(bi, -blk.T @ L[r0:r0 + c.rows]) for bi, blk in c.blocks(mid, t + h / 2)]
            for n, (P, f, mo) in jl.items():
                jt = next(j for j in M.joints if j.name == n); rest[n] = [(bi, s * h * np.r_[f, mo + cross(P - mid.r[bi], f)]) for bi, s in ((jt.j, 1.0), (jt.i, -1.0))]
            self.stop = {}
            for c, P in enumerate(pts):                                                     # stops load the joint itself
                if P.stop and r[3 * c] > 0:
                    l, s = P.stop; n = l.jt.name; x = s * l.ell * r[3 * c]; got = dict(rest.get(n, [])); self.stop[n, l.what] = x
                    for bi, row in l.x.jac(mid): got[bi] = got.get(bi, 0) + x * row
                    rest[n] = [(bi, got[bi]) for bi in (l.jt.j, l.jt.i)]
            self.on_bodies = (*ml, rest); self.on_joints = {}; self.dL = np.zeros((len(M.bodies), 3))
            for q in M.dyn_idx: c = M.col[q]; I = mid.A[q] @ M.bodies[q].inertia @ mid.A[q].T; self.dL[q] = I @ (un - u)[c + 3:c + 6] + h * cross(mid.w[q], I @ mid.w[q])      # change of angular momentum
            for jt, own, ids in self.parts_of:                                              # load on body j about the joint point, world and joint axes
                x = sum((ml[s][rows].sum(axis=0) for s, rows in own), np.zeros(6)) + sum((f for n in ids for bi, f in rest.get(n, []) if bi == jt.j), np.zeros(6)); A = mid.A[jt.i]
                y = x[3:] - cross(mid.A[jt.j] @ jt.s_j, x[:3]); E = np.array([A @ jt.f_i, A @ jt.g_i, A @ jt.axis_i]) if jt.axis_i is not None else np.eye(3)
                self.on_joints[jt.name] = np.concatenate([x[:3], y, E @ x[:3], E @ y])
            return un, L, r, jl
        def frame():
            x = attempt(); a = np.zeros((len(M.bodies), 3)); al = np.zeros_like(a)
            for q in M.dyn_idx: c = M.col[q]; a[q], al[q] = (x[0] - u)[c:c + 3] / h, (x[0] - u)[c + 3:c + 6] / h
            return Frame(t + h / 2, mid, a, al, x[1] / h, frozenset(M.off), {}, None, {n: y / h for n, y in self.on_joints.items()}), x
        un, L, r, jl = attempt() if M.loop is None else M.loop.solve(mid, t + h / 2, frame)
        mid0 = mid.r.copy(); S.r, S.q, S.A, S.aux = mid.r, mid.q, mid.A, mid.aux; self.set_vel(S, un); self.drift(S, h / 2)
        self.correct(S, t + h, pts, J)
        self.last = (pts, r, J); rec(h, (un - u), L, pts, r, mid0, jl)
        return h

    def impact(self, S, t, pts, J, v, u):
        self.setup(S, t); law = [P.law for P in pts]
        b = np.array([-l["e"] * v[c, 0] if v[c, 0] < -l["v_impact"] else 0.0 for c, l in enumerate(law)])
        un, L, r = self.solve(u, self.vel, J, b, np.array([l["mu_d"] for l in law])); self.set_vel(S, un)
        groups = {}
        for c, P in enumerate(pts):
            if P.stop: continue
            f, g = perpendicular_pair(P.n); I = r[3 * c] * P.n + r[3 * c + 1] * f + r[3 * c + 2] * g
            if np.linalg.norm(I) > 0: groups.setdefault((P.i, P.j), []).append((P.p, P.n, I, -v[c, 0]))
        jo = {}
        for jt in self.M.joints:
            tot = np.zeros(6)
            for c in jt.constraints:
                r0 = next((self.M.row0[k] for k, x in enumerate(self.M.constraints) if x is c), None)
                if r0 is not None:
                    for bi, blk in c.blocks(S, t):
                        if bi == jt.j: tot -= blk.T @ L[r0:r0 + c.rows]
            P = S.r[jt.j] + S.A[jt.j] @ jt.s_j; jo[jt.name] = (P, tot[:3], tot[3:] + cross(S.r[jt.j] - P, tot[:3]))
        for c, P in enumerate(pts):
            if P.stop and r[3 * c] > 0:
                l, s = P.stop; x = l.ell * r[3 * c] * P.n; turn = l.what == "turn"
                self.impacts.append(dict(t=float(t), i=P.i, j=P.j, point=P.p, normal=P.n, impulse=0 * x if turn else x, moment=x if turn else 0 * x, speed=float(-v[c, 0]), joints=jo, stop=l.jt.name))
        for (i, j), g in groups.items():
            I = sum(x[2] for x in g); w = np.array([np.linalg.norm(x[2]) for x in g]); p = sum(a * x[0] for a, x in zip(w, g)) / w.sum()
            self.impacts.append(dict(t=float(t), i=i, j=j, point=p, normal=g[int(np.argmax(w))][1], impulse=I,       # on j
                                     moment=sum(cross(x[0] - p, x[2]) for x in g), speed=float(max(x[3] for x in g)), joints=jo))


def simulate_rigid(model, shapes, laws, t_end, dt, h_max=2.5e-4, callback=None, events=None, limits=()):
    """Returns (Result, contacts, stepper). Frame.a, alpha, lam are means over the output interval centred on the frame.
    contacts[k][(i, j)] = (force on j, point, moment about that point, friction part of the force) for frame k. stepper.shared[k] = (joints, pairs) whose
    loads are not determined by rigid body mechanics."""
    st = RigidStepper(model, shapes, laws, limits); M = model; res = Result(M, []); y = M.pack(); S = M.unpack(y)
    res.initial_residual = float(np.max(np.abs(M._assemble(S, 0.0, False, False)[0]), initial=0.0))
    S = M.unpack(M.project(y, 0.0))
    for P in st.contacts(S):
        if P.gap < -1e-5 and not P.stop: raise ValueError(f"parts '{M.bodies[P.i].name}' and '{M.bodies[P.j].name}' already overlap by {-P.gap * 1e3:.3g} mm at the start. Rigid contact cannot start from an overlap.")
    nf = int(round(t_end / dt)) + 1; sub = max(1, math.ceil(dt / 2 / h_max)); h0 = dt / 2 / sub
    contacts = []; acc = None; st.shared = []; st.stops = []; names = {j.name: j for j in M.joints}
    def fresh(): return dict(T=0.0, du=np.zeros(M.nd), L=np.zeros(M.m), F={}, J={}, B=None, R={}, S={}, X=None, JM={}, dL=np.zeros((len(M.bodies), 3)))
    def rec(h, du, L, pts, r, R, jl):
        for n, (P, f, mo) in jl.items(): x = acc["J"].setdefault(n, [np.zeros(3), np.zeros(3)]); x[0] += h * f; x[1] += h * mo
        Bi, Bj, rest = st.on_bodies; acc["B"] = [Bi, Bj] if acc["B"] is None else [acc["B"][0] + Bi, acc["B"][1] + Bj]
        for key, l in rest.items(): old = acc["R"].get(key); acc["R"][key] = l if old is None else [(b, f + g) for (b, f), (_, g) in zip(old, l)]
        acc["dL"] += st.dL
        for key, x in st.on_joints.items(): acc["JM"][key] = acc["JM"].get(key, 0.0) + x
        for key, x in st.stop.items(): acc["S"][key] = acc["S"].get(key, 0.0) + x
        X = [(h * f, h * m) for f, m in st.ff]; acc["X"] = X if acc["X"] is None else [(a + f, b + m) for (a, b), (f, m) in zip(acc["X"], X)]
        acc["T"] += h; acc["du"] += du; acc["L"] += L
        for c, P in enumerate(pts):
            if r[3 * c] <= 0 or P.stop: continue
            f, g = perpendicular_pair(P.n); I = r[3 * c] * P.n + r[3 * c + 1] * f + r[3 * c + 2] * g
            a = acc["F"].setdefault((P.i, P.j), [np.zeros(3), np.zeros(3), np.zeros(3), 0.0, np.zeros(3), np.zeros(3), np.zeros(3)]); w = np.linalg.norm(I); a[5] += cross(R[P.i] - P.p, I); a[6] += cross(P.p - R[P.j], I)
            p = P.p - R[P.j if P.j in M.col else P.i]                         # relative to the moving part, so its travel does not smear the mean
            a[0] += I; a[1] += cross(p, I); a[2] += w * p; a[3] += w; a[4] += I - r[3 * c] * P.n
    def close(k, S):
        T = max(acc["T"], 1e-300); a = np.zeros((len(M.bodies), 3)); al = np.zeros_like(a)
        for b in M.dyn_idx: c = M.col[b]; a[b] = acc["du"][c:c + 3] / T; I = S.A[b] @ M.bodies[b].inertia @ S.A[b].T; al[b] = np.linalg.solve(I, acc["dL"][b] / T - cross(S.w[b], I @ S.w[b]))
            # so that the moment equation holds exactly for the reported speed and the mean loads
        mean = {key: [(b, f / T) for b, f in l] for key, l in acc["R"].items()}
        for (c, r0), i, j in zip(M.compiled.all, M.compiled.i, M.compiled.j):
            if acc["B"] is not None: mean[id(c)] = [(int(b), B[r0:r0 + c.rows].sum(axis=0) / T) for b, B in ((i, acc["B"][0]), (j, acc["B"][1]))]
        res.frames.append(Frame(k * dt, S, a, al, acc["L"] / T, off, {n: (S.r[j.j] + S.A[j.j] @ j.s_j, acc["J"][n][0] / T, acc["J"][n][1] / T) for n, j in names.items() if n in acc["J"]}, mean, {n: x / T for n, x in acc["JM"].items()}, [(f / T, m / T) for f, m in acc["X"]] if acc["X"] is not None else None)); st.stops.append({key: x / T for key, x in acc["S"].items()})
        contacts.append({q: (x[0] / T, S.r[q[1] if q[1] in M.col else q[0]] + x[2] / x[3], (x[1] - cross(x[2] / x[3], x[0])) / T, x[4] / T, x[5] / T, x[6] / T) for q, x in acc["F"].items() if x[3] > 0})
    ev = events; stop = False
    if ev is not None: S = M.unpack(M.project(M._repack(ev.begin(S)), 0.0)); stop = ev.stopped is not None
    acc = fresh(); t = 0.0; snap = st.copy(S); off = frozenset(M.off)
    for k in range(nf):                                                     # half interval before and after each frame
        halves = [1] if k == 0 else [0, 1]
        if k == nf - 1 and k > 0: halves = [0]
        for half in halves:
            end = k * dt + (dt / 2 if half else 0.0); n0 = 0
            while end - t > 1e-9 * dt:
                adv = st.step(S, t, min(h0, end - t, max(ev.next_time() - t, 1e-12) if ev is not None else h0), rec); t += adv;
                if ev is not None and adv > 0:                              # conditions are looked at after every step
                    ev.check(S, t)
                    if ev.next_time() <= t + 1e-12: S = M.unpack(M.project(M._repack(ev.fire(S, t)), t)); stop = ev.stopped is not None
                    if stop: break
                n0 = n0 + 1 if adv == 0 else 0
                if n0 > 50: 
                    near = sorted({f"{M.bodies[P.i].name} and {M.bodies[P.j].name}" for P in st.contacts(S) if P.gap < 1e-5})
                    raise RuntimeError(f"the parts jam at t = {t:.4f} s: rigid parts cannot move on without overlapping ({'; '.join(near)}). Check clearances and motors.")
            if stop: break
            t = end
            if half == 0 or k == 0:
                off = frozenset(M.off)
                snap = st.copy(S) if half == 0 else snap; pts, imp, J = st.last; ex = []
                for c, P in enumerate(pts):
                    x = imp[3 * c:3 * c + 3]
                    if x[0] <= 0: continue
                    stick = np.hypot(x[1], x[2]) < 0.999 * P.law["mu_s"] * x[0] and P.law["mu_s"] > 0
                    ex.append(((P.i, P.j, P.stop[0].jt.name) if P.stop else (P.i, P.j), J[3 * c:3 * c + 3] if stick else (x @ J[3 * c:3 * c + 3])[None]))
                st.shared.append(M.shared_load(snap, k * dt, ex))
        if stop and half == 0: break                                        # stopped before this output time
        if k == nf - 1 and k > 0 and not stop:                              # half an interval past the end, so that the last mean is centred too
            seen = len(st.impacts)
            try:
                for _ in range(20 * sub):
                    if t >= end + dt / 2 - 1e-9 * dt: break
                    t += st.step(S, t, min(h0, end + dt / 2 - t), rec)
            except Exception: pass                                          # the study ends here; what lies beyond may be impossible
            del st.impacts[seen:]
        close(k, snap); acc = fresh()
        if stop: break
        model.last_state = S
        if callback is not None and callback(k * dt, t_end): res.cancelled = True; break
    return res, contacts, st
