"""Penalty contact between closed triangle meshes. Parts may be non-convex.

Geometry: the overlap volume of the two meshes is computed exactly at every solver step with the Manifold library
(https://github.com/elalish/manifold, Apache 2.0). Each separate overlap region gives one contact:
    normal  = area vector of part i's surface inside part j (exact for polyhedra, changes smoothly with motion)
    g       = overlap volume / overlap area = mean penetration (equals the depth for flat contact)
    point   = centroid of the overlap volume
Two other methods were tried and rejected: convex decomposition (CoACD, 12 pieces) filled the bottom of a 100 mm bowl by
5.5 mm; nearest-surface distance at sample points gave wrong, jumping normals next to convex edges.

Normal force (SolidWorks impact law as documented, HIDD_DVE_SIM_3DCONTACT), never pulling:
    Fn = k g^e + STEP(g, 0, 0, dmax, cmax) * dg/dt
The help does not document how g is measured over a contact area; the mean penetration is an assumption.

Friction: Coulomb with the documented 4 parameters (static / dynamic coefficient and the speeds at which they are
reached, c_friction_overview_motion). The curve shape is not documented; ADAMS-style smooth steps are used (assumption).
Normal damping is spread over the patch, so rocking is damped too. Spin about the contact normal is resisted by mu Fn (2/3) sqrt(A / pi), the torque of a uniformly loaded disc of the same area.

Limits: curved faces are as exact as their tessellation. Time steps are limited so that a part cannot jump over another one.
"""
from __future__ import annotations

import math

import numpy as np

from .core import Force, cross


def smooth_step(x, x0, h0, x1, h1):
    if x <= x0: return h0
    if x >= x1: return h1
    u = (x - x0) / (x1 - x0)
    return h0 + (h1 - h0) * u * u * (3 - 2 * u)


def joined(verts, faces):
    """Mesh with equal corners joined and without triangles that have two equal corners (OpenCascade makes them at the pole of a ball and the tip of a cone)."""
    import trimesh
    m = trimesh.Trimesh(np.asarray(verts, float), np.asarray(faces, int), process=True); f = m.faces; ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    if not ok.all(): m.update_faces(ok); m.remove_unreferenced_vertices()
    return m


class CollisionShape:
    """Closed mesh in the body frame (origin at the centre of mass)."""

    def __init__(self, verts, faces, name="part"):
        import manifold3d
        m = joined(verts, faces)
        bad = f"the surface mesh of '{name}' is not closed, so contact cannot be calculated for it"
        if not m.is_watertight: raise ValueError(bad)
        if m.volume < 0: m.invert()
        self.name, self.verts, self.faces = name, np.array(m.vertices, float), np.array(m.faces, np.int64)
        self.centre = m.bounds.mean(axis=0); self.half = m.extents / 2
        self.solid = manifold3d.Manifold(manifold3d.Mesh64(np.array(m.vertices, np.float64), np.array(m.faces, np.uint64))).as_original()
        if self.solid.status() != manifold3d.Error.NoError or self.solid.is_empty(): raise ValueError(bad)
        self.id = self.solid.original_id()
        self.thickness = 2 * self.solid.volume() / self.solid.surface_area()      # typical wall thickness
        self.radius = float(np.linalg.norm(m.vertices, axis=1).max())


_seen = {}


def overlap(a: CollisionShape, ra, Aa, b: CollisionShape, rb, Ab):
    """Overlap regions of a and b: list of (volume, area, area vector pushing a out of b, centroid,
    second moment matrix of the patch about the centroid divided by its area), world axes."""
    key = (a.id, b.id, ra.tobytes(), Aa.tobytes(), rb.tobytes(), Ab.tobytes())     # same pose again (other speeds): same overlap
    if key not in _seen:
        while len(_seen) > 200: _seen.pop(next(iter(_seen)))
        _seen[key] = _overlap(a, ra, Aa, b, rb, Ab)
    return _seen[key]


def _overlap(a, ra, Aa, b, rb, Ab):
    d = rb + Ab @ b.centre - ra - Aa @ a.centre                 # cheap test: world bounding boxes
    if np.any(np.abs(d) > np.abs(Aa) @ a.half + np.abs(Ab) @ b.half): return []
    R, r = Aa.T @ Ab, Aa.T @ (rb - ra)                          # work in a's frame, so a is never transformed
    out = []
    both = a.solid ^ b.solid.transform(np.column_stack([R, r]))
    if both.is_empty(): return out
    for reg in both.decompose():
        me = reg.to_mesh64()
        v = np.asarray(me.vert_properties)[:, :3]; f = np.asarray(me.tri_verts).astype(np.int64)
        ids = np.repeat(np.asarray(me.run_original_id), np.diff(np.asarray(me.run_index).astype(np.int64)) // 3)
        o = v.mean(axis=0); p0, p1, p2 = (v[f[:, k]] - o for k in range(3))
        cr = 0.5 * np.cross(p1 - p0, p2 - p0); ar = np.linalg.norm(cr, axis=1)
        dv = np.einsum("ij,ij->i", p0, cr) / 3; vol = dv.sum()
        area = 0.5 * ar.sum()                                   # mean of the two sides
        if vol <= 0 or area <= 0: continue
        cen = o + (dv[:, None] * (p0 + p1 + p2)).sum(axis=0) / (4 * vol)
        cen = np.clip(cen, v.min(axis=0), v.max(axis=0))        # guards round-off in extremely thin slivers
        q = np.stack([p0, p1, p2], axis=1) + (o - cen); sq = q.sum(axis=1)
        J = (np.einsum("i,ikx,iky->xy", ar, q, q) + np.einsum("i,ix,iy->xy", ar, sq, sq)) / (12 * ar.sum())
        out.append((vol, area, Aa @ -cr[ids == a.id].sum(axis=0), ra + Aa @ cen, Aa @ J @ Aa.T))
    return out


def _ends(l):
    """Without the points that lie between two others: whether one is found there depends on the triangles and must not matter."""
    if len(l) < 3: return l
    P = np.array([g[0] for g in l]); out = []
    for k, p in enumerate(P):
        D = np.delete(P, k, axis=0) - p; L = np.sqrt((D * D).sum(axis=1)); U = D / L[:, None]
        if (U @ U.T).min() > -1 + 1e-9: out.append(l[k])
    return out


def exact_points(a, ra, Aa, b, rb, Ab, count):
    """The same as overlap() on the true surfaces: (list of (share, depth, normal pushing a away, point), regions as from overlap()). Regions are used where
    two plane faces lie on each other: there they are exact, and the points on a round rim would jump about. Elsewhere points of one patch with
    the same normal share its force in proportion to their depth, line by line: the sum does not depend on their number, and a point that leaves takes no force with it.
    Only regions where no true contact point was found."""
    from .precise import refine
    from .rigid import MARGIN, _pick, find
    key = ("exact", a.id, b.id, ra.tobytes(), Aa.tobytes(), rb.tobytes(), Ab.tobytes())
    if key in _seen: return _seen[key]
    while len(_seen) > 200: _seen.pop(next(iter(_seen)))
    grow = MARGIN + 1.2 * (a.exact.off + b.exact.off) + 1e-6; raw = find(a, ra, Aa, b, rb, Ab, 0, 1, None, grow, True); out = []; used = []; found = not raw; flat = []; area = []
    for q in sorted({P.reg for P in raw}):
        S = [P for P in raw if P.reg == q]; dirs = []
        for P in S:                                                         # patches between two plane faces first: they need no search for points
            if any(P.n @ m > 0.9999 for m in dirs): continue
            dirs.append(P.n); p = min((x for x in S if x.n @ P.n > 0.9999), key=lambda x: x.gap).p
            if any(P.n @ m > 0.9996 for m in flat) or not a.exact.flat(Aa.T @ (p - ra) * 1e3 + a.exact.com, Aa.T @ P.n) or not b.exact.flat(Ab.T @ (p - rb) * 1e3 + b.exact.com, -Ab.T @ P.n): continue
            reg = [r for r in overlap(a, ra, Aa, b, rb, Ab) if -(r[2] @ P.n) > 0.9996 * np.linalg.norm(r[2])]
            if reg: flat.append(P.n); area += reg; found = True
        S = [(P.p, P.n, P.gap) for P in S if not any(P.n @ m > 0.9996 for m in flat)]
        if not S: continue
        got, _ = refine(a.exact, ra, Aa, b.exact, rb, Ab, S, grow); found = found or bool(got)
        got = [g for g in got if g[2] < 0 and not any(g[1] @ m > 0.9996 for m in flat) and not any((g[0] - u[0]) @ (g[0] - u[0]) < 1e-14 and g[1] @ u[1] > 0.999999 for u in used)]; used += got
        while got:
            same = [g for g in got if g[1] @ got[0][1] > 0.9999]; got = [g for g in got if g[1] @ got[0][1] <= 0.9999]; lines = []
            while same:                                                     # exactly the same normal: points of one line or plane
                l = [g for g in same if g[1] @ same[0][1] > 1 - 1e-8]; same = [g for g in same if g[1] @ same[0][1] <= 1 - 1e-8]; l = _ends(l); d = np.array([-g[2] for g in l])
                if len(l) > 4: k = _pick(np.array([g[0] for g in l]), d, l[0][1], 2 * d.max()); l, d = [l[m] for m in k], d[k]
                lines.append((l, d))
            top = sum(d.max() for _, d in lines); out += [(d.max() / top * x / d.sum(), x, -g[1], g[0]) for l, d in lines for g, x in zip(l, d)]
    count[0] += bool(raw)
    if not found: count[1] += 1
    _seen[key] = (out, area) if found else ([], overlap(a, ra, Aa, b, rb, Ab)); return _seen[key]


class ContactForce(Force):
    """shapes: body index -> CollisionShape. pairs: (i, j) body indices tested against each other."""

    def __init__(self, shapes, pairs, k=1e6, exp=1.5, cmax=50.0, dmax=1e-4, mu_s=0.3, mu_d=0.25, v_s=1e-4, v_d=1e-2):
        if min(k, exp, dmax, v_s) <= 0 or v_d <= v_s or min(cmax, mu_s, mu_d) < 0:
            raise ValueError("contact needs k, exponent, dmax and v_s above 0, v_d above v_s, and no negative values")
        self.shapes, self.pairs = shapes, pairs
        self.k, self.e, self.cmax, self.dmax = k, exp, cmax, dmax
        self.mu_s, self.mu_d, self.v_s, self.v_d = mu_s, mu_d, v_s, v_d
        self.last = {}                      # (i, j) -> force on body i
        self.count = [0, 0]                 # precise contact: overlaps looked at, and those without a true contact point

    def mu(self, s):
        if s <= self.v_s: return smooth_step(s, 0.0, 0.0, self.v_s, self.mu_s)
        return smooth_step(s, self.v_s, self.mu_s, self.v_d, self.mu_d)

    def apply(self, S, t, F, T, model):
        self.last = {}; self.where = {}; self.tang = {}
        for i, j in self.pairs:
            tot = np.zeros(3); fr = np.zeros(3); mom = np.zeros(3); wp = np.zeros(3); wt = 0.0
            x = (self.shapes[i], S.r[i], S.A[i], self.shapes[j], S.r[j], S.A[j]); points, regions = exact_points(*x, self.count) if getattr(x[0], "exact", None) and getattr(x[3], "exact", None) else ((), None)
            for share, g, n, p in points:
                vr = S.v[i] + cross(S.w[i], p - S.r[i]) - S.v[j] - cross(S.w[j], p - S.r[j]); vn = vr @ n; vt = vr - vn * n; s = math.sqrt(vt @ vt)
                Fn = share * max(self.k * g ** self.e - smooth_step(g, 0.0, 0.0, self.dmax, self.cmax) * vn, 0.0); f = Fn * n
                if s > 0: f = f - self.mu(s) * Fn * vt / s
                F[i] += f; T[i] += cross(p - S.r[i], f); F[j] -= f; T[j] -= cross(p - S.r[j], f); tot += f; fr += f - Fn * n; mom += cross(p, f); L = math.sqrt(f @ f); wp += L * p; wt += L
            for vol, area, av, p, J in overlap(*x) if regions is None else regions:
                L = np.linalg.norm(av)
                if L < 1e-9 * area: continue                    # balanced all round, no net push
                n = av / L; g = vol / area
                vr = S.v[i] + cross(S.w[i], p - S.r[i]) - S.v[j] - cross(S.w[j], p - S.r[j])
                vn = vr @ n                                     # > 0: separating
                c = smooth_step(g, 0.0, 0.0, self.dmax, self.cmax)
                Fn = max(self.k * g ** self.e - c * vn, 0.0) * L / area
                vt = vr - vn * n; s = np.linalg.norm(vt)
                f = Fn * n
                if s > 0: f = f - self.mu(s) * Fn * vt / s
                X = np.array([[0, n[2], -n[1]], [-n[2], 0, n[0]], [n[1], -n[0], 0]])     # X r = r x n
                wr = S.w[i] - S.w[j]
                rad = 2 / 3 * math.sqrt(area / math.pi); wn = wr @ n
                m = -math.copysign(self.mu(abs(wn) * rad) * Fn * rad, wn) * n
                if Fn > 0: m = m - c * min(1.0, Fn / (self.k * g ** self.e * L / area)) * (X @ J @ X.T @ wr)      # damping spread over the patch: stops rocking; fades out with the normal force, a contact cannot pull
                F[i] += f; T[i] += cross(p - S.r[i], f) + m
                F[j] -= f; T[j] -= cross(p - S.r[j], f) + m
                tot += f; fr += f - Fn * n; mom += cross(p, f) + m; L = np.linalg.norm(f); wp += L * p; wt += L
            self.last[(i, j)] = tot; self.tang[(i, j)] = fr
            if wt > 0: self.where[(i, j)] = (wp / wt, mom - cross(wp / wt, tot))        # point, moment on i about it

    def max_step(self, S, a, al):
        """Longest time step that cannot jump over a contact, from the gaps, speeds and accelerations of the pairs."""
        h = np.inf
        for i, j in self.pairs:
            A, B = self.shapes[i], self.shapes[j]
            d = np.abs(S.r[j] + S.A[j] @ B.centre - S.r[i] - S.A[i] @ A.centre)
            gap = max(0.0, np.max(d - np.abs(S.A[i]) @ A.half - np.abs(S.A[j]) @ B.half))
            D = gap + 0.5 * min(A.thickness, B.thickness)
            nm = np.linalg.norm
            v = nm(S.v[i] - S.v[j]) + nm(S.w[i]) * A.radius + nm(S.w[j]) * B.radius
            c = nm(a[i] - a[j]) + nm(al[i]) * A.radius + nm(al[j]) * B.radius
            h = min(h, 2 * D / (v + math.sqrt(v * v + 2 * c * D) + 1e-30))
        return h

    def snapshot(self):
        z = np.zeros(3)
        return {k: (v.copy(), *self.where.get(k, (z, z)), self.tang[k].copy()) for k, v in self.last.items()}
