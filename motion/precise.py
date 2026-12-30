"""Precise contact: contact points on the true surfaces and edges of the CAD parts instead of on triangles.

The triangles only say where to look. From every point found there the true contact is solved for: two faces touch where their normals are opposite,
an edge touches a face where its distance to the face is smallest, two edges touch along their common normal. Distances, normals and curvatures come
from the OpenCascade surfaces and curves; a foot point counts only if it lies inside the trimmed face. Lengths here are in mm, as in OpenCascade.
"""
from __future__ import annotations

import math

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_OUT, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec

from .core import cross, perpendicular_pair

FLAT = 1e-6             # 1/mm, relative curvature below which a direction counts as straight (radius 1 km)
SMALL = 0.02            # rad, how far from smallest distance a point of an edge may be and still carry load (flat rim that starts to tilt)
KNOWN = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
ZERO, EYE = np.zeros((3, 3)), np.eye(3)
def _xyz(p): return np.array([p.X(), p.Y(), p.Z()])


class Face:
    """Signed distance (positive outside the part), outward normal and curvature matrix at a point near the face."""

    def __init__(self, face):
        import cadquery as cq
        f = cq.Face(face); self.ad = BRepAdaptor_Surface(face); self.kind = k = self.ad.GetType(); self.geo = BRep_Tool.Surface_s(face); self.sas = ShapeAnalysis_Surface(self.geo)
        self.trim = BRepTopAdaptor_FClass2d(face, 1e-6); self.sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0; self.shape = face; self.g = [gp_Pnt()] + [gp_Vec() for _ in range(5)]
        q = {GeomAbs_Plane: self.ad.Plane, GeomAbs_Cylinder: self.ad.Cylinder, GeomAbs_Sphere: self.ad.Sphere}.get(k)
        if q: q = q(); ax = q.Position(); self.c = _xyz(ax.Location()); self.z = _xyz(ax.Direction()); self.s = self.sign * (1.0 if ax.Direct() else -1.0); self.zz = EYE - np.outer(self.z, self.z); self.R = 0.0 if k == GeomAbs_Plane else q.Radius()
        v, t = f.tessellate(0.05, 0.2); v = np.array([p.toTuple() for p in v]).reshape(-1, 3); self.lo, self.hi = v.min(axis=0) - 0.3, v.max(axis=0) + 0.3; self.off = 0.0
        if k != GeomAbs_Plane:                                                              # how far the triangles really are from the face
            T = v[np.array(t)]; m = np.vstack([T.mean(axis=1), (T[:, 0] + T[:, 1]) / 2, (T[:, 1] + T[:, 2]) / 2, (T[:, 2] + T[:, 0]) / 2])
            self.off = max((abs(r[0]) for r in map(self.at, m[::max(1, len(m) // 2000)]) if r is not None), default=0.0)

    def _foot(self, x, uv):
        u, v = uv; g = self.g
        for _ in range(12):
            self.geo.D2(u, v, *g); S, a, b, aa, bb, ab = map(_xyz, g); d = x - S; x1, x2, x3 = a @ a - d @ aa, a @ b - d @ ab, b @ b - d @ bb; r1, r2 = a @ d, b @ d; det = x1 * x3 - x2 * x2
            if abs(det) < 1e-300: break
            du, dv = (x3 * r1 - x2 * r2) / det, (x1 * r2 - x2 * r1) / det
            if abs(du) * math.sqrt(a @ a) + abs(dv) * math.sqrt(b @ b) < 1e-10: break
            u, v = u + du, v + dv
        return u, v

    def uv(self, x):
        p = self.sas.ValueOfUV(gp_Pnt(*map(float, x)), 1e-7); return (p.X(), p.Y()) if self.kind in KNOWN else self._foot(x, (p.X(), p.Y()))

    def inside(self, x):
        """True if the point of the surface closest to x lies on the face."""
        return self.trim.Perform(gp_Pnt2d(*self.uv(x))) != TopAbs_OUT

    def at(self, x):
        k = self.kind
        if k == GeomAbs_Plane: n = self.s * self.z; return float(n @ (x - self.c)), n, ZERO
        if k == GeomAbs_Cylinder or k == GeomAbs_Sphere:
            d = x - self.c
            if k == GeomAbs_Cylinder: d = d - (d @ self.z) * self.z
            L = math.sqrt(d @ d)
            if L < 1e-9: return None
            e = d / L; s = self.s; P = (EYE if k == GeomAbs_Sphere else self.zz) - e[:, None] * e
            return s * (L - self.R), s * e, (s / L) * P
        self.geo.D2(*self.uv(x), *self.g); S, a, b, aa, bb, ab = map(_xyz, self.g); d = x - S; n = cross(a, b); L = math.sqrt(n @ n)
        if L < 1e-12 * (1 + a @ a + b @ b): return None                                     # tip of a cone
        n = n * (self.sign / L); s = float(n @ d); E = np.stack([a, b]); G = E @ E.T; B = np.array([[aa @ n, ab @ n], [ab @ n, bb @ n]])
        try: H = -E.T @ np.linalg.inv(G) @ B @ np.linalg.solve(G - s * B, E)
        except np.linalg.LinAlgError: return None
        return s, n, 0.5 * (H + H.T)


def _eigen(K):
    """Eigenvalues and vectors (columns) of a symmetric 2 x 2 matrix."""
    a, b, c = K[0, 0], K[0, 1], K[1, 1]; h = 0.5 * math.atan2(2 * b, a - c); u, v = math.cos(h), math.sin(h); m, q = 0.5 * (a + c), math.hypot(0.5 * (a - c), b)
    return np.array([m + q, m - q]), np.array([[u, -v], [v, u]])


class Edge:
    """An edge between two faces, with the directions that lead from it into the faces."""

    def __init__(self, edge, f1, f2):
        import cadquery as cq
        self.c = BRepAdaptor_Curve(edge); self.a, self.b = self.c.FirstParameter(), self.c.LastParameter(); self.f = (f1, f2); self.g = [gp_Pnt(), gp_Vec(), gp_Vec()]
        self.t = np.linspace(self.a, self.b, 49); self.p = np.array([self.at(t)[0] for t in self.t]); self.lo, self.hi = self.p.min(axis=0) - 0.3, self.p.max(axis=0) + 0.3; self.size = float(np.linalg.norm(self.hi - self.lo))
        self.closed = np.linalg.norm(self.p[0] - self.p[-1]) < 1e-6 and np.linalg.norm(self.at(self.a)[1] - self.at(self.b)[1]) < 1e-6 * (1 + np.linalg.norm(self.at(self.a)[1])); self.side = []
        for f in self.f:
            s = 0.0
            for e in (1e-2, 1e-3, 1e-1, 1e-4):
                for q in (0.5, 0.31, 0.77):
                    c, d, _ = self.at(self.a + q * (self.b - self.a)); r = f.at(c)
                    if r is None: continue
                    w = cross(r[1], d / np.linalg.norm(d)); hit = [f.inside(c + z * e * w) for z in (1, -1)]
                    if hit[0] != hit[1]: s = 1.0 if hit[0] else -1.0; break
                if s: break
            self.side.append(s)

    def at(self, t): self.c.D2(float(t), *self.g); return tuple(map(_xyz, self.g))

    def near(self, x):
        t = self.t[int(np.argmin(((self.p - x)**2).sum(axis=1)))]
        for _ in range(8):
            c, d, dd = self.at(t); h = d @ d - dd @ (x - c); dt = (x - c) @ d / (h if h > 0.1 * (d @ d) else d @ d); new = self.keep(t + dt)
            if abs(new - t) < 1e-12 * (1 + abs(t)): break
            t = new
        return t

    def keep(self, t):
        if self.closed: return self.a + (t - self.a) % (self.b - self.a)
        return min(max(t, self.a), self.b)

    def carries(self, t, n):
        """True if the part lies on the side of n here, so that this point of the edge can touch something whose outward normal is n."""
        c, d, _ = self.at(t); L = math.sqrt(d @ d)
        if L < 1e-12: return False
        r = [f.at(c) for f in self.f]
        if None in r or 0.0 in self.side: return False
        w = [cross(q[1], d / L) * s for q, s in zip(r, self.side)]
        return r[0][1] @ w[1] < -1e-3 and min(w[0] @ n, w[1] @ n) > -SMALL


class Tip:
    """Tip of a cone."""
    def __init__(self, p, around): self.p = p; d = around - p; self.d = d / np.linalg.norm(d, axis=1)[:, None]; self.lo, self.hi = p - 0.3, p + 0.3
    def carries(self, n): return (self.d @ n).min() > -SMALL


class Solid:
    """Faces, edges and tips of one part, in the axes of the part (mm). shapes: OpenCascade shapes at their place at t = 0, com: centre of mass (m)."""

    def __init__(self, shapes, com):
        self.com = np.asarray(com, float) * 1e3; self.faces, self.edges, self.tips = [], [], []
        for sh in shapes:
            F = [Face(f.wrapped) for f in sh.Faces()]; m = TopTools_IndexedDataMapOfShapeListOfShape(); TopExp.MapShapesAndAncestors_s(sh.wrapped, TopAbs_EDGE, TopAbs_FACE, m); self.faces += F
            for k in range(1, m.Extent() + 1):
                e = TopoDS.Edge_s(m.FindKey(k)); own = [next(f for f in F if f.shape.IsSame(x)) for x in m.FindFromIndex(k)]
                if BRep_Tool.Degenerated_s(e):
                    if own[0].kind == GeomAbs_Cone:
                        p = _xyz(own[0].ad.Cone().Apex()); v = np.array([q.toTuple() for q in __import__("cadquery").Face(own[0].shape).tessellate(0.05, 0.2)[0]]); self.tips.append(Tip(p, v[np.linalg.norm(v - p, axis=1) > 1e-6]))
                    continue
                if len(own) != 2 or own[0] is own[1]: continue                              # seam of a round face
                E = Edge(e, *own); q = [f.at(E.at(0.5 * (E.a + E.b))[0]) for f in own]
                if None not in q and q[0][1] @ q[1][1] > 0.9998: continue                   # faces that run into each other: no edge to touch
                self.edges.append(E)
        self.off = max((f.off for f in self.faces), default=0.0) * 1e-3                    # m, distance of the triangles from the true faces
        self.box = {k: (np.array([f.lo for f in l]).reshape(-1, 3), np.array([f.hi for f in l]).reshape(-1, 3)) for k, l in (("faces", self.faces), ("edges", self.edges), ("tips", self.tips))}

    def flat(self, x, n):
        """True if a plane face passes by x (mm) and looks along n, within SMALL."""
        for f in self.near("faces", x):
            if f.kind == GeomAbs_Plane:
                r = f.at(x)
                if r is not None and r[1] @ n > 1 - 0.5 * SMALL ** 2: return True
        return False

    def near(self, what, x): lo, hi = self.box[what]; l = getattr(self, what); return [l[k] for k in np.nonzero(((lo <= x) & (x <= hi)).all(axis=1))[0]]


class Placed:
    """A Solid at a pose: x = R y + d."""
    def __init__(self, solid, R, d): self.s, self.R, self.d, self.own = solid, R, d, not d.any() and np.array_equal(R, EYE)
    def local(self, x): return x if self.own else self.R.T @ (x - self.d)

    def on(self, f, x): return f.inside(self.local(x))

    def face(self, f, x):
        r = f.at(self.local(x))
        return r if r is None or self.own else (r[0], self.R @ r[1], self.R @ r[2] @ self.R.T)

    def edge(self, e, t): c, d, dd = e.at(t); return self.R @ c + self.d, self.R @ d, self.R @ dd


def face_face(A, fa, B, fb, x, n0):
    """(point, normal of A, gap) where the two faces are closest to each other, or None."""
    x0 = x
    for _ in range(40):
        p, q = A.face(fa, x), B.face(fb, x)
        if p is None or q is None: return None
        na = p[1]; T = np.stack(perpendicular_pair(na)); r = T @ (na + q[1]); w, V = _eigen(T @ (p[2] + q[2]) @ T.T); r = V.T @ r; top = 0.3 / max(np.abs(p[2]).max(), np.abs(q[2]).max(), 1e-2)
        if na @ q[1] > -0.3: return None
        dt = np.zeros(2); bad = False
        for k in range(2):
            if abs(w[k]) < FLAT: bad |= abs(r[k]) > 1e-7
            else: dt[k] = min(max(-r[k] / abs(w[k]), -top), top)
        if bad and not dt.any(): return None
        shift = (q[0] - p[0]) / 2
        if np.abs(dt).max() < 1e-7 and abs(shift) < 1e-9:
            if bad or w.min() < -FLAT or na @ n0 < 0.3 or not (A.on(fa, x) and B.on(fb, x)): return None
            return x, na, p[0] + q[0], w.min()
        x = x + (V @ dt) @ T + shift * na
        if (x - x0) @ (x - x0) > 400: return None
    return None


def face_edge(A, fa, B, e, x, n0):
    """Points of edge e of B on face fa of A: the one next to x and the closest one; [(point on the edge, normal of A, gap)]."""
    t = e.near(B.local(x)); out = []; first = True; top = (e.b - e.a) / 16
    for _ in range(60):
        c, d, dd = B.edge(e, t); r = A.face(fa, c)
        if r is None: return out
        s, n, H = r; L = math.sqrt(d @ d); g = n @ d; h = n @ dd + d @ H @ d; ok = n @ n0 > 0.3 and A.on(fa, c)
        if L < 1e-12: return out
        end = not e.closed and ((t <= e.a and g > 0) or (t >= e.b and g < 0)); flat = abs(h) < FLAT * L * L
        done = end or abs(g) < 1e-10 * L or (flat and abs(g) < 1e-7 * L)
        lies = abs(h) * e.size < 0.05 * L * L                                               # nearly flat on the face: more than its lowest point carries
        if (first and lies and abs(g) < SMALL * L) or done:
            if ok and (end or h > -FLAT * L * L or first) and e.carries(t, B.R.T @ n): out.append((c - 0.5 * s * n, n, s))
        if done: return out
        first = False; dt = -g / abs(h) if not flat else -math.copysign(top, g); new = e.keep(t + min(max(dt, -top), top))
        if abs(new - t) < 1e-13 * (1 + abs(t)):
            if ok and e.carries(t, B.R.T @ n): out.append((c - 0.5 * s * n, n, s))
            return out
        t = new
    return out


def edge_edge(A, ea, B, eb, x, n0):
    t, u = ea.near(A.local(x)), eb.near(B.local(x))
    for _ in range(30):
        p, d, dd = A.edge(ea, t); q, e, ee = B.edge(eb, u); y = q - p; n = cross(d, e); L = math.sqrt(n @ n)
        if L < 1e-3 * math.sqrt((d @ d) * (e @ e)): return None
        M = np.array([[dd @ y - d @ d, d @ e], [-d @ e, ee @ y + e @ e]]); r = np.array([d @ y, e @ y])
        try: s = np.linalg.solve(M, -r)
        except np.linalg.LinAlgError: return None
        t2, u2 = ea.keep(t + s[0]), eb.keep(u + s[1]); go = abs(t2 - t) + abs(u2 - u); t, u = t2, u2
        if go < 1e-11 * (1 + abs(t) + abs(u)): break
    p, d, _ = A.edge(ea, t); q, e, _ = B.edge(eb, u); y = q - p; n = cross(d, e); n = n / np.linalg.norm(n); n = n if n @ n0 > 0 else -n
    if abs(y @ d) > 1e-7 * np.linalg.norm(d) or abs(y @ e) > 1e-7 * np.linalg.norm(e) or n @ n0 < 0.3: return None        # at the end of an edge
    return (0.5 * (p + q), n, float(y @ n)) if ea.carries(t, A.R.T @ -n) and eb.carries(u, B.R.T @ n) else None


def refine(sa, ra, Aa, sb, rb, Ab, seeds, reach):
    """True contacts next to the seeds [(point, normal from a to b, gap)] (m, world). Returns ([(point, normal, gap)], seeds without an answer).
    reach: m, how far the triangles may be from the true surfaces, doubled, plus the search distance."""
    R = Aa.T @ Ab; A, B = Placed(sa, np.eye(3), np.zeros(3)), Placed(sb, R, Aa.T @ (rb - ra) * 1e3 + sa.com - R @ sb.com); out, lost, known = [], [], {}; lim = 1e3 * reach + 0.05
    def touch(P, x, n):                                                                     # faces that pass by x and look along n
        got = []
        for f in P.s.near("faces", P.local(x)):
            r = P.face(f, x)
            if r is not None and abs(r[0]) < lim and r[1] @ n > 0.2: got.append(f)
        return got
    for p, n, gap in seeds:
        x = Aa.T @ (p - ra) * 1e3 + sa.com; m = Aa.T @ n; fa, fb = touch(A, x, m), touch(B, x, -m); got = []
        for f in fa:
            for g in fb:
                if f.kind == g.kind == GeomAbs_Plane and abs(A.face(f, x)[1] @ B.face(g, x)[1] + 1) > 1e-12: continue
                if any((x - q) @ (x - q) < 2 * w for q, w in known.get((id(f), id(g)), ())): continue           # this seed leads to the same point
                r = face_face(A, f, B, g, x, m)
                if r:
                    got.append(r[:3])
                    if r[3] > FLAT: known.setdefault((id(f), id(g)), []).append((r[0], 2 * lim / r[3]))
        close = lambda P: [e for e in P.s.near("edges", P.local(x)) if np.linalg.norm(P.edge(e, e.near(P.local(x)))[0] - x) < max(lim, 0.5)]
        eb, ea = close(B) if fa or not got else [], close(A) if fb or not got else []
        for f in fa:
            for e in eb: got += face_edge(A, f, B, e, x, m)
            for t in B.s.near("tips", B.local(x)):
                r = A.face(f, B.R @ t.p + B.d)
                if r and r[1] @ m > 0.3 and A.on(f, B.R @ t.p + B.d) and t.carries(B.R.T @ r[1]): got.append((B.R @ t.p + B.d - 0.5 * r[0] * r[1], r[1], r[0]))
        for g in fb:
            for e in ea: got += [(q, -k, s) for q, k, s in face_edge(B, g, A, e, x, -m)]
            for t in A.s.near("tips", A.local(x)):
                r = B.face(g, t.p)
                if r and -r[1] @ m > 0.3 and B.on(g, t.p) and t.carries(r[1]): got.append((t.p - 0.5 * r[0] * r[1], -r[1], r[0]))
        if not got: got = [r for r in (edge_edge(A, e, B, f, x, m) for e in ea for f in eb) if r]
        got = [r for r in got if r[2] > -4 * lim]
        if not got and not any((x - q) @ (x - q) < 2 * w for l in known.values() for q, w in l): lost.append((p, n, gap))
        for q, k, s in got:
            for o in out:
                if (o[0] - q) @ (o[0] - q) < 1e-6 and o[1] @ k > 0.999999: break
            else: out.append((q, k, s))
    return [(ra + Aa @ ((q - sa.com) * 1e-3), Aa @ k, s * 1e-3) for q, k, s in out], lost
