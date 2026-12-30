"""STEP assembly import (cadquery / OpenCascade). Lengths are converted from mm to m.

Each part keeps its world pose from the assembly. Mass properties come from OpenCascade volume
properties (density 1, global axes, about the centre of mass) and are scaled by density later.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import cadquery as cq
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from OCP.TopLoc import TopLoc_Location

MM = 1e-3


@dataclass
class FaceInfo:
    kind: str                      # 'cylinder', 'plane', 'other'
    point: np.ndarray              # cylinder: point on axis (closest to face centre); plane: face centre
    axis: np.ndarray               # cylinder axis or plane normal (unit, world)
    radius: float = 0.0


@dataclass
class PartGeom:
    name: str
    verts: np.ndarray              # (V,3) world, m, at assembly pose
    tris: np.ndarray               # (T,3) int
    tri_face: np.ndarray           # (T,) face id of each triangle
    faces: list[FaceInfo]
    volume: float                  # m^3
    com: np.ndarray                # m
    inertia_unit_density: np.ndarray   # (3,3) kg m^2 for density 1 kg/m^3, global axes, about com
    color: tuple | None = None
    shape: object = None           # OpenCascade shape at the assembly pose (mm)
    edges: list = field(default_factory=list)      # CAD edges for the display: arrays (n,3) world, m, on the triangles of the faces

    def collision_mesh(self, tol_mm=0.02, angle=0.1):
        """Finer closed mesh for contact: (vertices in m, triangles)."""
        from .contact import joined
        def make(): v, t = self.shape.tessellate(tol_mm, angle); return joined(np.array([(p.x, p.y, p.z) for p in v]) * MM, t)
        m = make()
        if not m.is_watertight: BRepTools.Clean_s(self.shape.wrapped); m = make()          # triangles left from the display, made face by face, need not fit together
        v, f = np.array(m.vertices, float), np.array(m.faces, int); return (v, f) if m.is_watertight else self._closed(v, f)

    def _closed(self, v, f):
        """Joins corners along open edges, for CAD surfaces that do not quite meet: up to 0.1 mm, and only if the volume stays that of the CAD part."""
        import manifold3d
        for gap in (1e-5, 3e-5, 1e-4):
            try: s = manifold3d.Manifold(manifold3d.Mesh64(v, f.astype(np.uint64)).merge(gap))
            except manifold3d.ManifoldError: continue
            if s.status() == manifold3d.Error.NoError and not s.is_empty() and abs(s.volume() / self.volume - 1) < 0.01: x = s.to_mesh64(); return np.array(x.vert_properties, float)[:, :3], np.array(x.tri_verts, int)
        return v, f


def _smooth_join(a, b):
    """Two faces of one plane or cylinder: the line between them is only where the CAD program divided the surface."""
    if a.kind != b.kind or a.kind == "other" or abs(a.axis @ b.axis) < 1 - 1e-9: return False
    d = b.point - a.point
    return abs(d @ a.axis) < 1e-8 if a.kind == "plane" else abs(a.radius - b.radius) < 1e-9 and np.linalg.norm(d - (d @ a.axis) * a.axis) < 1e-8


def edge_lines(shape, infos):
    """The edges a person sees: polylines through the corners of the display triangles, so that they lie on the shown surface. Left out: the seam of
    a closed surface and lines inside one plane or cylinder. infos: FaceInfo of every face, or None for a face without triangles."""
    seen = {}
    for face, info in zip(shape.Faces(), infos):
        loc = TopLoc_Location(); tri = BRep_Tool.Triangulation_s(face.wrapped, loc)
        if tri is None: continue
        T = loc.Transformation()
        for e in face.Edges():
            if BRep_Tool.Degenerated_s(e.wrapped) or BRep_Tool.IsClosed_s(e.wrapped, face.wrapped): continue
            old = next((x for x in seen.setdefault(e.hashCode(), []) if x[0].isSame(e)), None)
            if old is not None:
                if info is not None and old[1] is not None and _smooth_join(old[1], info): old[2] = None
                continue
            poly = BRep_Tool.PolygonOnTriangulation_s(e.wrapped, tri, loc); pts = None
            if poly is not None: pts = np.array([(p.X(), p.Y(), p.Z()) for p in (tri.Node(poly.Node(k)).Transformed(T) for k in range(1, poly.NbNodes() + 1))]) * MM
            seen[e.hashCode()].append([e, info, pts])
    return [p for l in seen.values() for _, _, p in l if p is not None and len(p) > 1]


def edge_path(shape, point, step_mm=0.5, corner_deg=2.0):
    """The edge of an OpenCascade shape nearest to a world point (m), continued over neighbouring edges as long as there is no corner.
    Returns (points in m, closed)."""
    P = np.asarray(point, float) / MM; E = []
    for e in shape.Edges():
        try: L = e.Length()
        except Exception: continue
        if L < 1e-6: continue
        u = np.linspace(0, 1, int(np.clip(L / step_mm, 24, 400)) + 1); E.append((np.array([q.toTuple() for q in e.positions(u)]), [np.array(e.tangentAt(x).toTuple()) for x in (0.0, 1.0)]))
    if not E: raise ValueError("this part has no edges")
    def dist(q): a, d = q[:-1], np.diff(q, axis=0); t = np.clip(np.einsum("ij,ij->i", P - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-300), 0, 1); return np.linalg.norm(a + t[:, None] * d - P, axis=1).min()
    k = int(np.argmin([dist(q) for q, _ in E])); used = {k}; pts, (t0, t1) = E[k]; tol = 1e-3; c = np.cos(np.radians(corner_deg))
    for _ in range(2):                                                   # onwards from the end, then turned round from the start
        while np.linalg.norm(pts[0] - pts[-1]) > tol:
            best = None
            for n, (q, (a, b)) in enumerate(E):
                if n in used: continue
                for r, ta, tb in ((q, a, b), (q[::-1], -b, -a)):
                    if np.linalg.norm(r[0] - pts[-1]) < tol and ta @ t1 > (best[0] if best else c): best = (ta @ t1, n, r, tb)
            if best is None: break
            used.add(best[1]); pts = np.vstack([pts, best[2][1:]]); t1 = best[3]
        pts, t0, t1 = pts[::-1], -t1, -t0
    closed = bool(np.linalg.norm(pts[0] - pts[-1]) < tol and t0 @ t1 > c)
    return pts * MM, closed


def outline(shape, point, step_mm=0.5, corner_deg=2.0):
    """Outline of the flat face next to a world point (m): the closed line of edges nearest to the point, as smooth pieces that follow each other,
    split at the corners. Returns (list of point arrays in m, closed)."""
    import cadquery as cq
    P = cq.Vector(*(np.asarray(point, float) / MM)); v = cq.Vertex.makeVertex(*P.toTuple()); flat = [f for f in shape.Faces() if f.geomType() == "PLANE"]
    if not flat: raise ValueError("this part has no flat face")
    wire = min(min(flat, key=lambda f: f.distance(v)).Wires(), key=lambda w: w.distance(v)); E = []
    for e in wire.Edges():
        L = e.Length()
        if L < 1e-6: continue
        E.append(np.array([q.toTuple() for q in e.positions(np.linspace(0, 1, int(np.clip(L / step_mm, 24, 400)) + 1))]))
    chain, rest = [E.pop(0)], E                                       # put the edges in order, all in the same direction
    while rest:
        end = chain[-1][-1]; k = min(range(len(rest)), key=lambda n: min(np.linalg.norm(rest[n][0] - end), np.linalg.norm(rest[n][-1] - end))); q = rest.pop(k)
        if np.linalg.norm(q[-1] - end) < np.linalg.norm(q[0] - end): q = q[::-1]
        if np.linalg.norm(q[0] - end) > 1e-2: raise ValueError("the edges of this face do not form one closed line")
        chain.append(q)
    c = np.cos(np.radians(corner_deg)); unit = lambda x: x / np.linalg.norm(x)
    def smooth(a, b):                                                 # directions at the ends from three points (second order)
        ta, tb = unit(3 * a[-1] - 4 * a[-2] + a[-3]), unit(-3 * b[0] + 4 * b[1] - b[2]); return ta @ tb > c
    out = [chain[0]]
    for q in chain[1:]:
        if smooth(out[-1], q): out[-1] = np.vstack([out[-1], q[1:]])
        else: out.append(q)
    if len(out) > 1 and smooth(out[-1], out[0]): out[0] = np.vstack([out.pop(), out[0][1:]])
    if len(out) == 1 and not smooth(out[0], out[0]): m = len(out[0]) // 2; out = [out[0][:m + 1], out[0][m:]]      # one corner only: two pieces, so that the corner stays
    return [q * MM for q in out], len(out) == 1


def _face_info(face) -> FaceInfo:
    surf = BRepAdaptor_Surface(face.wrapped)
    c = np.array(face.Center().toTuple()) * MM
    t = surf.GetType()
    if t == GeomAbs_Cylinder:
        cyl = surf.Cylinder()
        loc, d = cyl.Location(), cyl.Axis().Direction()
        p0 = np.array([loc.X(), loc.Y(), loc.Z()]) * MM
        ax = np.array([d.X(), d.Y(), d.Z()])
        p = p0 + ax * np.dot(c - p0, ax)
        return FaceInfo("cylinder", p, ax, cyl.Radius() * MM)
    if t == GeomAbs_Plane:
        n = face.normalAt().toTuple()
        return FaceInfo("plane", c, np.array(n))
    return FaceInfo("other", c, np.array([0.0, 0, 1]))


def _mass_props(shape):
    pr = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, pr)
    vol = pr.Mass() * MM**3
    com_pt = pr.CentreOfMass()
    com = np.array([com_pt.X(), com_pt.Y(), com_pt.Z()]) * MM
    m = pr.MatrixOfInertia()
    I = np.array([[m.Value(i + 1, j + 1) for j in range(3)] for i in range(3)]) * MM**5   # mm^5 -> m^5
    return vol, com, I


def import_step(path: str, tol_mm: float = 0.2) -> list[PartGeom]:
    assy = cq.Assembly.importStep(path)
    leaves = []

    def walk(a, loc):
        L = loc * a.loc if loc is not None else a.loc
        if a.obj is not None:
            leaves.append((a.name, a.obj, L, a.color))
        for ch in a.children:
            walk(ch, L)

    for ch in assy.children:
        walk(ch, None)
    if not leaves and assy.obj is not None:
        leaves.append((assy.name, assy.obj, assy.loc, assy.color))
    if not leaves:
        raise ValueError("The STEP file contains no solids.")
    parts = []
    for name, obj, L, col in leaves:
        shape = obj.moved(L) if L is not None else obj
        verts, tris, tf, faces, infos = [], [], [], [], []
        off = 0
        solids = shape.Solids() or []
        if not solids:
            raise ValueError(f"Part '{name}' has no solid body.")
        for fi, f in enumerate(shape.Faces()):
            v, t = f.tessellate(tol_mm, 0.3)
            if not t:
                infos.append(None); continue
            verts.extend([(p.x, p.y, p.z) for p in v])
            tris.extend([(a + off, b + off, c + off) for a, b, c in t])
            tf.extend([len(faces)] * len(t))
            faces.append(_face_info(f)); infos.append(faces[-1])
            off += len(v)
        vol, com, I = _mass_props(shape)
        c = None
        if col is not None:
            try:
                c = tuple(col.toTuple()[:3])
            except Exception:
                c = None
        parts.append(PartGeom(name or f"Part {len(parts)+1}", np.array(verts) * MM, np.array(tris, int),
                              np.array(tf, int), faces, vol, com, I, c, shape, edge_lines(shape, infos)))
    return parts
