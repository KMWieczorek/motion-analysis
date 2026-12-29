"""STEP assembly import (cadquery / OpenCascade). Lengths are converted from mm to m.

Each part keeps its world pose from the assembly. Mass properties come from OpenCascade volume
properties (density 1, global axes, about the centre of mass) and are scaled by density later.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.GProp import GProp_GProps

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

    def collision_mesh(self, tol_mm=0.02, angle=0.1):
        """Finer closed mesh for contact: (vertices in m, triangles)."""
        v, t = self.shape.tessellate(tol_mm, angle)
        return np.array([(p.x, p.y, p.z) for p in v]) * MM, np.array(t, int)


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
        verts, tris, tf, faces = [], [], [], []
        off = 0
        solids = shape.Solids() or []
        if not solids:
            raise ValueError(f"Part '{name}' has no solid body.")
        for fi, f in enumerate(shape.Faces()):
            v, t = f.tessellate(tol_mm, 0.3)
            if not t:
                continue
            verts.extend([(p.x, p.y, p.z) for p in v])
            tris.extend([(a + off, b + off, c + off) for a, b, c in t])
            tf.extend([len(faces)] * len(t))
            faces.append(_face_info(f))
            off += len(v)
        vol, com, I = _mass_props(shape)
        c = None
        if col is not None:
            try:
                c = tuple(col.toTuple()[:3])
            except Exception:
                c = None
        parts.append(PartGeom(name or f"Part {len(parts)+1}", np.array(verts) * MM, np.array(tris, int),
                              np.array(tf, int), faces, vol, com, I, c, shape))
    return parts
