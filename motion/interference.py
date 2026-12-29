"""Overlap between parts over the calculated motion ('Find interferences over time' in SolidWorks)."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .contact import CollisionShape
from .core import quat_to_mat

MIN_DEPTH = 5e-5        # m. CAD faces are triangles within 0.02 mm, so a pin and its hole of equal size seem to overlap by up to 0.04 mm


def regions(a, ra, Aa, b, rb, Ab, min_depth=MIN_DEPTH):
    """Overlaps thicker than min_depth: list of (volume, mean thickness = 2 volume / surface, centre, vertices, faces), world axes."""
    d = rb + Ab @ b.centre - ra - Aa @ a.centre
    if np.any(np.abs(d) > np.abs(Aa) @ a.half + np.abs(Ab) @ b.half): return []
    both = a.solid ^ b.solid.transform(np.column_stack([Aa.T @ Ab, Aa.T @ (rb - ra)])); out = []
    if both.is_empty(): return out
    for reg in both.decompose():
        V, S = reg.volume(), reg.surface_area()
        if S <= 0 or 2 * V / S < min_depth: continue
        me = reg.to_mesh64(); v = np.asarray(me.vert_properties)[:, :3] @ Aa.T + ra; f = np.asarray(me.tri_verts).astype(np.int64)
        out.append((V, 2 * V / S, 0.5 * (v.min(axis=0) + v.max(axis=0)), v, f))
    return out


class Checker:
    """Check chosen parts frame by frame; the caller decides how often to call frame()."""
    def __init__(self, res, scene, parts, min_depth=MIN_DEPTH):
        if len(parts) < 2: raise ValueError("choose at least two parts")
        self.res, self.min = res, min_depth; self.pairs = list(combinations(parts, 2)); self.ix = {n: res.body(n) for n in parts}
        self.shape = {n: CollisionShape(scene.collision[n]["v"], scene.collision[n]["f"], n) for n in parts}

    def frame(self, k):
        r, A = self.res.r[k], {n: quat_to_mat(self.res.q[k, i]) for n, i in self.ix.items()}; out = []
        for a, b in self.pairs:
            for V, d, c, v, f in regions(self.shape[a], r[self.ix[a]], A[a], self.shape[b], r[self.ix[b]], A[b], self.min):
                out.append(dict(frame=k, t=float(self.res.t[k]), a=a, b=b, volume=V, thickness=d, centre=c, verts=v, faces=f))
        return out


def find_interferences(res, scene, parts, start=0, end=None, step=1, min_depth=MIN_DEPTH, first_only=False):
    ch = Checker(res, scene, parts, min_depth); out = []
    for k in range(start, (len(res.t) - 1 if end is None else end) + 1, step):
        out += ch.frame(k)
        if out and first_only: break
    return out
