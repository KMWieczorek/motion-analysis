"""Rigid groups (SolidWorks help c_Rigid_Groups): the members move as one part, joints between them are ignored, mass and inertia add up, and the
group is fixed if one member is fixed.

merge() turns a study with groups into one without; expand() gives the members their motion back afterwards. Loads are reported on the group as a
whole, because the loads between its members are not calculated. For contact a group counts as one part made of all members named in any contact.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from .core import quat_to_mat
from .scene import GROUND


def _inertia(m, d): return m * ((d @ d) * np.eye(3) - np.outer(d, d))


def _union(meshes):
    if len(meshes) == 1: return meshes[0]
    import manifold3d as m3
    tot = None
    for v, f in meshes:
        x = m3.Manifold(m3.Mesh64(np.asarray(v, float), np.asarray(f).astype(np.uint64)))
        if x.status() != m3.Error.NoError: raise ValueError("a member of a rigid group has no closed surface for contact")
        tot = x if tot is None else tot + x
    me = tot.to_mesh64(); return np.asarray(me.vert_properties)[:, :3].copy(), np.asarray(me.tri_verts).astype(np.int64)


def check(scene):
    names = [p.name for p in scene.parts]; seen = {}
    for g in scene.groups:
        if g.name in names or g.name == GROUND: raise ValueError(f"rigid group '{g.name}': a part has this name")
        if sum(h.name == g.name for h in scene.groups) > 1: raise ValueError(f"two rigid groups are called '{g.name}'")
        for m in g.members:
            if m not in names: raise ValueError(f"rigid group '{g.name}': part '{m}' does not exist")
            if m in seen: raise ValueError(f"part '{m}' is in the rigid groups '{seen[m]}' and '{g.name}'")
            seen[m] = g.name


def merge(scene):
    if not any(g.members for g in scene.groups): return scene
    check(scene); to = {m: g.name for g in scene.groups for m in g.members}; name = lambda n: to.get(n, n)
    parts, done, col = [], set(), {n: c for n, c in scene.collision.items() if n not in to}
    for p in scene.parts:
        if p.name not in to: parts.append(p); continue
        n = to[p.name]
        if n in done: continue
        done.add(n); ps = [q for q in scene.parts if to.get(q.name) == n]; m = sum(q.mass for q in ps); com = [np.array(q.com, float) for q in ps]
        if m <= 0: raise ValueError(f"rigid group '{n}' has no mass")
        c = sum(q.mass * x for q, x in zip(ps, com)) / m; I = sum(np.array(q.inertia, float) + _inertia(q.mass, x - c) for q, x in zip(ps, com))
        V = [np.array(q.initial_velocity, float) for q in ps]; v = sum(q.mass * x for q, x in zip(ps, V)) / m          # keeps momentum and angular momentum
        L = sum(np.array(q.inertia, float) @ np.array(q.initial_angular_velocity, float) + np.cross(x - c, q.mass * u) for q, x, u in zip(ps, com, V))
        parts.append(replace(ps[0], name=n, density=0.0, fixed=any(q.fixed for q in ps), mass=m, com=c.tolist(), inertia=I.tolist(), initial_velocity=v.tolist(), initial_angular_velocity=np.linalg.solve(I, L).tolist()))
        ms = [(np.asarray(scene.collision[q.name]["v"]) + x - c, scene.collision[q.name]["f"]) for q, x in zip(ps, com) if q.name in scene.collision]
        if ms: v_, f_ = _union(ms); col[n] = dict(v=v_, f=f_, shapes=sum((list(scene.collision[q.name].get("shapes", [])) for q in ps if q.name in scene.collision), []))
    joints, gone = [], []
    for j in scene.joints:
        if j.a in to and name(j.a) == name(j.b): gone.append(j.name)
        else: joints.append(replace(j, a=name(j.a), b=name(j.b)))
    for c in scene.couplings:
        for n in (c.joint_a, c.joint_b):
            if n in gone: raise ValueError(f"coupling '{c.name}' uses joint '{n}', which lies inside a rigid group and is ignored")
    forces, notes = [], []
    for f in scene.forces:
        p = copy.deepcopy(f.params)
        for k in ("a", "b", "part", "reaction", "frame_part"):
            if p.get(k): p[k] = name(p[k])
        pair = (p.get("a"), p.get("b")) if f.kind in ("spring", "torsion") else (p.get("part"), p.get("reaction")) if f.kind == "applied" else (0, 1)
        if pair[0] == pair[1]: notes.append(f"'{f.name}' acts inside one rigid group and has no effect."); continue
        for k in ("parts", "group_a", "group_b"):
            if p.get(k): p[k] = list(dict.fromkeys(name(x) for x in p[k]))
        if p.get("curves"):
            p["curves"] = [{**c, "part": name(c["part"])} for c in p["curves"]]
            if p["curves"][0]["part"] == p["curves"][1]["part"]: notes.append(f"'{f.name}' acts inside one rigid group and has no effect."); continue
        forces.append(replace(f, params=p))
    events = []
    for e in scene.events:
        t = {k: name(v) if k in ("part", "part_a", "part_b") else v for k, v in e.trigger.items()}
        if t.get("part_a") and t["part_a"] == t.get("part_b") and t["part_a"] in done: raise ValueError(f"event '{e.name}' looks at two parts of the same rigid group")
        if e.action.get("on") in ("joint", "motor") and e.action.get("target") in gone: raise ValueError(f"event '{e.name}' acts on '{e.action['target']}', which lies inside a rigid group and is ignored")
        events.append(replace(e, trigger=t))
    if gone: notes.insert(0, "Ignored because both parts are in one rigid group: " + ", ".join(gone) + ".")
    out = replace(scene, parts=parts, joints=joints, forces=forces, events=events, collision=col, groups=[]); out.group_notes = notes; out.members = {g.name: list(g.members) for g in scene.groups if g.members}
    return out


def expand(res, full, merged):
    """Adds the members to the parts of the result."""
    new = {k: [] for k in ("r", "q", "v", "w", "a", "alpha")}
    for g, ms in merged.members.items():
        i = res.body(g); A = np.array([quat_to_mat(q) for q in res.q[:, i]]); w, al = res.w[:, i], res.alpha[:, i]
        for m in ms:
            s = A @ (A[0].T @ (np.array(full.part(m).com) - np.array(merged.part(g).com))); wxs = np.cross(w, s)
            new["r"].append(res.r[:, i] + s); new["q"].append(res.q[:, i]); new["w"].append(w); new["alpha"].append(al)
            new["v"].append(res.v[:, i] + wxs); new["a"].append(res.a[:, i] + np.cross(al, s) + np.cross(w, wxs))
        res.body_names = res.body_names + ms
    for k, l in new.items(): setattr(res, k, np.concatenate([getattr(res, k), np.stack(l, axis=1)], axis=1))
