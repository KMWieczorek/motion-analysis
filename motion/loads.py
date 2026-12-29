"""All loads on every part over time, and their export for finite element analysis (format described in docs/LOADS_FORMAT.md)."""
from __future__ import annotations

import json

import numpy as np

from .core import AppliedForce, FlexibleJoint, Gravity, SpringDamper, quat_to_mat
from .contact import ContactForce

VERSION = 1


def part_loads(M, res, scene, joint_map, out):
    """List of dict(part, source, kind, other, point, force, moment): force and moment ON the part, moment about point; world axes."""
    L = []; T = len(res.frames); name = [b.name for b in M.bodies]; R = np.array([f.S.r for f in res.frames])
    def add(b, source, kind, other, P, F, Tc):                              # Tc: moment about the centre of mass
        if name[b] == "ground" and b == 0: return
        L.append(dict(part=name[b], source=source, kind=kind, other=other, point=P, force=F, moment=Tc - np.cross(P - R[:, b], F)))
    for key, jt in joint_map.items():
        ld = res.joint_loads(jt); two = len(ld) == 2 or jt.kind != "coupler"
        k = out.joint_names.index(key) if key in out.joint_names else None
        for b, (F, Tc) in ld.items():
            other = name[jt.i if b == jt.j else jt.j] if two else ""
            add(b, key, "coupling" if jt.kind == "coupler" else jt.kind, other, out.joint_point[:, k] if k is not None else R[:, b].copy(), F, Tc)
    for pair, F in out.contact_force.items():
        a, b = pair.split(" | "); P = out.contact_point[pair]; Mo = out.contact_moment[pair]
        for p, q, s in ((a, b, 1), (b, a, -1)): L.append(dict(part=p, source=pair, kind="contact", other=q, point=P, force=s * F, moment=s * Mo))
    fd = [f for f in scene.forces if f.kind in ("spring", "applied")]; k = 0
    for f in M.forces:
        if isinstance(f, (Gravity, FlexibleJoint, ContactForce)): continue
        ends = [(f.i, f.si), (f.j, f.sj)] if isinstance(f, SpringDamper) else [(f.b, f.s)] if isinstance(f, AppliedForce) else []
        F = np.zeros((T, len(name), 3)); Tc = np.zeros_like(F)
        for n, fr in enumerate(res.frames): f.apply(fr.S, fr.t, F[n], Tc[n], M)
        for b, s in ends:
            P = np.array([fr.S.r[b] + fr.S.A[b] @ s for fr in res.frames]); o = [name[x] for x, _ in ends if x != b]
            add(b, fd[k].name, fd[k].kind, o[0] if o else "", P, F[:, b], Tc[:, b])
        k += 1
    return L


def balance(res, scene):
    """Largest unbalanced force (N) and moment (N m) per moving part: sum of loads + gravity - mass x acceleration."""
    out = {}
    for p in scene.parts:
        if p.fixed: continue
        i = res.body(p.name); F = p.mass * (np.array(res.gravity) - res.a[:, i]); T = np.zeros_like(F)
        for n in range(len(res.t)):
            A = quat_to_mat(res.q[n, i]); I = A @ np.array(p.inertia) @ A.T; w = res.w[n, i]; T[n] = -I @ res.alpha[n, i] - np.cross(w, I @ w)
        for l in res.loads:
            if l["part"] == p.name: F = F + l["force"]; T = T + l["moment"] + np.cross(l["point"] - res.r[:, i], l["force"])
        out[p.name] = (float(np.linalg.norm(F, axis=1).max()), float(np.linalg.norm(T, axis=1).max()))
    return out


def export_loads(path, res, scene):
    """Write the loads file. Part coordinates are the coordinates of the STEP file: the part stays where it was drawn."""
    rnd = lambda x: [[float(f"{v:.9g}") for v in row] for row in np.asarray(x)]
    bal = balance(res, scene); parts = []
    for p in scene.parts:
        i = res.body(p.name); A = np.array([quat_to_mat(q) for q in res.q[:, i]]); A = np.einsum("nij,jk->nik", A, A[0].T); c0 = np.array(p.com)
        loc = lambda v: np.einsum("nji,nj->ni", A, v); at = lambda P: loc(P - res.r[:, i]) + c0
        ld = []
        for l in res.loads:
            if l["part"] != p.name: continue
            on = np.linalg.norm(l["force"], axis=1) + np.linalg.norm(l["moment"], axis=1) > 0
            sh = res.shared.get(l["source"], np.zeros(len(res.t), bool))
            ld.append(dict(source=l["source"], kind=l["kind"], other_part=l["other"], active=on.tolist(), not_unique=sh.tolist(),
                           point=rnd(np.where(on[:, None], at(l["point"]), 0)), force=rnd(loc(l["force"])), moment=rnd(loc(l["moment"])),
                           point_world=rnd(np.where(on[:, None], l["point"], 0)), force_world=rnd(l["force"]), moment_world=rnd(l["moment"])))
        parts.append(dict(name=p.name, fixed=p.fixed, density=p.density, mass=p.mass, centre_of_mass=p.com, inertia=np.array(p.inertia).tolist(),
                          rotation_quaternion=rnd(res.q[:, i]), position_world=rnd(res.r[:, i]),
                          acceleration=rnd(loc(res.a[:, i])), angular_acceleration=rnd(loc(res.alpha[:, i])), angular_velocity=rnd(loc(res.w[:, i])),
                          gravity=rnd(loc(np.tile(np.array(res.gravity, float), (len(res.t), 1)))), loads=ld,
                          max_unbalanced_force=bal.get(p.name, (0, 0))[0], max_unbalanced_moment=bal.get(p.name, (0, 0))[1]))
    v = lambda x: [float(y) for y in x]
    imp = [dict(time=x["t"], part_a=x["a"], part_b=x["b"], point_world=v(x["point"]), normal_world=v(x["normal"]), impulse_on_b_world=v(x["impulse"]),
                moment_impulse_on_b_world=v(x["moment"]), approach_speed=x["speed"],
                joint_impulses=[dict(joint=n, point_world=v(P), impulse_on_part_b_world=v(F), moment_impulse_world=v(Q)) for n, (P, F, Q) in x["joints"].items()]) for x in res.impacts]
    d = dict(format="motion-loads", version=VERSION, step_file=scene.step_path, units=dict(length="m", force="N", moment="N m", time="s", mass="kg", angle="rad", impulse="N s"),
             time=v(res.t), output_step=float(res.t[1] - res.t[0]) if len(res.t) > 1 else 0.0, averaged_over_output_step=res.averaged, parts=parts, impacts=imp)
    with open(path, "w", encoding="utf-8") as fh: json.dump(d, fh)
    return d
