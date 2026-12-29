"""Result catalogue (modelled on the SolidWorks 'Results and Plots' categories) -> plot curves."""
from __future__ import annotations

import numpy as np

from .engine import RunResult

COMPONENTS = ("X", "Y", "Z", "Magnitude")

# category -> list of (name, target kind, unit label, scale from SI)
CATALOG = {
    "Displacement / Velocity / Acceleration": [
        ("Position of point", "part", "mm", 1e3),
        ("Linear velocity", "part", "mm/s", 1e3),
        ("Linear acceleration", "part", "mm/s²", 1e3),
        ("Angular velocity", "part", "rad/s", 1.0),
        ("Angular acceleration", "part", "rad/s²", 1.0),
        ("Joint angle / travel", "motion", "deg or mm", 1.0),
    ],
    "Forces": [
        ("Reaction force", "joint", "N", 1.0),
        ("Reaction moment", "joint", "N·m", 1.0),
        ("Motor force / torque", "motor", "N or N·m", 1.0),
        ("Contact force", "contact", "N", 1.0),
        ("Gear, rack or coupling load", "coupling", "N or N·m", 1.0),
    ],
    "Momentum / Energy / Power": [
        ("Translational momentum", "part", "kg·m/s", 1.0),
        ("Angular momentum (about COM)", "part", "kg·m²/s", 1.0),
        ("Total kinetic energy", "none", "J", 1.0),
        ("Potential energy change", "none", "J", 1.0),
        ("Motor power", "motor", "W", 1.0),
    ],
    "Motor sizing": [
        ("Reflected load inertia / mass", "motor", "kg·m² or kg", 1.0),
    ],
}


def _comp(arr, comp):
    if arr.ndim == 1:
        return arr
    if comp == "Magnitude": return np.linalg.norm(arr, axis=1)
    return arr[:, "XYZ".index(comp)]


def evaluate(res: RunResult, project, category: str, name: str, target: str, comp: str = "Magnitude",
             point_world=None, frame: str = "world"):
    """Returns (t, y, label). project supplies masses and inertias (project.scene.part)."""
    entry = next(e for e in CATALOG[category] if e[0] == name)
    scale, unit = entry[3], entry[2]
    t = res.t
    lab = f"{name} {comp if entry[1] != 'motor' and name != 'Motor force / torque' else ''}".strip()
    if entry[1] == "part":
        i = res.body(target)
        p = project.scene.part(target) if target in [x.name for x in project.scene.parts] else None
        pw = res.r[0, i] if point_world is None else np.asarray(point_world, float)
        pos, vel, acc = res.point_kinematics(target, pw)
        if name == "Position of point": y = pos
        elif name == "Linear velocity": y = vel
        elif name == "Linear acceleration": y = acc
        elif name == "Angular velocity": y = res.w[:, i]
        elif name == "Angular acceleration": y = res.alpha[:, i]
        elif name == "Translational momentum": y = p.mass * res.v[:, i]
        elif name == "Angular momentum (about COM)":
            from .core import quat_to_mat
            I0 = np.array(p.inertia)
            y = np.array([quat_to_mat(q) @ I0 @ quat_to_mat(q).T @ w for q, w in zip(res.q[:, i], res.w[:, i])])
        return t, _comp(y, comp) * scale, f"{lab} [{target}] ({unit})"
    if entry[1] == "joint":
        k = res.joint_names.index(target)
        if name == "Reaction force": y = res.joint_force[:, k] if frame == "world" else res.joint_force_local[:, k]
        else: y = res.joint_moment[:, k] if frame == "world" else res.joint_moment_local[:, k]
        return t, _comp(y, comp), f"{lab} [{target}] ({unit})"
    if entry[1] == "contact":                               # target 'A | B': force on A from B
        a, b = target.split(" | ")
        y = res.contact_force[target] if target in res.contact_force else -res.contact_force[f"{b} | {a}"]
        return t, _comp(y, comp), f"{lab} on {a} from {b} (N)"
    if entry[1] == "motion":
        lin = project.scene.joint(target).kind == "prismatic"
        return t, res.joint_motion[target] * (1e3 if lin else 180 / np.pi), f"Joint {'travel' if lin else 'angle'} [{target}] ({'mm' if lin else 'deg'})"
    if entry[1] == "coupling":
        c = next(c for c in project.scene.couplings if c.name == target)
        if c.kind in ("gear", "rack"): return t, res.coupling_effort[target], f"Tangential tooth force [{target}] (N)"
        lin = project.scene.joint(c.joint_b).kind == "prismatic"
        return t, res.coupling_effort[target], f"{'Force' if lin else 'Torque'} on driven part [{target}] ({'N' if lin else 'N·m'})"
    if entry[1] == "motor":
        y = res.motor_effort[target]
        if name.startswith("Reflected"):
            lin = project.scene.joint(target).kind == "prismatic"
            return t, res.reflected[target], f"Reflected load {'mass' if lin else 'inertia'} [{target}] ({'kg' if lin else 'kg·m²'})"
        if name == "Motor power":
            return t, res.motor_power[target], f"Motor power [{target}] (W)"
        return t, y, f"Motor effort [{target}] (N·m or N)"
    if name == "Total kinetic energy": return t, res.ke, "Kinetic energy (J)"
    return t, res.pe - res.pe[0], "Potential energy change (J)"
