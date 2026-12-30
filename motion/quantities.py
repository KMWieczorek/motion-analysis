"""Result catalogue (modelled on the SolidWorks 'Results and Plots' categories) -> plot curves."""
from __future__ import annotations

import math

import numpy as np

from .core import quat_to_mat
from .engine import RunResult
from .scene import GROUND, LINEAR, UNITS

COMPONENTS = ("X", "Y", "Z", "Magnitude")
ALL = "(all parts)"
# results whose components are not X, Y, Z, Magnitude
SPECIAL = {
    "Linear velocity": COMPONENTS + ("Radial",),
    "Linear acceleration": COMPONENTS + ("Tangential", "Normal"),
    "Euler angles": ("Psi (1st, about Z)", "Theta (2nd, about X)", "Phi (3rd, about Z)"),
    "Yaw / pitch / roll": ("Yaw (1st, about Z)", "Pitch (2nd, about -Y)", "Roll (3rd, about X)"),
    "Bryant angles": ("Angle 1 (about X)", "Angle 2 (about Y)", "Angle 3 (about Z)"),
    "Rodrigues parameters": ("Parameter 1", "Parameter 2", "Parameter 3"),
    "Joint stop force / torque": ("Angle", "Travel"),
    "Projection angles": ("About X axis", "About Y axis", "About Z axis"),
}
KINEMATIC = ("Position of point", "Linear velocity", "Linear acceleration", "Angular velocity", "Angular acceleration")
ENERGY = ("Translational kinetic energy", "Angular kinetic energy", "Total kinetic energy", "Potential energy change")


def components(name): return SPECIAL.get(name, COMPONENTS)
def uses_reference(name): return name in KINEMATIC or (name in list(SPECIAL)[2:] and name != "Joint stop force / torque") or name == "Angle from 3 points"

# category -> list of (name, target kind, unit label, scale from SI)
CATALOG = {
    "Displacement / Velocity / Acceleration": [
        ("Position of point", "part", "mm", 1e3),
        ("Linear velocity", "part", "mm/s", 1e3),
        ("Linear acceleration", "part", "mm/s²", 1e3),
        ("Angular velocity", "part", "rad/s", 1.0),
        ("Angular acceleration", "part", "rad/s²", 1.0),
        ("Angle from 3 points", "part", "deg", 1.0),
        ("Joint angle / travel", "motion", "deg or mm", 1.0),
    ],
    "Forces": [
        ("Reaction force", "joint", "N", 1.0),
        ("Reaction moment", "joint", "N·m", 1.0),
        ("Motor force / torque", "motor", "N or N·m", 1.0),
        ("Contact force", "contact", "N", 1.0),
        ("Contact friction force", "contact", "N", 1.0),
        ("Joint friction force", "jointfric", "N", 1.0),
        ("Joint friction moment", "jointfric", "N·m", 1.0),
        ("Joint stop force / torque", "stop", "N or N·m", 1.0),
        ("Gear, rack or coupling load", "coupling", "N or N·m", 1.0),
    ],
    "Momentum / Energy / Power": [
        ("Translational momentum", "part", "kg·m/s", 1.0),
        ("Angular momentum (about COM)", "part", "kg·m²/s", 1.0),
        ("Total kinetic energy", "energy", "J", 1.0),
        ("Translational kinetic energy", "energy", "J", 1.0),
        ("Angular kinetic energy", "energy", "J", 1.0),
        ("Potential energy change", "energy", "J", 1.0),
        ("Motor power", "motor", "W", 1.0),
    ],
    "Orientation": [
        ("Euler angles", "part", "deg", 1.0),
        ("Yaw / pitch / roll", "part", "deg", 1.0),
        ("Bryant angles", "part", "deg", 1.0),
        ("Rodrigues parameters", "part", "-", 1.0),
        ("Projection angles", "part", "deg", 1.0),
    ],
    "Motor sizing": [
        ("Reflected load inertia / mass", "motor", "kg·m² or kg", 1.0),
    ],
}


def _mats(res, i): return np.array([quat_to_mat(q) for q in res.q[:, i]])


def relative_motion(res, part, p_world, ref=None, q_world=None):
    """Motion of a point of 'part' as seen by an observer fixed to part 'ref', in the axes of that part (they equal the world
    axes at the start). Position from the point of 'ref' that sits at q_world at the start. Returns pos, vel, acc, w, alpha, A."""
    i = res.body(part); p, v, a = res.point_kinematics(part, p_world); w, al, A = res.w[:, i], res.alpha[:, i], _mats(res, i)
    if ref is None: return p, v, a, w, al, A
    j = res.body(ref); q, vq, aq = res.point_kinematics(ref, res.r[0, j] if q_world is None else q_world); W, L, B = res.w[:, j], res.alpha[:, j], _mats(res, j)
    X = np.cross; to = lambda x: np.einsum("tji,tj->ti", B, x)
    d = p - q; vr = v - vq - X(W, d); ar = a - aq - X(L, d) - X(W, X(W, d)) - 2 * X(W, vr)
    return to(d), to(vr), to(ar), to(w - W), to(al - L - X(W, w)), np.einsum("tji,tjk->tik", B, A)


def orientation(name, A):
    """Three curves from rotation matrices (T,3,3) part to reference, all zero at the start pose. Euler, yaw/pitch/roll and Bryant sequences from
    the SolidWorks help. For the other two the help gives no formula: Rodrigues = axis * tan(angle / 2); projection angle about an
    axis = angle of the next axis of the part (X-Y, Y-Z, Z-X), seen along that axis. Both are own choices."""
    at = np.arctan2; clip = lambda x: np.clip(x, -1.0, 1.0)
    if name == "Rodrigues parameters":
        s = 1 + np.trace(A, axis1=1, axis2=2); g = np.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], 1)
        return np.where(s[:, None] > 1e-9, g / np.maximum(s, 1e-300)[:, None], np.nan)                     # infinite at a half turn
    if name == "Projection angles": y = at(A[:, 2, 1], A[:, 1, 1]), at(A[:, 0, 2], A[:, 2, 2]), at(A[:, 1, 0], A[:, 0, 0])
    elif name == "Euler angles":                                                                           # A = Rz(psi) Rx(theta) Rz(phi)
        s = np.hypot(A[:, 0, 2], A[:, 1, 2]); flat = s < 1e-7                                              # only psi +- phi is defined there: phi = 0
        y = np.where(flat, at(A[:, 1, 0], A[:, 0, 0]), at(A[:, 0, 2], -A[:, 1, 2])), at(s, A[:, 2, 2]), np.where(flat, 0.0, at(A[:, 2, 0], A[:, 2, 1]))
    elif name == "Yaw / pitch / roll":                                                                     # A = Rz(yaw) Ry(-pitch) Rx(roll)
        flat = np.hypot(A[:, 0, 0], A[:, 1, 0]) < 1e-7
        y = np.where(flat, at(-A[:, 0, 1], A[:, 1, 1]), at(A[:, 1, 0], A[:, 0, 0])), np.arcsin(clip(A[:, 2, 0])), np.where(flat, 0.0, at(A[:, 2, 1], A[:, 2, 2]))
    else:                                                                                                  # A = Rx(1) Ry(2) Rz(3)
        flat = np.hypot(A[:, 0, 0], A[:, 0, 1]) < 1e-7
        y = np.where(flat, at(A[:, 2, 1], A[:, 1, 1]), at(-A[:, 1, 2], A[:, 2, 2])), np.arcsin(clip(A[:, 0, 2])), np.where(flat, 0.0, at(-A[:, 0, 1], A[:, 0, 0]))
    return np.degrees(np.stack(y, 1))


def _comp(arr, comp):
    if arr.ndim == 1:
        return arr
    if comp == "Magnitude": return np.linalg.norm(arr, axis=1)
    return arr[:, "XYZ".index(comp)]


SENSOR_VALUES = ("largest", "smallest", "average", "root mean square", "last value", "value at a time")
ALERTS = ("above", "below", "between", "not between")


UNIT = {"mm": 1.0, "m": 1e-3, "in": 1 / 25.4, "N": 1.0, "kN": 1e-3, "lbf": 1 / 4.4482216152605, "N·m": 1.0, "N·mm": 1e3, "lbf·in": 1 / (4.4482216152605 * 0.0254),
        "deg": 1.0, "rad": math.pi / 180, "rad/s": 1.0, "deg/s": 180 / math.pi, "rpm": 30 / math.pi}      # per mm, N, N·m, deg, rad/s. Inch and pound-force: NIST SP 811
CHOICES = {"length": ("mm", "m", "in"), "force": ("N", "kN", "lbf"), "moment": ("N·m", "N·mm", "lbf·in"), "angle": ("deg", "rad"), "angular speed": ("rad/s", "deg/s", "rpm")}


def in_units(units, unit):
    """(factor, name) that turns a value in the unit of evaluate() into the chosen units. Energy, power, momentum, mass and inertia stay in SI."""
    kind = {"mm": "length", "mm/s": "length", "mm/s²": "length", "N": "force", "N·m": "moment", "deg": "angle", "rad/s": "angular speed", "rad/s²": "angular speed"}.get(unit)
    if kind is None: return 1.0, unit
    u = units.get(kind, UNITS[kind])
    if unit == "rad/s²": u = "rad/s" if u == "rad/s" else "deg/s"; return UNIT[u], u + "²"         # no rpm per second
    return UNIT[u], u + (unit[2:] if kind == "length" else "")


def curve(res, project, c):
    """The curve in the units chosen for the study."""
    t, y, lab = raw_curve(res, project, c); i = lab.rfind("(")
    if i < 0 or not lab.endswith(")"): return t, y, lab
    k, u = in_units(project.scene.settings["units"], lab[i + 1:-1]); return t, np.asarray(y, float) * k, f"{lab[:i]}({u})"


def raw_curve(res, project, c):
    """(t, y, label) of a stored curve: dict(category, name, target, comp and the optional arguments of evaluate)."""
    c = dict(c); c.pop("right", None); return evaluate(res, project, c.pop("category"), c.pop("name"), c.pop("target"), c.pop("comp", "Magnitude"), **c)


def sensor(res, project, s):
    """(value, alert, label). The average and the root mean square are over time (trapezoid rule). A curve without a value somewhere raises ValueError."""
    t, y, lab = curve(res, project, s.curve); y = np.asarray(y, float); T = t[-1] - t[0]
    if not np.isfinite(y).all(): raise ValueError(f"{lab} has no value at t = {t[~np.isfinite(y)][0]:.4g} s")
    mean = lambda q: float((np.diff(t) * (q[1:] + q[:-1]) / 2).sum() / T) if T > 0 else float(q[0])
    if s.what == "value at a time":
        if not t[0] - 1e-12 <= s.at <= t[-1] + 1e-12: raise ValueError(f"the run ends at t = {t[-1]:.4g} s, before the time of the sensor")
        v = float(np.interp(s.at, t, y))
    else: v = {"largest": lambda: float(y.max()), "smallest": lambda: float(y.min()), "average": lambda: mean(y), "root mean square": lambda: mean(y * y) ** 0.5, "last value": lambda: float(y[-1])}[s.what]()
    inside = s.low <= v <= s.high
    return v, {"": False, "above": v > s.low, "below": v < s.high, "between": inside, "not between": not inside}[s.alert], lab


def in_axes(res, project, axes, y, ref=None):
    """World vectors y(t) (or, with ref, vectors in the axes of that part) in the axes of a coordinate system. Also its origin over time."""
    c = next((c for c in project.scene.csys if c.name == axes), None)
    if c is None: raise ValueError(f"there is no coordinate system '{axes}'")
    E = c.axes(); n = len(res.t); own = c.part != GROUND; B = _mats(res, res.body(c.part)) @ E if own else np.tile(E, (n, 1, 1))
    if ref: y = np.einsum("tij,tj->ti", _mats(res, res.body(ref)), y)
    return np.einsum("tji,tj->ti", B, y), (res.point_kinematics(c.part, c.origin)[0] if own else np.tile(np.array(c.origin, float), (n, 1)))


def evaluate(res: RunResult, project, category: str, name: str, target: str, comp: str = "Magnitude",
             point_world=None, frame: str = "world", ref=None, ref_point=None, corner=None, axes=None):
    """Returns (t, y, label). project supplies masses and inertias (project.scene.part). ref: part the motion is seen from, ref_point: its
    point (world, start pose). axes: name of an own coordinate system for the components (a position then counts from its origin). corner = (part or None for ground, point): corner of the angle from 3 points."""
    entry = next(e for e in CATALOG[category] if e[0] == name)
    scale, unit = entry[3], entry[2]
    t = res.t
    lab = f"{name} {comp if entry[1] != 'motor' and name != 'Motor force / torque' else ''}".strip()
    if entry[1] == "part":
        i = res.body(target)
        p = project.scene.part(target) if target in [x.name for x in project.scene.parts] else None
        pw = res.r[0, i] if point_world is None else np.asarray(point_world, float)
        rel = f" seen from {ref}" if ref else ""
        if name in SPECIAL and name not in KINEMATIC:
            return t, orientation(name, relative_motion(res, target, pw, ref)[5])[:, SPECIAL[name].index(comp)], f"{name}: {comp} [{target}]{rel}" + ("" if unit == "-" else f" ({unit})")
        if name == "Angle from 3 points":
            fix = lambda n, x: np.tile(np.asarray(x, float), (len(t), 1)) if n is None else res.point_kinematics(n, x)[0]
            if corner is None or ref_point is None: raise ValueError("this angle needs three points")
            c = fix(*corner); a = fix(target, pw) - c; b = fix(ref, ref_point) - c
            if min(np.linalg.norm(a, axis=1).min(), np.linalg.norm(b, axis=1).min()) < 1e-9: raise ValueError("a point lies on the corner point; the angle is undefined")
            return t, np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))), f"Angle {target} - {corner[0] or 'ground'} - {ref or 'ground'} (deg)"
        pos, vel, acc, w, al, _ = relative_motion(res, target, pw, ref, ref_point)
        if comp in ("Radial", "Tangential", "Normal"):
            d, y = (pos, vel) if comp == "Radial" else (vel, acc); L = np.linalg.norm(d, axis=1); ok = L > 1e-9; e = d / np.where(ok, L, 1.0)[:, None]
            y = np.linalg.norm(np.cross(e, y), axis=1) if comp == "Normal" else (e * y).sum(1)
            return t, np.where(ok, y, np.nan) * scale, f"{name} {comp.lower()} [{target}]{rel} ({unit})"      # no direction at zero distance or speed
        if name == "Position of point": y = pos
        elif name == "Linear velocity": y = vel
        elif name == "Linear acceleration": y = acc
        elif name == "Angular velocity": y = w
        elif name == "Angular acceleration": y = al
        elif name == "Translational momentum": y = p.mass * res.v[:, i]
        elif name == "Angular momentum (about COM)":
            I0 = np.array(p.inertia)
            y = np.array([quat_to_mat(q) @ I0 @ quat_to_mat(q).T @ w for q, w in zip(res.q[:, i], res.w[:, i])])
        if axes:
            o = in_axes(res, project, axes, y)[1]
            y = in_axes(res, project, axes, y - o if name == "Position of point" and ref is None else y, ref if name in KINEMATIC else None)[0]; rel += f" in {axes}"
        return t, _comp(y, comp) * scale, f"{lab} [{target}]{rel if name in KINEMATIC or axes else ''} ({unit})"
    if entry[1] == "joint":
        k = res.joint_names.index(target)
        if name == "Reaction force": y = res.joint_force[:, k] if frame == "world" else res.joint_force_local[:, k]
        else: y = res.joint_moment[:, k] if frame == "world" else res.joint_moment_local[:, k]
        if axes: y = in_axes(res, project, axes, res.joint_force[:, k] if name == "Reaction force" else res.joint_moment[:, k])[0]
        return t, _comp(y, comp), f"{lab} [{target}]{f' in {axes}' if axes else ''} ({unit})"
    if entry[1] == "stop":
        s = res.stop_effort.get(target, {}); k = "slide" if "slide" in s and (comp == "Travel" or "turn" not in s) else "turn"
        return t, s[k], f"{lab} [{target}] ({'N' if k == 'slide' else 'N·m'})"
    if entry[1] == "jointfric":
        y = (res.friction_force if name.endswith("force") else res.friction_moment)[target]
        if axes: y = in_axes(res, project, axes, y)[0]
        return t, _comp(y, comp), f"{lab} [{target}]{f' in {axes}' if axes else ''} ({unit})"
    if entry[1] == "contact":                               # target 'A | B': force on A from B
        a, b = target.split(" | ")
        src = res.friction_force if name == "Contact friction force" else res.contact_force
        y = src[target] if target in src else -src[f"{b} | {a}"]
        if axes: y = in_axes(res, project, axes, y)[0]
        return t, _comp(y, comp), f"{lab} on {a} from {b}{f' in {axes}' if axes else ''} (N)"
    if entry[1] == "motion":
        lin = project.scene.joint(target).kind in LINEAR
        return t, res.joint_motion[target] * (1e3 if lin else 180 / np.pi), f"Joint {'travel' if lin else 'angle'} [{target}] ({'mm' if lin else 'deg'})"
    if entry[1] == "coupling":
        c = next(c for c in project.scene.couplings if c.name == target)
        if c.kind in ("gear", "rack"): return t, res.coupling_effort[target], f"Tangential tooth force [{target}] (N)"
        lin = project.scene.joint(c.joint_b).kind in LINEAR
        return t, res.coupling_effort[target], f"{'Force' if lin else 'Torque'} on driven part [{target}] ({'N' if lin else 'N·m'})"
    if entry[1] == "motor":
        y = res.motor_effort[target]
        if name.startswith("Reflected"):
            lin = project.scene.joint(target).kind in LINEAR
            return t, res.reflected[target], f"Reflected load {'mass' if lin else 'inertia'} [{target}] ({'kg' if lin else 'kg·m²'})"
        if name == "Motor power":
            return t, res.motor_power[target], f"Motor power [{target}] (W)"
        lin = project.scene.joint(target).kind in LINEAR
        return t, y, f"Motor {'force' if lin else 'torque'} [{target}] ({'N' if lin else 'N·m'})"
    y = np.zeros(len(t))
    for p in project.scene.parts:
        if p.fixed or target not in ("", ALL, p.name): continue
        i = res.body(p.name)
        if name == "Potential energy change": y -= p.mass * (res.r[:, i] - res.r[0, i]) @ np.asarray(res.gravity)
        if name in ("Total kinetic energy", "Translational kinetic energy"): y += 0.5 * p.mass * (res.v[:, i] ** 2).sum(1)
        if name in ("Total kinetic energy", "Angular kinetic energy"):
            wl = np.einsum("tji,tj->ti", _mats(res, i), res.w[:, i]); y += 0.5 * np.einsum("ti,ij,tj->t", wl, np.array(p.inertia), wl)
    return t, y, f"{name} [{target or ALL}] (J)"
