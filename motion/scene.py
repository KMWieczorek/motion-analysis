"""Engine-independent description of a motion study (SI units: m, kg, s, N, rad)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from dataclasses import dataclass, field, asdict, replace

import numpy as np

from .functions import Linear, Harmonic, Data, Smoothstep, Constant, Function, CamTable, CamRise, Segments, Step, Cyclic, Integral

from .expressions import Expression

GROUND = "ground"
JOINT_KINDS = ("revolute", "prismatic", "cylindrical", "spherical", "fixed", "universal", "screw", "planar",
               "inplane", "inline", "parallel", "perpendicular", "angle", "distance", "path", "curve")
MOTOR_JOINTS = ("revolute", "prismatic", "cylindrical", "screw", "path", "distance", "angle")          # rotation, except LINEAR
LINEAR = ("prismatic", "path", "distance")
COUPLING_KINDS = ("gear", "rack", "ratio", "cam")
LIMITS = {"revolute": ("turn",), "screw": ("turn",), "prismatic": ("slide",), "cylindrical": ("turn", "slide"), "path": ("slide",)}
BUSHING = {"kt": 1e7, "ct": 2e4, "kr": 1e4, "cr": 100.0}                   # N/m, N s/m, N m/rad, N m s/rad; own choice, not from a source
MOTOR_KINDS = ("constant", "oscillating", "distance", "segments", "data", "expression")
FORCE_PROFILES = ("constant", "step", "harmonic", "segments", "data", "expression")
QUANTITIES = ("displacement", "velocity", "acceleration")


def table_function(kind, p) -> Function:
    """segments: rows [[end x, value, type]...], x0, y0. data: t, y, method. expression: text. cycle: x is the cycle angle in deg, repeated
    every cycle seconds."""
    if kind == "segments": f = Segments(p["rows"], p.get("x0", 0.0), p.get("y0", 0.0), p.get("types"), p.get("unit", 1.0))
    elif kind == "data": f = Data(p["t"], p["y"], p.get("method", "akima"))
    else: f = Expression(p["text"], "cycle" if p.get("cycle") else "t")
    return Cyclic(f, p["cycle"]) if p.get("cycle") else f


def force_function(x) -> Function:
    """magnitude of an applied force: number, or dict(kind=..., ...) with the force in N or N m."""
    if not isinstance(x, dict): return Constant(x)
    k = x["kind"]
    if k == "constant": return Constant(x["value"])
    if k == "step": return Step(x["initial"], x["final"], x["start"], x["end"])
    if k == "harmonic": return Harmonic(x["amplitude"], x["freq_hz"], x.get("phase", 0.0), x.get("average", 0.0))
    return table_function(k, x)


def save_function(name, use, kind, params):
    """Function file of this program: a motor or force profile for use in other studies. use: 'force', 'rotation' or 'travel'."""
    json.dump(dict(format="motion-function", version=1, use=use, kind=kind, params=params), open(name, "w", encoding="utf-8"), indent=1)


def load_function(name, use):
    if str(name).lower().endswith(".sldfnc"): raise ValueError("the format of SolidWorks function files is not published. Export the points as .csv and load those as data points")
    try: d = json.load(open(name, encoding="utf-8"))
    except (ValueError, UnicodeDecodeError): d = None
    if not isinstance(d, dict) or d.get("format") != "motion-function": raise ValueError("this is not a function file of this program")
    if d["version"] != 1: raise ValueError("this function file was written by a newer version of the program")
    if d["use"] != use: raise ValueError(f"this function was saved for a {d['use']}, not for a {use}")
    (force_function(dict(kind=d["kind"], **d["params"])) if use == "force" else MotorDef(d["kind"], d["params"]).function()).value(0.0); return d["kind"], d["params"]


@dataclass
class PartDef:
    name: str
    density: float = 7850.0            # kg/m^3 (default steel)
    fixed: bool = False
    mass: float = 0.0                  # filled from geometry x density
    com: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    inertia: list = field(default_factory=lambda: [[1e-6, 0, 0], [0, 1e-6, 0], [0, 0, 1e-6]])   # global axes, about com
    initial_velocity: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    initial_angular_velocity: list = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class MotorDef:
    kind: str = "constant"
    # constant: speed ; oscillating: amplitude, freq_hz, phase, offset ; distance: displacement, start, duration
    # segments, data, expression: see table_function; quantity: displacement (rad or m), velocity or acceleration
    params: dict = field(default_factory=dict)

    def function(self) -> Function:
        p = self.params
        if self.kind == "constant": return Linear(p.get("speed", 0.0))
        if self.kind == "oscillating": return Harmonic(p.get("amplitude", 0.0), p.get("freq_hz", 1.0), p.get("phase", 0.0), p.get("offset", 0.0))
        if self.kind == "distance": return Smoothstep(p.get("displacement", 0.0), p.get("start", 0.0), p.get("duration", 1.0))
        if self.kind in ("segments", "data", "expression"):
            f = table_function(self.kind, p)
            if getattr(getattr(f, "f", f), "refs", None): return f                 # follows results: mates.Follower
            n = QUANTITIES.index(p.get("quantity", "displacement"))
            if n == 0 and p.get("cycle") and abs(f.f.value(360.0) - f.f.value(0.0)) > 1e-9: raise ValueError("motor: a displacement over the cycle angle must end at the value it starts with")
            return Integral(f, n) if n else f
        raise ValueError(self.kind)


@dataclass
class JointDef:
    name: str
    kind: str
    a: str                              # reference part name or GROUND
    b: str                              # second part; reactions are reported on this part
    point: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    axis: list = field(default_factory=lambda: [0.0, 0.0, 1.0])
    motor: MotorDef | None = None
    axis2: list | None = None           # universal: shaft B; perpendicular, angle: axis on part B
    lead: float = 0.0                   # screw: advance per turn (m), positive = right-hand thread
    bushing: dict | None = None         # kt, ct, kr, cr, ft, fr: flexible joint, see Model._add_joint
    friction: dict | None = None        # mu and the dimensions in friction.FIELDS (m)
    point2: list | None = None          # distance: point on part B
    path2: dict | None = None           # curve joints: curve on part B; path is the curve on part A. The curves always touch
    path: dict | None = None            # points [[x, y, z], ...] on part A (world, start pose), closed, follow, up (direction or None)
    limits: dict | None = None          # turn: [lo, hi] (rad), slide: [lo, hi] (m), from the start pose, None = open; e: bounce. See LIMITS


@dataclass
class CouplingDef:
    """Relation between the motions of two joints. joint_a drives, joint_b is driven (both ways transmit load).
    gear: z1, z2, internal, pressure_angle (rad). rack: radius, pressure_angle, flip (joint_a pinion, joint_b rack).
    ratio: ratio (SI: rad or m of b per rad or m of a). cam: table = [[deg, lift]...], or lift, rise, dwell, fall, start (rad, m)."""
    name: str
    kind: str
    joint_a: str
    joint_b: str
    params: dict = field(default_factory=dict)

    def function(self) -> Function:
        p = self.params
        if self.kind == "ratio": return Linear(p["ratio"])
        if p.get("table"): return CamTable([r[0] for r in p["table"]], [r[1] for r in p["table"]])
        return CamRise(p["lift"], p["rise"], p["dwell"], p["fall"], p.get("start", 0.0))


@dataclass
class ForceDef:
    name: str
    kind: str                           # 'gravity', 'spring', 'torsion', 'applied', 'contact'
    params: dict = field(default_factory=dict)
    # gravity: g=[gx,gy,gz]
    # spring: a, point_a, b, point_b (world at t0), k, c, free_length (None -> initial length), k_exp, c_exp
    # spring, torsion: display = {coil_d, coils, wire_d} (m) for the 3D view only, or None = not drawn, see coil.py
    # torsion: a, b, point, axis (fixed on a), k (N m/rad^k_exp), c, free_angle (rad, turned from the start pose), k_exp, c_exp
    # applied: part, point, direction, magnitude (number or dict, see force_function), torque(bool), frame ('world', 'body', 'part': frame_part);
    #          reaction, reaction_point: part (or ground) that gets the opposite load. A force then acts along the line between the two points
    # contact: parts (list of names) or group_a / group_b, k, exp, cmax, dmax, mu_s, mu_d, v_s, v_d


@dataclass
class EventDef:
    """Task of an event-based study, see motion/events.py. SI units, points in world axes at t = 0.
    trigger: kind = time (at) | event (event, when start/end) | joint (joint, value, when above/below) | distance (part_a, point_a, part_b, point_b,
    value, when below/above) | line (part, point, direction, range, when on/off) | interference (part_a, part_b, when on/off, min_depth); delay (s).
    action: on = motor | force | joint | study; target; op = on/off/change/accelerate/stop/move; value; duration; profile."""
    name: str
    trigger: dict = field(default_factory=lambda: {"kind": "time", "at": 0.0})
    action: dict = field(default_factory=lambda: {"on": "study"})
    repeat: bool = False
    note: str = ""


@dataclass
class GroupDef:
    """Parts that move as one, see groups.py."""
    name: str
    members: list = field(default_factory=list)


@dataclass
class CsysDef:
    """Own coordinate system for plots: drawn at t = 0 in world axes, moves with `part` (or stays fixed to the ground)."""
    name: str
    part: str = GROUND
    origin: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    z: list = field(default_factory=lambda: [0.0, 0.0, 1.0])
    x: list = field(default_factory=lambda: [1.0, 0.0, 0.0])

    def axes(self):
        """Columns X, Y, Z. X is the given direction without its part along Z."""
        z = np.array(self.z, float); n = np.linalg.norm(z)
        if n == 0: raise ValueError(f"coordinate system '{self.name}': the Z direction is zero")
        z = z / n; x = np.array(self.x, float); m = np.linalg.norm(x); x = x - (x @ z) * z; n = np.linalg.norm(x)
        if n <= 1e-6 * m or m == 0: raise ValueError(f"coordinate system '{self.name}': the X direction is zero or along Z")
        x = x / n; return np.column_stack([x, np.cross(z, x), z])


@dataclass
class SensorDef:
    """One number from a result curve, checked against limits after every run. what: see quantities.SENSOR_VALUES; at: time (s) for 'value at a time'.
    alert: '' or one of quantities.ALERTS; low, high: limits in the unit of the curve ('above' uses low, 'below' uses high)."""
    name: str
    curve: dict = field(default_factory=dict)            # see quantities.curve
    what: str = "largest"
    at: float = 0.0
    alert: str = ""
    low: float = 0.0
    high: float = 0.0


ACCURACY = {"normal": 1.0, "high": 0.1, "very high": 0.01}        # factor on the tolerances of the integrators; steps of rigid contact: SUBSTEP
SUBSTEP = {"normal": 1.0, "high": 0.5, "very high": 0.25}
UNITS = {"length": "mm", "force": "N", "moment": "N·m", "angle": "deg", "angular speed": "rad/s"}


def default_settings(): return {"accuracy": "normal", "mesh_tol": 0.02, "precise": True, "live": True, "units": dict(UNITS)}       # mesh_tol: mm, distance of the contact triangles from curved faces. live: show the motion while it is calculated


def defaults_file(): return Path(os.environ.get("MOTION_SETTINGS") or Path.home() / ".motion-analysis" / "settings.json")


def save_defaults(s): f = defaults_file(); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")


def load_defaults():
    """Settings for a new study: those the user saved as defaults, else the program's own."""
    f = defaults_file(); return _settings(json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)


def _settings(d):
    s = default_settings(); u = {**s["units"], **(d or {}).get("units", {})}; return {**s, **(d or {}), "units": u}


@dataclass
class Scene:
    step_path: str = ""
    parts: list[PartDef] = field(default_factory=list)
    joints: list[JointDef] = field(default_factory=list)
    forces: list[ForceDef] = field(default_factory=list)
    t_end: float = 2.0
    dt: float = 0.01
    couplings: list[CouplingDef] = field(default_factory=list)
    flex_mode: str = "off"               # 'off', 'redundant' or 'all': which joints become bushings
    flex: dict = field(default_factory=lambda: dict(BUSHING))
    events: list[EventDef] = field(default_factory=list)
    groups: list[GroupDef] = field(default_factory=list)
    csys: list[CsysDef] = field(default_factory=list)
    sensors: list[SensorDef] = field(default_factory=list)
    settings: dict = field(default_factory=default_settings)
    curves: list = field(default_factory=list)       # curves of the plot, see quantities.curve
    collision: dict = field(default_factory=dict)   # part name -> {'v','f'} closed mesh, world axes at t0, origin at COM. Rebuilt from CAD, not saved.

    def joint(self, name): return next(j for j in self.joints if j.name == name)
    def part(self, name): return next(p for p in self.parts if p.name == name)

    def to_json(self):
        def enc(o):
            if isinstance(o, np.ndarray): return o.tolist()
            raise TypeError(type(o))
        d = asdict(replace(self, collision={}))
        del d["collision"]
        return json.dumps(d, default=enc, indent=1)

    @staticmethod
    def from_json(text):
        d = json.loads(text)
        sc = Scene(d["step_path"], [PartDef(**p) for p in d["parts"]], [], [ForceDef(**f) for f in d["forces"]], d["t_end"], d["dt"],
                   [CouplingDef(**c) for c in d.get("couplings", [])], d.get("flex_mode", "off"), d.get("flex", dict(BUSHING)), [EventDef(**e) for e in d.get("events", [])], [GroupDef(**g) for g in d.get("groups", [])], [CsysDef(**c) for c in d.get("csys", [])], [SensorDef(**c) for c in d.get("sensors", [])], _settings(d.get("settings")), d.get("curves", []))
        for j in d["joints"]:
            m = j.pop("motor")
            sc.joints.append(JointDef(**j, motor=MotorDef(**m) if m else None))
        return sc
