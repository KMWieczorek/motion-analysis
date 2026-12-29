"""Engine-independent description of a motion study (SI units: m, kg, s, N, rad)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, replace

import numpy as np

from .functions import Linear, Harmonic, Data, Smoothstep, Expression, Constant, Function

GROUND = "ground"
JOINT_KINDS = ("revolute", "prismatic", "cylindrical", "spherical", "fixed")
MOTOR_KINDS = ("constant", "oscillating", "distance", "data", "expression")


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
    # data: t, y, method ; expression: text   (displacement in rad for revolute, m for prismatic)
    params: dict = field(default_factory=dict)

    def function(self) -> Function:
        p = self.params
        if self.kind == "constant": return Linear(p.get("speed", 0.0))
        if self.kind == "oscillating": return Harmonic(p.get("amplitude", 0.0), p.get("freq_hz", 1.0), p.get("phase", 0.0), p.get("offset", 0.0))
        if self.kind == "distance": return Smoothstep(p.get("displacement", 0.0), p.get("start", 0.0), p.get("duration", 1.0))
        if self.kind == "data": return Data(p["t"], p["y"], p.get("method", "akima"))
        if self.kind == "expression": return Expression(p["text"])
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


@dataclass
class ForceDef:
    name: str
    kind: str                           # 'gravity', 'spring', 'applied', 'contact'
    params: dict = field(default_factory=dict)
    # gravity: g=[gx,gy,gz]
    # spring: a, point_a, b, point_b (world at t0), k, c, free_length (None -> initial length), k_exp, c_exp
    # applied: part, point, direction, magnitude (function dict), torque(bool), frame
    # contact: parts (list of names) or group_a / group_b, k, exp, cmax, dmax, mu_s, mu_d, v_s, v_d


@dataclass
class Scene:
    step_path: str = ""
    parts: list[PartDef] = field(default_factory=list)
    joints: list[JointDef] = field(default_factory=list)
    forces: list[ForceDef] = field(default_factory=list)
    t_end: float = 2.0
    dt: float = 0.01
    collision: dict = field(default_factory=dict)   # part name -> {'v','f'} closed mesh, world axes at t0, origin at COM. Rebuilt from CAD, not saved.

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
        sc = Scene(d["step_path"], [PartDef(**p) for p in d["parts"]], [], [ForceDef(**f) for f in d["forces"]], d["t_end"], d["dt"])
        for j in d["joints"]:
            m = j.pop("motor")
            sc.joints.append(JointDef(**j, motor=MotorDef(**m) if m else None))
        return sc
