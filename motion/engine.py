"""Engine interface. The GUI and the scene only talk to `Engine.run`; another dynamics engine
(for example Project Chrono) is added by subclassing Engine and returning a RunResult."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .core import Model, Gravity, SpringDamper, AppliedForce, quat_to_mat, quat_from_mat
from .scene import Scene, GROUND


@dataclass
class RunResult:
    """Engine-independent results. T frames, N bodies (index 0 = ground), J joints. SI units."""
    t: np.ndarray
    body_names: list[str]
    r: np.ndarray                 # (T,N,3) centre of mass
    q: np.ndarray                 # (T,N,4) w,x,y,z body->world
    v: np.ndarray
    w: np.ndarray
    a: np.ndarray                 # linear acceleration of the centre of mass
    alpha: np.ndarray
    joint_names: list[str]
    joint_force: np.ndarray       # (T,J,3) force on part b from the joint, world axes
    joint_moment: np.ndarray      # (T,J,3) moment on part b about the joint point, world axes
    joint_force_local: np.ndarray # same in the joint frame (x=f_i, y=g_i, z=axis)
    joint_moment_local: np.ndarray
    motor_effort: dict            # joint name -> (T,) torque (N m) or force (N) the motor applies to part b
    ke: np.ndarray
    pe: np.ndarray
    constraint_residual: np.ndarray
    dof: int = 0
    redundant: int = 0
    initial_residual: float = 0.0
    r0: np.ndarray | None = None  # initial COM (for display transforms)
    engine: str = ""
    warnings: list[str] = field(default_factory=list)
    gravity: tuple = (0.0, 0.0, 0.0)
    redundancy: dict = field(default_factory=dict)    # joint name -> (rows dropped, rows) : reaction set to zero
    motor_power: dict = field(default_factory=dict)   # joint name -> (T,) W, effort x relative rate

    def body(self, name): return self.body_names.index(name)

    def point_kinematics(self, name, p_world0):
        """Position, velocity, acceleration of the body point that sits at p_world0 at t=0."""
        i = self.body(name)
        A0 = quat_to_mat(self.q[0, i])
        s_loc = A0.T @ (np.asarray(p_world0, float) - self.r[0, i])
        pos, vel, acc = [], [], []
        for k in range(len(self.t)):
            A = quat_to_mat(self.q[k, i]); s = A @ s_loc
            w, al = self.w[k, i], self.alpha[k, i]
            pos.append(self.r[k, i] + s)
            vel.append(self.v[k, i] + np.cross(w, s))
            acc.append(self.a[k, i] + np.cross(al, s) + np.cross(w, np.cross(w, s)))
        return np.array(pos), np.array(vel), np.array(acc)


class Engine(ABC):
    name = "engine"

    @abstractmethod
    def run(self, scene: Scene, t_end: float, dt: float, progress=None) -> RunResult:
        """progress(t, t_end) -> True to cancel."""


class NativeEngine(Engine):
    name = "native (Lagrange multiplier DAE, DOP853)"


    def build_model(self, scene: Scene) -> Model:
        M = Model()
        for p in scene.parts:
            M.add_body(p.name, p.mass, np.array(p.inertia), r=p.com, v=p.initial_velocity,
                       w=p.initial_angular_velocity, fixed=p.fixed)
        def body(n): return M.ground if n == GROUND else M.body(n)
        self.joint_map = {}
        for j in scene.joints:
            a, b = body(j.a), body(j.b)
            mo = j.motor.function() if j.motor else None
            if j.kind == "revolute": jt = M.add_revolute(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "prismatic": jt = M.add_prismatic(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "cylindrical": jt = M.add_cylindrical(j.name, a, b, j.point, j.axis)
            elif j.kind == "spherical": jt = M.add_spherical(j.name, a, b, j.point)
            elif j.kind == "fixed": jt = M.add_fixed(j.name, a, b, j.point)
            else: raise ValueError(j.kind)
            if mo is not None and j.kind not in ("revolute", "prismatic"):
                raise ValueError(f"motor not supported on {j.kind} joints")
            self.joint_map[j.name] = jt
        self.gravity = (0.0, 0.0, 0.0)
        for f in scene.forces:
            p = f.params
            if f.kind == "gravity":
                self.gravity = tuple(p["g"]); M.add_force(Gravity(p["g"]))
            elif f.kind == "spring":
                a, b = body(p["a"]), body(p["b"])
                pa, pb = np.array(p["point_a"], float), np.array(p["point_b"], float)
                L0 = p.get("free_length")
                if L0 is None: L0 = float(np.linalg.norm(pb - pa))
                M.add_force(SpringDamper(a.index, a.local_point(pa), b.index, b.local_point(pb), k=p.get("k", 0.0),
                                         c=p.get("c", 0.0), L0=L0, k_exp=p.get("k_exp", 1.0), c_exp=p.get("c_exp", 1.0)))
            elif f.kind == "applied":
                from .functions import Linear, Constant
                b = body(p["part"])
                fn = Constant(p.get("magnitude", 0.0))
                M.add_force(AppliedForce(b.index, p["direction"], fn, b.local_point(p["point"]), p.get("frame", "world"), p.get("torque", False)))
            else:
                raise ValueError(f.kind)
        return M

    def run(self, scene, t_end, dt, progress=None):
        M = self.build_model(scene)
        dof, red = M.dof()
        rep = M.redundancy_report()
        res = M.simulate(t_end, dt, callback=progress)
        T, N = len(res.frames), len(M.bodies)
        r = np.array([f.S.r for f in res.frames]); q = np.array([f.S.q for f in res.frames])
        v = np.array([f.S.v for f in res.frames]); w = np.array([f.S.w for f in res.frames])
        a = np.array([f.a for f in res.frames]); al = np.array([f.alpha for f in res.frames])
        names = [b.name for b in M.bodies]
        jn = [j.name for j in scene.joints]
        F = np.zeros((T, len(jn), 3)); Mo = np.zeros_like(F); Fl = np.zeros_like(F); Ml = np.zeros_like(F)
        eff = {}; pw = {}
        for k, j in enumerate(scene.joints):
            jt = self.joint_map[j.name]
            F[:, k], Mo[:, k] = res.joint_reaction(jt)
            Fl[:, k], Ml[:, k] = res.joint_reaction(jt, "joint")
            if jt.driver is not None:
                eff[j.name] = res.driver_effort(jt)
                rate = []
                for f in res.frames:
                    h = f.S.A[jt.i] @ jt.axis_i
                    if jt.kind == "revolute":
                        rate.append((f.S.w[jt.j] - f.S.w[jt.i]) @ h)
                    else:
                        pj = lambda S: S.r[jt.j] + S.A[jt.j] @ jt.s_j
                        vj = f.S.v[jt.j] + np.cross(f.S.w[jt.j], f.S.A[jt.j] @ jt.s_j)
                        vi = f.S.v[jt.i] + np.cross(f.S.w[jt.i], f.S.A[jt.i] @ jt.s_i)
                        rate.append((vj - vi) @ h)
                pw[j.name] = eff[j.name] * np.array(rate)
        out = RunResult(np.array([f.t for f in res.frames]), names, r, q, v, w, a, al, jn, F, Mo, Fl, Ml, eff,
                        res.kinetic_energy(), res.potential_energy(self.gravity), res.constraint_residual(),
                        dof, red, res.initial_residual, r[0].copy() if T else None, self.name, [], self.gravity)
        out.motor_power = pw; out.redundancy = rep
        if res.cancelled: out.warnings.append("Calculation cancelled; results end early.")
        if res.initial_residual > 1e-4:
            out.warnings.append(f"Joints did not match the CAD pose (max initial error {res.initial_residual*1e3:.3g} mm); parts were moved to satisfy them.")
        if red:
            out.warnings.append(f"{red} redundant constraint row(s); zero reaction assigned in: " +
                                ", ".join(f"{n} ({d} of {t} rows)" for n, (d, t) in rep.items()))
        return out
