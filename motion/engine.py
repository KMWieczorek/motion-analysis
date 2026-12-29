"""Engine interface. The GUI and the scene only talk to `Engine.run`; another dynamics engine
(for example Project Chrono) is added by subclassing Engine and returning a RunResult."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .core import Model, Gravity, SpringDamper, AppliedForce, quat_to_mat, quat_from_mat
from .scene import Scene, GROUND, MOTOR_JOINTS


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
    contact_force: dict = field(default_factory=dict)  # 'A | B' -> (T,3) force on A from the contact pair, world axes
    coupling_effort: dict = field(default_factory=dict)  # coupling name -> (T,) tooth force (gear, rack) or effort on the driven part
    joint_motion: dict = field(default_factory=dict)  # joint name -> (T,) rad (revolute, cylindrical, screw) or m (prismatic) from the start pose
    joint_point: np.ndarray | None = None  # (T,J,3) where each joint reaction acts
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
    name = "native (Lagrange multiplier DAE)"

    def build_model(self, scene: Scene) -> Model:
        soft = set()
        if scene.flex_mode == "all": soft = {j.name for j in scene.joints}
        elif scene.flex_mode == "redundant":
            soft = set(self._build(scene, set(), False).redundancy_report()) & {j.name for j in scene.joints}
        return self._build(scene, soft)

    def _build(self, scene, soft, forces=True) -> Model:
        M = Model()
        for p in scene.parts:
            M.add_body(p.name, p.mass, np.array(p.inertia), r=p.com, v=p.initial_velocity,
                       w=p.initial_angular_velocity, fixed=p.fixed)
        def body(n): return M.ground if n == GROUND else M.body(n)
        self.joint_map = {}; self.contacts = []; cache = {}
        for j in scene.joints:
            a, b = body(j.a), body(j.b)
            mo = j.motor.function() if j.motor else None
            if mo is not None and j.kind not in MOTOR_JOINTS: raise ValueError(f"motor not supported on {j.kind} joints")
            fx = j.bushing or (scene.flex if j.name in soft else None)
            M.flex = (fx["kt"], fx["ct"], fx["kr"], fx["cr"]) if fx else None
            if j.kind == "revolute": jt = M.add_revolute(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "prismatic": jt = M.add_prismatic(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "cylindrical": jt = M.add_cylindrical(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "spherical": jt = M.add_spherical(j.name, a, b, j.point)
            elif j.kind == "fixed": jt = M.add_fixed(j.name, a, b, j.point)
            elif j.kind == "universal": jt = M.add_universal(j.name, a, b, j.point, j.axis, j.axis2 or j.axis)
            elif j.kind == "screw": jt = M.add_screw(j.name, a, b, j.point, j.axis, j.lead, motor=mo)
            else: jt = M.add_primitive(j.name, j.kind, a, b, j.point, j.axis, j.axis2)
            self.joint_map[j.name] = jt
        M.flex = None
        for c in scene.couplings:
            try: ja, jb = self.joint_map[c.joint_a], self.joint_map[c.joint_b]
            except KeyError as ex: raise ValueError(f"coupling '{c.name}': joint {ex} does not exist")
            p = c.params
            if c.kind == "gear": jt = M.add_gear(c.name, ja, jb, p["z1"], p["z2"], p.get("internal", False), p.get("pressure_angle", 0.0))
            elif c.kind == "rack": jt = M.add_rack(c.name, ja, jb, p["radius"], p.get("pressure_angle", 0.0), p.get("flip", False))
            else: jt = M.add_coupler(c.name, ja, jb, c.function())
            self.joint_map[c.name] = jt
        if not forces: return M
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
            elif f.kind == "contact":
                from .contact import ContactForce, CollisionShape
                names = p.get("parts")
                ga, gb = p.get("group_a"), p.get("group_b")
                if ga is None: ga = gb = names
                pairs, seen = [], set()
                for a in ga:
                    for b in gb:
                        if a == b: continue
                        key = frozenset((a, b))
                        if key in seen: continue
                        seen.add(key); ba, bb = body(a), body(b)
                        if ba.fixed and bb.fixed: continue
                        pairs.append((ba.index, bb.index))
                if not pairs: raise ValueError(f"contact '{f.name}' has no pair with a moving part")
                shapes = {}
                for i in {x for pr in pairs for x in pr}:
                    n = M.bodies[i].name
                    if n not in scene.collision: raise ValueError(f"no collision geometry for part '{n}'")
                    if n not in cache: cache[n] = CollisionShape(scene.collision[n]["v"], scene.collision[n]["f"], n)
                    shapes[i] = cache[n]
                cf = ContactForce(shapes, pairs, k=p.get("k", 1e6), exp=p.get("exp", 1.5), cmax=p.get("cmax", 50.0), dmax=p.get("dmax", 1e-4),
                                  mu_s=p.get("mu_s", 0.3), mu_d=p.get("mu_d", 0.25), v_s=p.get("v_s", 1e-4), v_d=p.get("v_d", 1e-2))
                M.add_force(cf); self.contacts.append(cf)
            else:
                raise ValueError(f.kind)
        return M

    def run(self, scene, t_end, dt, progress=None):
        M = self.build_model(scene)
        dof, red = M.dof()
        rep = M.redundancy_report()
        snaps = []
        def cb(t, te):
            snaps.append([c.snapshot() for c in self.contacts])
            return progress(t, te) if progress else False
        if self.contacts:                       # stiff: implicit integrator, steps short enough not to miss a contact
            res = M.simulate_stiff(t_end, dt, callback=cb, step_limit=lambda S, a, al: min(c.max_step(S, a, al) for c in self.contacts))
        elif any(j.flex for j in M.joints):
            res = M.simulate_stiff(t_end, dt, rtol=1e-6, atol=1e-9, jac_step=1e-7, callback=cb)
        else:
            res = M.simulate(t_end, dt, callback=cb)
        T, N = len(res.frames), len(M.bodies)
        r = np.array([f.S.r for f in res.frames]); q = np.array([f.S.q for f in res.frames])
        v = np.array([f.S.v for f in res.frames]); w = np.array([f.S.w for f in res.frames])
        a = np.array([f.a for f in res.frames]); al = np.array([f.alpha for f in res.frames])
        names = [b.name for b in M.bodies]
        jn = [j.name for j in scene.joints] + [c.name for c in scene.couplings if c.kind in ("gear", "rack")]
        F = np.zeros((T, len(jn), 3)); Mo = np.zeros_like(F); Fl = np.zeros_like(F); Ml = np.zeros_like(F)
        eff = {}; pw = {}
        pts = np.zeros_like(F); motion = {}
        for k, name in enumerate(jn):
            jt = self.joint_map[name]
            if jt.kind in ("gear", "rack"): pts[:, k] = [jt.constraints[0].point(f.S) for f in res.frames]
            else: pts[:, k] = res.position(jt.j, jt.s_j)
            F[:, k], Mo[:, k] = res.joint_reaction(jt)
            Fl[:, k], Ml[:, k] = res.joint_reaction(jt, "joint") if jt.axis_i is not None else (F[:, k], Mo[:, k])
            if jt.kind in MOTOR_JOINTS:
                motion[name], rate = res.joint_motion(jt)
                if jt.driver is not None:
                    eff[name] = res.driver_effort(jt); pw[name] = eff[name] * rate
        out = RunResult(np.array([f.t for f in res.frames]), names, r, q, v, w, a, al, jn, F, Mo, Fl, Ml, eff,
                        res.kinetic_energy(), res.potential_energy(self.gravity), res.constraint_residual(),
                        dof, red, res.initial_residual, r[0].copy() if T else None, self.name, [], self.gravity)
        out.joint_motion, out.joint_point = motion, pts
        out.coupling_effort = {c.name: res.coupling_effort(self.joint_map[c.name]) for c in scene.couplings}
        out.motor_power = pw; out.redundancy = rep
        for ci, cf in enumerate(self.contacts):
            for pair in cf.pairs:
                key = f"{M.bodies[pair[0]].name} | {M.bodies[pair[1]].name}"
                fc = np.array([sn[ci][pair] for sn in snaps])
                out.contact_force[key] = out.contact_force.get(key, 0.0) + fc
        if res.cancelled: out.warnings.append("Calculation cancelled; results end early.")
        if res.initial_residual > 1e-4:
            out.warnings.append(f"Joints did not match the CAD pose (max initial error {res.initial_residual*1e3:.3g} mm); parts were moved to satisfy them.")
        if red:
            out.warnings.append(f"{red} redundant constraint row(s); zero reaction assigned in: " +
                                ", ".join(f"{n} ({d} of {t} rows)" for n, (d, t) in rep.items()))
        return out
