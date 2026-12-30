"""Engine interface. The GUI and the scene only talk to `Engine.run`; another dynamics engine
(for example Project Chrono) is added by subclassing Engine and returning a RunResult."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import math

import numpy as np

from .core import V_LOW, W_LOW, Model, Gravity, SpringDamper, TorsionalSpringDamper, RotCoord, AppliedForce, perpendicular_pair, quat_to_mat, quat_from_mat
from .loads import part_loads, unbalanced
from .rigid import JointLimit, simulate_rigid
from .groups import expand, merge
from .friction import JointFriction
from .events import EventRunner, Switched
from .functions import corners
from .expressions import LOADS, Expression, reader
from .mates import Follower
from .precise import Solid
from .scene import QUANTITIES, ACCURACY, SUBSTEP, LINEAR, force_function, Scene, GROUND, MOTOR_JOINTS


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
    contact_point: dict = field(default_factory=dict)    # 'A | B' -> (T,3) where that force acts (load centre)
    contact_moment: dict = field(default_factory=dict)   # 'A | B' -> (T,3) moment on A about that point
    friction_force: dict = field(default_factory=dict)   # 'A | B' -> (T,3) friction part of the contact force on A
    friction_moment: dict = field(default_factory=dict)  # joint name -> (T,3) friction moment on part b about the joint point; friction_force has joints too
    impacts: list = field(default_factory=list)          # rigid contact: dict(t, a, b, point, normal, impulse (on b, N s), moment, speed, joints)
    shared: dict = field(default_factory=dict)           # joint name or 'A | B' -> (T,) True where rigid bodies do not determine the load
    averaged: bool = False                               # forces and accelerations are means over one output interval
    loads: list = field(default_factory=list)            # see motion/loads.py
    reflected: dict = field(default_factory=dict)        # joint name -> (T,) reflected inertia (kg m2) or mass (kg) at the motor; nan: undefined
    events: list = field(default_factory=list)           # what fired: dict(t, event, action)
    notes: list = field(default_factory=list)            # warnings for the user
    motor_power: dict = field(default_factory=dict)   # joint name -> (T,) W, effort x relative rate

    contact_com: dict = field(default_factory=dict)      # averaged runs: 'A | B' -> mean contact moments about the centres of mass of A and of B
    solved: object = None                                # the study as calculated, with rigid groups merged into single parts
    stop_effort: dict = field(default_factory=dict)      # joint name -> {'turn' or 'slide': (T,) torque or force of the stops on part B}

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
    def run(self, scene: Scene, t_end: float, dt: float, progress=None, live=None) -> RunResult:
        """progress(t, t_end) -> True to cancel. live(poses): called before progress; poses() gives {part: 4x4 matrix from its place at the start to now}."""


def exponents(f, x0):
    """Checks the exponents of a spring; x0 = stretch or twist at the start."""
    p = f.params; ke, ce = p.get("k_exp", 1.0), p.get("c_exp", 1.0)
    if ce == 0: raise ValueError(f"'{f.name}': the exponent of a damper cannot be 0")
    if ke == 0 or (ke < 0 and p.get("k", 0.0) and abs(x0) < 1e-9): raise ValueError(f"'{f.name}': a spring with exponent {ke:g} has an infinite force where it is relaxed; choose another free length or angle")


class NativeEngine(Engine):
    name = "native (Lagrange multiplier DAE)"

    def build_model(self, scene: Scene) -> Model:
        scene = self.solved = merge(scene)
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
        self.joint_map = {}; self.contacts = []; self.rigid = []; self.shapes = {}; self.motors = {}; self.applied = {}; self.events = None; cache = {}; self.limits = []; follow = []
        for j in scene.joints:
            a, b = body(j.a), body(j.b)
            mo = j.motor.function() if j.motor else None
            if getattr(getattr(mo, "f", mo), "refs", None):
                if mo.__class__ is not Expression: raise ValueError(f"motor on '{j.name}': results cannot be combined with the cycle angle")
                if j.kind not in MOTOR_JOINTS: raise ValueError(f"motor not supported on {j.kind} joints")
                follow.append((j, mo)); mo = None
            if mo is not None and scene.events: mo = self.motors[j.name] = Switched(mo)
            if mo is not None and j.kind not in MOTOR_JOINTS: raise ValueError(f"motor not supported on {j.kind} joints")
            fx = j.bushing or (scene.flex if j.name in soft else None)
            M.flex = fx or None
            if j.kind == "revolute": jt = M.add_revolute(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "prismatic": jt = M.add_prismatic(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "cylindrical": jt = M.add_cylindrical(j.name, a, b, j.point, j.axis, motor=mo)
            elif j.kind == "spherical": jt = M.add_spherical(j.name, a, b, j.point)
            elif j.kind == "fixed": jt = M.add_fixed(j.name, a, b, j.point)
            elif j.kind == "universal": jt = M.add_universal(j.name, a, b, j.point, j.axis, j.axis2 or j.axis)
            elif j.kind == "screw": jt = M.add_screw(j.name, a, b, j.point, j.axis, j.lead, motor=mo)
            elif j.kind == "distance": jt = M.add_distance(j.name, a, b, j.point, j.point2 or j.point, mo)
            elif j.kind == "path":
                if fx and j.bushing: raise ValueError(f"joint '{j.name}': a path joint cannot be a bushing")
                M.flex = None
                if not j.path or not j.path.get("points"): raise ValueError(f"joint '{j.name}' has no path")
                jt = M.add_path(j.name, a, b, j.point, j.path["points"], j.path.get("closed", False), j.path.get("follow", False), j.path.get("up"), mo)
            elif j.kind == "curve":
                if j.bushing: raise ValueError(f"joint '{j.name}': touching curves cannot be a bushing")
                M.flex = None
                if not (j.path and j.path2): raise ValueError(f"joint '{j.name}' needs a curve on each part")
                jt = M.add_curves(j.name, a, b, j.path["points"], j.path2["points"], j.path.get("closed", False), j.path2.get("closed", False))
            else: jt = M.add_primitive(j.name, j.kind, a, b, j.point, j.axis, j.axis2, mo)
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
        M.driven = [j.name for j, _ in follow]
        for j, f in follow:                                            # after all joints, because the results may belong to any of them
            jt = self.joint_map[j.name]
            try: f.bind(lambda n: reader(n, M, self.joint_map, body, LINEAR))
            except ValueError as er: raise ValueError(f"motor on '{j.name}': {er}") from None
            d = Follower(jt.coord or (M.trans_coord(jt) if j.kind == "prismatic" else M.rot_coord(jt)), f, QUANTITIES.index(j.motor.params.get("quantity", "displacement")))
            if j.kind in ("distance", "angle"): c = jt.constraints.pop(); M.constraints = [x for x in M.constraints if x is not c]      # the mate itself gives way to its motor
            M._layout()
            if M.loop is None: d.start(M._state0())
            else: M.loop.start.append(d.start)
            jt.driver = d; jt.constraints.append(d); M.constraints.append(d)
        if follow and scene.events and any(e.action.get("target") in [j.name for j, _ in follow] for e in scene.events): raise ValueError("an event cannot change a motor that follows results")
        if not forces: return M
        M.friction = [JointFriction(self.joint_map[j.name], j.friction) for j in scene.joints if j.friction and j.friction.get("mu", 0) > 0]
        self.limits = [JointLimit(M, self.joint_map[j.name], what, *j.limits[what], j.limits.get("e", 0.0)) for j in scene.joints if j.limits for what in ("turn", "slide") if j.limits.get(what)]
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
                exponents(f, float(np.linalg.norm(pb - pa)) - L0)
                M.add_force(SpringDamper(a.index, a.local_point(pa), b.index, b.local_point(pb), k=p.get("k", 0.0),
                                         c=p.get("c", 0.0), L0=L0, k_exp=p.get("k_exp", 1.0), c_exp=p.get("c_exp", 1.0)))
            elif f.kind == "torsion":
                a, b = body(p["a"]), body(p["b"]); h = np.array(p["axis"], float); n = np.linalg.norm(h)
                if a is b: raise ValueError(f"torsional spring '{f.name}' needs two different parts")
                if n == 0: raise ValueError(f"torsional spring '{f.name}' has no axis")
                exponents(f, -p.get("free_angle", 0.0)); h = h / n; u, w = perpendicular_pair(h); pt = np.array(p["point"], float)
                x = M._coord(RotCoord(a.index, a.local_vec(h), a.local_vec(u), a.local_vec(w), b.index, b.local_vec(u)))
                M.add_force(TorsionalSpringDamper(x, a.local_point(pt), b.local_point(pt), p.get("k", 0.0), p.get("c", 0.0), p.get("free_angle", 0.0), p.get("k_exp", 1.0), p.get("c_exp", 1.0)))
            elif f.kind == "applied":
                b = body(p["part"])
                fn = force_function(p.get("magnitude", 0.0)); ex = getattr(fn, "f", fn) if getattr(getattr(fn, "f", fn), "refs", None) else None
                if ex and ex is not fn: raise ValueError(f"force '{f.name}': results cannot be combined with the cycle angle")
                if ex:
                    try: ex.bind(lambda n: reader(n, M, self.joint_map, body, LINEAR))
                    except ValueError as er: raise ValueError(f"force '{f.name}': {er}") from None
                if scene.events: fn = self.applied[f.name] = Switched(fn)
                fr = p.get("frame", "world"); re = None
                if fr == "part": fr = body(p["frame_part"]).index
                if p.get("reaction"):
                    rb = body(p["reaction"]); re = (rb.index, rb.local_point(np.array(p.get("reaction_point", p["point"]), float)))
                    if rb is b: raise ValueError(f"force '{f.name}': action and reaction are on the same part")
                    if not p.get("torque") and np.linalg.norm(np.array(p.get("reaction_point", p["point"]), float) - np.array(p["point"], float)) < 1e-9: raise ValueError(f"force '{f.name}': the action and reaction points are the same, so the force has no direction")
                M.add_force(AppliedForce(b.index, p["direction"], fn, b.local_point(p["point"]), fr, p.get("torque", False), re)).refs = ex is not None
            elif f.kind == "contact":
                from .contact import ContactForce, CollisionShape
                if p.get("curves"):
                    from .curves import CurveForce, CurvePair
                    ca, cb = p["curves"]; ba, bb = body(ca["part"]), body(cb["part"])
                    if ba is bb: raise ValueError(f"contact '{f.name}': the two curves are on the same part")
                    if ba.fixed and bb.fixed: raise ValueError(f"contact '{f.name}' has no pair with a moving part")
                    cp = CurvePair(f.name, ca, cb, ba, bb, ca["pieces"], cb["pieces"])
                    if p.get("model", "elastic") == "rigid": self.rigid.append(([(ba.index, bb.index)], dict(e=p.get("e", 0.0), mu_s=p.get("mu_s", 0.0), mu_d=p.get("mu_d", 0.0), v_slide=p.get("v_slide", 1e-3), v_impact=p.get("v_impact", 0.01), curves=cp)))
                    else: cf = CurveForce(cp, k=p.get("k", 1e6), exp=p.get("exp", 1.5), cmax=p.get("cmax", 50.0), dmax=p.get("dmax", 1e-4), mu_s=p.get("mu_s", 0.3), mu_d=p.get("mu_d", 0.25), v_s=p.get("v_s", 1e-4), v_d=p.get("v_d", 1e-2)); M.add_force(cf); self.contacts.append(cf)
                    continue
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
                for i in shapes if scene.settings.get("precise") else ():
                    n = M.bodies[i].name; sh = scene.collision[n].get("shapes")
                    if sh and getattr(shapes[i], "exact", None) is None: shapes[i].exact = Solid(sh, scene.part(n).com)
                if p.get("model", "elastic") == "rigid":
                    self.rigid.append((pairs, dict(e=p.get("e", 0.0), mu_s=p.get("mu_s", 0.0), mu_d=p.get("mu_d", 0.0), v_slide=p.get("v_slide", 1e-3), v_impact=p.get("v_impact", 0.01))))
                    self.shapes.update(shapes); continue
                cf = ContactForce(shapes, pairs, k=p.get("k", 1e6), exp=p.get("exp", 1.5), cmax=p.get("cmax", 50.0), dmax=p.get("dmax", 1e-4),
                                  mu_s=p.get("mu_s", 0.3), mu_d=p.get("mu_d", 0.25), v_s=p.get("v_s", 1e-4), v_d=p.get("v_d", 1e-2))
                M.add_force(cf); self.contacts.append(cf)
            else:
                raise ValueError(f.kind)
        if scene.events:
            from .contact import CollisionShape
            sh = dict(self.shapes)
            for e in scene.events:
                for k in ("part", "part_a", "part_b") if e.trigger["kind"] in ("line", "interference") else ():
                    n = e.trigger.get(k)
                    if n is None: continue
                    if n not in scene.collision: raise ValueError(f"event '{e.name}': no geometry for part '{n}'")
                    if n not in cache: cache[n] = CollisionShape(scene.collision[n]["v"], scene.collision[n]["f"], n)
                    sh[body(n).index] = cache[n]
            self.events = EventRunner(M, scene, {j.name: self.joint_map[j.name] for j in scene.joints}, self.motors, self.applied, sh, body)
        return M

    def run(self, scene, t_end, dt, progress=None, live=None):
        full = scene; M = self.build_model(scene); scene = self.solved
        acc = scene.settings.get("accuracy", "normal")
        if acc not in ACCURACY: raise ValueError(f"unknown accuracy '{acc}'")
        tol = ACCURACY[acc]
        if live is not None:
            at0, names_i, own, user = {}, {b.name: k for k, b in enumerate(M.bodies)}, {m: g.name for g in full.groups for m in g.members}, progress
            def poses():
                S, out = M.last_state, {}
                for p in full.parts:
                    n = own.get(p.name, p.name); i = names_i[n]; r0, A0 = at0.setdefault(n, (S.r[i].copy(), S.A[i].copy())); T = np.eye(4); T[:3, :3] = S.A[i] @ A0.T; T[:3, 3] = S.r[i] - T[:3, :3] @ r0; out[p.name] = T
                return out
            def progress(t, te):
                if not at0: poses()                           # the first call is for the start
                live(poses); return user(t, te) if user else False
        dof, red = M.dof()
        rep = M.redundancy_report()
        snaps = []; slow = None
        def cb(t, te):
            snaps.append([c.snapshot() for c in self.contacts])
            return progress(t, te) if progress else False
        flex = any(j.flex for j in M.joints); hits = None; st = None
        if self.rigid or self.limits:
            if any(isinstance(j.driver, Follower) for j in M.joints): raise ValueError("a motor that follows results does not work with rigid contact or joint limits; use elastic contact")
            if self.contacts: raise ValueError("use either rigid or elastic contact in one study, not both" if self.rigid else "joint limits are rigid stops and need rigid contact, not elastic contact")
            if flex: raise ValueError("bushings need elastic contact: rigid contact works with rigid joints only" if self.rigid else "joint limits are rigid stops and do not work together with bushings")
            h = 2.5e-4 * SUBSTEP[acc]; steep = lambda f, low: f.c if f.ce >= 0 else 1.5 * f.c * low ** (f.ce - 1)          # largest slope of a damper
            for f in M.forces:                  # short enough for the stiffest spring or damper
                if isinstance(f, SpringDamper):
                    m = 0.1 * min(M.bodies[b].mass for b in (f.i, f.j) if not M.bodies[b].fixed)
                    h = min([h] + ([0.5 * math.sqrt(m / f.k)] if f.k > 0 else []) + ([0.5 * m / steep(f, V_LOW)] if f.c > 0 else []))
                elif isinstance(f, TorsionalSpringDamper):
                    m = min(float(np.linalg.eigvalsh(M.bodies[b].inertia)[0]) for b in (f.i, f.j) if not M.bodies[b].fixed)
                    h = min([h] + ([0.5 * math.sqrt(m / f.k)] if f.k > 0 else []) + ([0.5 * m / steep(f, W_LOW)] if f.c > 0 else []))
                if getattr(f, "ce", 1) < 0 and f.c > 0 and h < 1e-5: raise ValueError("a damper with a negative exponent is too stiff near standstill for rigid contact or joint limits. Use elastic contact, a smaller damping constant or a positive exponent")
            if any(getattr(f, "refs", False) for f in M.forces): slow = f"A force uses results in its expression. This solver takes fixed steps of {h * 1e3:.3g} ms; if such a force is stiff (IMPACT, BISTOP), compare with a run without rigid contact and limits."
            res, hits, st = simulate_rigid(M, self.shapes, self.rigid, t_end, dt, h, progress, self.events, self.limits)
        elif self.contacts:                     # stiff: implicit integrator, steps short enough not to miss a contact
            res = M.simulate_stiff(t_end, dt, rtol=1e-5 * tol, atol=1e-7 * tol, jac_step=1e-7, callback=cb, events=self.events, step_limit=lambda S, a, al: min(c.max_step(S, a, al) for c in self.contacts))
        elif (M.friction or any(getattr(f, "ce", 1) < 0 and f.c > 0 for f in M.forces)) and not flex:
            res = M.simulate_stiff(t_end, dt, rtol=1e-7 * tol, atol=1e-10 * tol, atol_v=1e-8, jac_step=1e-7, callback=cb, events=self.events)
        elif flex:
            res = M.simulate_stiff(t_end, dt, rtol=1e-6 * tol, atol=1e-9 * tol, atol_v=1e-7, jac_step=1e-7, callback=cb, events=self.events)
        else:
            res = M.simulate(t_end, dt, rtol=1e-9 * tol, atol=1e-11 * tol, callback=cb, events=self.events)
        T, N = len(res.frames), len(M.bodies)
        r = np.array([f.S.r for f in res.frames]); q = np.array([f.S.q for f in res.frames])
        v = np.array([f.S.v for f in res.frames]); w = np.array([f.S.w for f in res.frames])
        a = np.array([f.a for f in res.frames]); al = np.array([f.alpha for f in res.frames])
        names = [b.name for b in M.bodies]
        jn = [j.name for j in scene.joints] + [c.name for c in scene.couplings if c.kind in ("gear", "rack")]
        F = np.zeros((T, len(jn), 3)); Mo = np.zeros_like(F); Fl = np.zeros_like(F); Ml = np.zeros_like(F)
        eff = {}; pw = {}; refl = {}; notes = []
        slow_d = [d.name for d, f in zip([x for x in scene.forces if x.kind in ("spring", "torsion")], [f for f in M.forces if hasattr(f, "ce")]) if f.ce < 0 and f.c > 0 and min(abs(f.rate(fr.S)) for fr in res.frames) < (V_LOW if isinstance(f, SpringDamper) else W_LOW)]
        if slow_d: notes.append("the force of a damper with a negative exponent grows without limit towards standstill. Below 1 mm/s or 1 deg/s it is held and falls to 0 at standstill: " + ", ".join(slow_d))
        pts = np.zeros_like(F); motion = {}
        for k, name in enumerate(jn):
            jt = self.joint_map[name]
            if jt.kind in ("gear", "rack", "curve"): pts[:, k] = [jt.constraints[0].point(f.S) for f in res.frames]
            else: pts[:, k] = res.position(jt.j, jt.s_j)
            F[:, k], Mo[:, k] = res.joint_reaction(jt)
            Fl[:, k], Ml[:, k] = res.joint_reaction(jt, "joint") if jt.axis_i is not None else (F[:, k], Mo[:, k])
            if jt.kind in MOTOR_JOINTS:
                motion[name], rate = res.joint_motion(jt)
                if jt.driver is not None:
                    eff[name] = res.driver_effort(jt); pw[name] = eff[name] * rate; refl[name] = M.reflected_inertia(jt, res.frames)
                    cs = [] if isinstance(jt.driver, Follower) else corners(scene.joint(name).motor.function(), t_end)
                    if cs: notes.append(f"motor on '{name}': the speed jumps at t = " + ", ".join(f"{c:.4g}" for c in cs[:6]) + " s. The force there would be infinite; it is missing from the results.")
        for j in scene.joints:
            jt = self.joint_map[j.name]
            if jt.kind == "curve":
                c = jt.constraints[0]; k = jn.index(j.name); n = [c.pull(f.S, F[m, k]) for m, f in enumerate(res.frames)]; top = max(np.abs(n), default=0.0); bad = [m for m, x in enumerate(n) if x < -1e-6 * top - 1e-9]; tm = lambda m: f"{res.frames[m].t:.4g} s"
                if bad: notes.append(f"'{j.name}': from about t = {tm(bad[0])} on the curves pull at each other (largest pull {-min(n):.4g} N). Real parts would lift off; use a contact between curves instead, or a stronger spring.")
                cut = [m for m, f in enumerate(res.frames) if c.geom(f.S)[2]["bend"] * c.side <= 0]
                if cut: notes.append(f"'{j.name}': at about t = {tm(cut[0])} the curves cut into each other beside the contact point; their curvatures do not fit there.")
                for m, f in enumerate(res.frames):
                    if any(not x.closed and not -1e-9 <= z <= x.L + 1e-9 for x, z in zip((c.c1, c.c2), c.geom(f.S)[:2])): notes.append(f"'{j.name}': the contact point leaves the end of a curve at about t = {tm(m)}; from there the curve goes on straight."); break
            if jt.kind == "path" and not jt.coord.path.closed:
                x = motion[j.name][0] if isinstance(motion[j.name], tuple) else motion[j.name]; s = x + jt.coord.s0; bad = np.nonzero((s < -1e-9) | (s > jt.coord.path.L + 1e-9))[0]
                if len(bad): notes.append(f"'{j.name}' leaves the end of its path at about t = {res.frames[bad[0]].t:.4g} s; from there the path goes on straight.")
        out = RunResult(np.array([f.t for f in res.frames]), names, r, q, v, w, a, al, jn, F, Mo, Fl, Ml, eff,
                        res.kinetic_energy(), res.potential_energy(self.gravity), res.constraint_residual(),
                        dof, red, res.initial_residual, r[0].copy() if T else None, self.name, [], self.gravity)
        out.joint_motion, out.joint_point = motion, pts
        out.coupling_effort = {c.name: res.coupling_effort(self.joint_map[c.name]) for c in scene.couplings}
        if self.events is not None: out.events = self.events.log; notes += list(dict.fromkeys(self.events.notes))
        for jf in M.friction:
            n = jf.jt.name; z = (np.zeros(3),) * 3; out.friction_force[n], out.friction_moment[n] = (np.array([f.friction.get(n, z)[k] for f in res.frames]) for k in (1, 2))
        out.motor_power = pw; out.reflected, out.notes = refl, notes; out.redundancy = rep
        def add(pair, F, P, Mo, Fr):
            key = f"{names[pair[0]]} | {names[pair[1]]}"
            out.friction_force[key] = out.friction_force.get(key, 0) + Fr
            if key in out.contact_force:                                   # same pair in two contacts: one resultant
                F0, P0, M0 = out.contact_force[key], out.contact_point[key], out.contact_moment[key]
                w0, w = np.linalg.norm(F0, axis=1), np.linalg.norm(F, axis=1); Q = (w0[:, None] * P0 + w[:, None] * P) / np.maximum(w0 + w, 1e-300)[:, None]
                Mo = M0 + Mo + np.cross(P0 - Q, F0) + np.cross(P - Q, F); F, P = F0 + F, Q
            out.contact_force[key], out.contact_point[key], out.contact_moment[key] = F, P, Mo
        for ci, cf in enumerate(self.contacts):
            for pair in cf.pairs: add(pair, *(np.array([sn[ci][pair][k] for sn in snaps]) for k in range(4)))
        if st is not None:
            out.averaged = True; z = (np.zeros(3),) * 6; nt = lambda q: f"{names[q[0]]} | {names[q[1]]}"
            for pair in dict.fromkeys(tuple(q) for pairs, _ in self.rigid for q in pairs):
                F1, P1, M1, R1 = (np.array([h.get(pair, z)[k] for h in hits]) for k in range(4)); add(pair, -F1, P1, -M1, -R1)
                T1 = [np.array([h.get(pair, z)[k] for h in hits]) for k in (4, 5)]; old = out.contact_com.get(nt(pair), (0, 0)); out.contact_com[nt(pair)] = (old[0] + T1[0], old[1] + T1[1])
            for l in self.limits: out.stop_effort.setdefault(l.jt.name, {})[l.what] = np.array([s.get((l.jt.name, l.what), 0.0) for s in st.stops])
            for x in st.impacts:
                x = dict(x); x["a"], x["b"] = names[x.pop("i")], names[x.pop("j")]; out.impacts.append(x)
        nb = [names[b.index] for b in M.bodies]; sh = st.shared if st is not None else [M.shared_load(res.frames[0].S)] * T
        for k, (js, ps) in enumerate(sh[:T]):
            for key in js + [f"{nb[p[0]]} | {nb[p[1]]}" if len(p) == 2 else p[2] for p in ps]: out.shared.setdefault(key, np.zeros(T, bool))[k] = True
        bad = [jf.jt.name for jf in M.friction if jf.jt.name in rep or jf.jt.name in out.shared]
        if M.loop is not None:
            used = sorted({n.rpartition(".")[0] for n in M.loop.names if n.rpartition(".")[2] in LOADS + ("motor", "power")} & (set(rep) | set(out.shared)))
            if used: out.notes.append("an expression uses the load in " + ", ".join(f"'{b}'" for b in used) + ": rigid parts do not determine how this load is shared with other joints, so the expression is not reliable. Use bushings or remove redundant joints.")
        if bad: out.notes.append("friction in " + ", ".join(f"'{b}'" for b in bad) + ": rigid parts do not determine how the load is shared between these joints, so this friction is not reliable. Use bushings or remove redundant joints.")
        if slow: out.notes.append(slow)
        if scene.settings.get("precise") and any("shapes" in c for c in scene.collision.values()):
            rough = sorted({x.name for l in (self.shapes, *(c.shapes for c in self.contacts if hasattr(c, "count"))) for x in l.values() if getattr(x, "exact", None) is None}) if self.rigid or self.contacts else []
            if rough: out.notes.append("no CAD surfaces for " + ", ".join(rough) + ": contact with these parts uses triangles.")
            seen = st.seen if st is not None else np.sum([c.count for c in self.contacts if hasattr(c, "count")] + [[0, 0]], axis=0)
            if seen[1]: out.notes.append(f"precise contact: no contact point on the true surfaces or edges was found in {seen[1]} of {seen[0]} cases; the triangles were used there.")
        out.loads = part_loads(M, res, scene, self.joint_map, out); out.solved = scene; out.notes += unbalanced(out, scene)
        out.notes = getattr(scene, "group_notes", []) + out.notes
        if scene is not full: expand(out, full, scene)
        if res.cancelled: out.warnings.append("Calculation cancelled; results end early.")
        if res.initial_residual > 1e-4:
            out.warnings.append(f"Joints did not match the CAD pose (max initial error {res.initial_residual*1e3:.3g} mm); parts were moved to satisfy them.")
        if red:
            out.warnings.append(f"{red} redundant constraint row(s); zero reaction assigned in: " +
                                ", ".join(f"{n} ({d} of {t} rows)" for n, (d, t) in rep.items()))
        return out
