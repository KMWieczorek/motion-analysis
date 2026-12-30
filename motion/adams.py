"""Export of a study to Adams/Solver: dataset (.adm) and command file (.acf).

Written without the maker's language reference and never read by Adams itself (docs/ADAMS.md lists the source of every statement).
All parts are placed with their own axes at the world origin, so every marker is given in world coordinates of the drawn position. SI units.
What the export cannot express is left out, named in the file and returned."""
import math, os, re, textwrap
from dataclasses import replace
import numpy as np
from scipy.optimize import brentq
from .core import V_LOW, W_LOW, cross, perpendicular_pair
from .friction import V_STICK, JointFriction
from .functions import Constant, Harmonic, Linear, Step
from .scene import GROUND, LINEAR, force_function

SIMPLE = {"revolute": "REVOLUTE", "prismatic": "TRANSLATIONAL", "cylindrical": "CYLINDRICAL", "spherical": "SPHERICAL", "fixed": "FIXED", "planar": "PLANAR", "screw": "CYLINDRICAL"}
PRIMITIVE = {"inplane": "INPLANE", "inline": "INLINE", "parallel": "PARALLEL_AXES", "perpendicular": "PERPENDICULAR"}
SOFT = {"revolute": ("111", "110"), "prismatic": ("110", "111"), "cylindrical": ("110", "110"), "spherical": ("111", "000"), "fixed": ("111", "111")}     # held directions x, y, z: travel, turning


STOP_PERIOD, STOP_RAMP = 1e-3, 1e-7        # s, m: a joint limit becomes a spring on which the mechanism would swing with this period; the damping is complete at this depth


def num(x): s = f"{float(x) + 0.0:.15g}"; return s.replace("e", "E")
def nums(v): return ", ".join(num(x) for x in v)
def ident(n): return re.sub(r"\W", "_", n, flags=re.ASCII)


def angles(R):
    """Body-fixed 3-1-3 angles (rad) of R = Rz(a) Rx(b) Rz(c)."""
    s = math.hypot(R[0, 2], R[1, 2]); b = math.atan2(s, R[2, 2])
    if s < 1e-12: return (math.atan2(R[1, 0], R[0, 0]), b, 0.0)
    return math.atan2(R[0, 2], -R[1, 2]), b, math.atan2(R[2, 0], R[2, 1])


def frame(z, x=None):
    """Axes as columns, Z along z."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    if x is None: x = perpendicular_pair(z)[0]
    x = np.asarray(x, float) - (np.asarray(x, float) @ z) * z; x = x / np.linalg.norm(x); return np.column_stack([x, cross(z, x), z])


def rebound(z):
    """Speed after / before the impact on a linear spring and damper (z = part of the critical damping) that cannot pull: contact ends where the force is zero."""
    if abs(z - 1) < 1e-6: return math.exp(-2)
    s = math.sqrt(abs(1 - z * z)); return math.exp(-z * (math.atan2(2 * z * s, 2 * z * z - 1) if z < 1 else math.log((z + s) / (z - s))) / s)


def damping_for(e):
    """The part of the critical damping that gives this bounce; a bounce below 0.02 is written as 0.02."""
    return 0.0 if e >= 1 else float(brentq(lambda z: rebound(z) - max(e, 0.02), 0.0, 20.0, xtol=1e-14))


def moving_mass(M, S, coord):
    """Mass (kg) or inertia (kg m2) that resists a push along this coordinate, with everything that moves with it."""
    M._layout(); Mi = np.zeros((M.nd, M.nd)); g = np.zeros(M.nd)
    for b, c in M.col.items(): B = M.bodies[b]; Mi[c:c + 3, c:c + 3] = np.eye(3) / B.mass; Mi[c + 3:c + 6, c + 3:c + 6] = np.linalg.inv(S.A[b] @ B.inertia @ S.A[b].T)
    for b, row in coord.jac(S):
        if b in M.col: g[M.col[b]:M.col[b] + 6] += row
    G = M._assemble(S, 0.0, False, True)[1]; G = G[M._independent_rows(G)]; x = Mi @ g
    if len(G): x = x - Mi @ G.T @ np.linalg.solve(G @ Mi @ G.T, G @ x)
    y = float(g @ x); return 1 / y if y > 1e-9 * float(g @ Mi @ g) else math.inf


class Dataset:
    WIDTH = 78

    def __init__(self, t_end, dt): self.lines, self.n, self.t_end, self.dt = [], {}, t_end, dt
    def id(self, kind): self.n[kind] = self.n.get(kind, 0) + 1; return self.n[kind]

    def add(self, head, *rows, name=None):
        """One statement: a line per argument; every further line starts with a comma. A long list is broken at a comma, which becomes the comma of the
        next line; inside the brackets of a function the comma is written on both lines."""
        self.lines.append("!")
        if name: self.lines.append(f"!   adams_view_name='{ident(name)}'")
        self.lines.append(head)
        for r in rows:
            mark = len(self.lines)
            while len(r) + 2 > self.WIDTH:
                k = r.rfind(", ", 0, self.WIDTH - 2) + 1; start = r.find("= ") + 3
                if k <= start: k = max(r.rfind(s, 0, self.WIDTH - 2) + 1 for s in (" + ", " - ", "*("))       # no comma in reach: between two terms
                if k <= start: raise ValueError(f"the line '{r[:40]}...' cannot be broken")
                h = r[:k].rstrip(); self.lines.append(", " + (h if h.count("(") + sum(l.count("(") - l.count(")") for l in self.lines[mark:]) > h.count(")") else h.rstrip(","))); r = r[k:].lstrip()
            if r: self.lines.append(", " + r)

    def title(self, s): self.lines += ["!", f"!{'-' * 30} {s} {'-' * 30}"]

    def marker(self, part, p, R=None, name=None):
        k = self.id("MARKER"); a = angles(np.eye(3) if R is None else R); self.add(f"MARKER/{k}", f"PART = {part}", f"QP = {nums(p)}", "REULER = " + ", ".join(f"{math.degrees(x):.13f}".rstrip("0").rstrip(".").replace("-0", "0" if abs(x) < 1e-15 else "-0") + "D" for x in a), name=name); return k

    def between(self, part, other, p, R, rm, name, **what):
        """Force and torque on part at the point p, along the axes of marker rm, and the opposite on the other part."""
        I = self.marker(part, p, R); J = self.id("MARKER"); self.add(f"MARKER/{J}", f"PART = {other}", "FLOATING")
        self.add(f"GFORCE/{self.id('GFORCE')}", f"I = {I}", f"JFLOAT = {J}", f"RM = {rm}", *(f"{q} = {what.get(q, 0)}" + ("" if q == "TZ" else "\\") for q in ("FX", "FY", "FZ", "TX", "TY", "TZ")), name=name)

    def friction(self, j, jt, pa, pb, R, I, J):
        """The formulas of friction.py, with the load of the joint read by FX, TX and so on between its two markers."""
        f = JointFriction(jt, j.friction); mu, p, k = f.mu, f.p, j.kind; q = lambda n, r=J: f"{n}({I}, {J}, {r})"; V = lambda n: f"{n}({I}, {J}, {J}, {J})"; half = lambda *t: "SQRT(" + " + ".join(f"({x})**2" for x in t) + ")"
        def drag(N, speeds, arms):                                       # force against the sliding speeds (m/s), rising from 0 to mu N at V_STICK
            v = f"ABS({speeds[0]})" if len(speeds) == 1 else half(*speeds); return [f"-{num(mu * a)}*({N}) *({s}) /{num(V_STICK)}*(1.5 - 0.5*MIN({v}/{num(V_STICK)}, 1)**2) /MAX({v}/{num(V_STICK)}, 1)" for s, a in zip(speeds, arms)]
        put = lambda rm=J, **w: self.between(pb, pa, j.point, R, rm, j.name + "_friction" + ("" if rm == J else "_2"), **w)
        if k == "spherical": r = p["radius"]; t = drag(f"FM({I}, {J})", [f"{num(r)}*{q(n)}" for n in ("WX", "WY", "WZ")], [r] * 3); return put(**dict(zip(("TX", "TY", "TZ"), t)))
        if k == "planar":
            N = f"ABS({q('FZ')})"; r = 2 / 3 * p["radius"]; t = drag(N, [V("VX"), V("VY")], [1, 1]); return put(FX=t[0], FY=t[1], **(dict(TZ=drag(N, [f"{num(r)}*{q('WZ')}"], [r])[0]) if r else {}))
        if k == "universal":                                             # J has its Z along the arm on part a, I along the arm on part b
            r = p["radius"]; Fa, Fb, e = q("FZ"), q("FZ", I), f"TM({I}, {J})/{num(p['length'])}"; c = f"(FM({I}, {J})**2 - {Fa}**2 - {Fb}**2)/4"
            for rm, w in ((J, Fb), (I, Fa)): N = " + ".join(f"SQRT(MAX({c}, 0) + ({w}/2 {s} {e})**2)" for s in "+-"); put(rm, TZ=drag(N, [f"{num(r)}*{q('WZ', rm)}"], [r])[0])
            return
        L = num(p["length"]); N = " + ".join(half(f"{q('FX')}/2 {a} {q('TY')}/{L}", f"{q('FY')}/2 {b} {q('TX')}/{L}") for a, b in ("-+", "+-")); r = p.get("radius"); turn = f"{num(r)}*{q('WZ')}" if r else None
        if k == "revolute": N += f" + {num(p['thrust_radius'] / r)}*ABS({q('FZ')})"; return put(TZ=drag(N, [turn], [r])[0])
        if k == "cylindrical": t = drag(N, [turn, V("VZ")], [r, 1]); return put(TZ=t[0], FZ=t[1])
        N += f" + {num(2 / p['width'])}*ABS({q('TZ')})"; put(FZ=drag(N, [V("VZ")], [1])[0])

    def stop(self, j, what, mass, ell, pa, pb, R, I, J):
        """A rigid stop as BISTOP: stiff, with the damping that gives the bounce of the study."""
        lo, hi = (x if x is not None else s * 1e6 for x, s in zip(j.limits[what], (-1, 1))); w = 2 * math.pi / STOP_PERIOD; x, v = (f"AZ({I}, {J})", f"WZ({I}, {J}, {J})") if what == "turn" else (f"DZ({I}, {J}, {J})", f"VZ({I}, {J}, {J}, {J})")
        t = f"BISTOP({x}, {v}, {num(lo)}, {num(hi)}, {num(mass * w * w)}, 1, {num(2 * damping_for(j.limits.get('e', 0.0)) * mass * w)}, {num(STOP_RAMP / ell)})"; self.between(pb, pa, j.point, R, J, f"{j.name}_{what}_limit", **{"TZ" if what == "turn" else "FZ": t})

    def time(self, f, k=1.0):
        """Function of time as text; what has no plain formula becomes a spline through points."""
        if isinstance(f, Constant): return num(k * f.c)
        if isinstance(f, Linear): return f"{num(k * f.rate)}*TIME" + (f" + {num(k * f.offset)}" if f.offset else "")
        if isinstance(f, Harmonic): return f"{num(k * f.c)} + {num(k * f.A)}*SIN({num(f.w)}*TIME + {num(f.ph)})"
        if type(f) is Step and f.x[-1] > f.x[0]: return f"STEP(TIME, {num(f.x[0])}, {num(k * f.value(f.x[0]))}, {num(f.x[-1])}, {num(k * f.value(f.x[-1]))})"
        n = int(np.clip(round(4 * self.t_end / self.dt), 100, 4000)); t = np.linspace(0, 1.02 * self.t_end, n + 1); s = self.id("SPLINE")
        self.add(f"SPLINE/{s}", f"X = {nums(t)}", f"Y = {nums(k * f.value(x) for x in t)}"); return f"CUBSPL(TIME, 0, {s})"


def export_adams(path, scene, engine=None):
    """Writes path (.adm) and the command file beside it. Returns the list of what was left out or changed."""
    from .engine import NativeEngine
    contacts = [f.name for f in scene.forces if f.kind == "contact"]; scene = replace(scene, forces=[f for f in scene.forces if f.kind != "contact"])      # their shapes are not needed here
    engine = engine or NativeEngine(); M = engine.build_model(scene); sc = engine.solved; S = M._state0(); D = Dataset(sc.t_end, sc.dt); out = []; fixed = {p.name for p in sc.parts if p.fixed} | {GROUND}
    pid = {n: 1 for n in fixed}; free = [p for p in sc.parts if not p.fixed]; [pid.__setitem__(p.name, k + 2) for k, p in enumerate(free)]; jid = {}
    elastic = False; flexible = {j.name for j in sc.joints if engine.joint_map[j.name].__dict__.get("flex") is not None}
    D.add("UNITS/", "FORCE = NEWTON", "MASS = KILOGRAM", "LENGTH = METER", "TIME = SECOND")

    D.title("PARTS"); D.add("PART/1", "GROUND", name="ground"); D.n["PART"] = 1; world = D.marker(1, (0, 0, 0), name="world")
    for p in free:
        w, V = np.linalg.eigh(np.array(p.inertia, float)); V[:, 2] *= np.sign(np.linalg.det(V)); cm = D.n["MARKER"] + 1; row = [f"MASS = {num(p.mass)}", f"CM = {cm}", f"IP = {nums(w)}"]     # principal axes: no products of inertia
        v, o = np.array(p.initial_velocity, float), np.array(p.initial_angular_velocity, float)
        if v.any(): row += [f"VM = {world}"] + [f"V{a} = {num(x)}" for a, x in zip("XYZ", v)]
        if o.any(): row += [f"WM = {world}"] + [f"W{a} = {num(x)}" for a, x in zip("XYZ", o)]
        D.add(f"PART/{pid[p.name]}", *row, name=p.name); D.marker(pid[p.name], p.com, V, name=p.name + "_cm")

    D.title("JOINTS"); R0 = lambda i: S.A[i]
    for j in sc.joints:
        jt = engine.joint_map[j.name]; pa, pb = pid[j.a], pid[j.b]; k = j.kind
        if pa == pb: out.append(f"joint '{j.name}': connects two fixed parts, not needed"); continue
        if k not in SIMPLE and k not in PRIMITIVE and k != "universal": out.append(f"joint '{j.name}': type '{k}' has no counterpart here, LEFT OUT (the parts have more freedom than in this study)"); continue
        rub, stops = bool(j.friction and j.friction.get("mu", 0) > 0), [w for w in ("turn", "slide") if j.limits and j.limits.get(w)]
        if stops and j.motor: out.append(f"joint '{j.name}': limits not needed, the motor sets the motion"); stops = []
        if rub and j.name in flexible and k in SOFT and not j.motor: out.append(f"joint '{j.name}': friction left out, because the joint is flexible"); rub = False
        if k == "universal": F = [frame(R0(jt.j) @ jt.constraints[-1].b), frame(R0(jt.i) @ jt.constraints[-1].a)]                  # Z of each marker along its arm of the cross
        elif k == "perpendicular": F = [frame(j.axis2), frame(j.axis)]
        else: F = [frame(j.axis) if k not in ("spherical", "fixed") else np.eye(3)] * 2
        if j.name in flexible:
            if k in SOFT and not j.motor:
                if jt.axis_i is not None: F = [np.column_stack([R0(jt.i) @ x for x in (jt.f_i, jt.g_i, jt.axis_i)])] * 2
                I, J = D.marker(pb, j.point, F[0]), D.marker(pa, j.point, F[1]); x = j.bushing or sc.flex; pick = lambda key, on: nums(v * int(b) for v, b in zip(np.broadcast_to(np.asarray(x.get(key, 0.0), float), 3), on)); T, W = SOFT[k]
                D.add(f"BUSHING/{D.id('BUSHING')}", f"I = {I}", f"J = {J}", f"K = {pick('kt', T)}", f"C = {pick('ct', T)}", f"KT = {pick('kr', W)}", f"CT = {pick('cr', W)}", name=j.name)
                if any(np.any(x.get(q, 0.0)) for q in ("ft", "fr")): out.append(f"joint '{j.name}': preload of the bushing left out")
                continue
            out.append(f"joint '{j.name}': flexible here, exported as rigid")
        I, J = D.marker(pb, j.point, F[0]), D.marker(pa, j.point, F[1])
        if k in PRIMITIVE: D.add(f"JPRIM/{D.id('JPRIM')}", PRIMITIVE[k], f"I = {I}", f"J = {J}", name=j.name); continue
        n = jid[j.name] = D.id("JOINT"); D.add(f"JOINT/{n}", "UNIVERSAL" if k == "universal" else SIMPLE[k], f"I = {I}", f"J = {J}", name=j.name)
        if k == "screw": D.add(f"JOINT/{D.id('JOINT')}", "SCREW", f"PITCH = {num(j.lead)}", f"I = {I}", f"J = {J}", name=j.name + "_thread")
        if rub: D.friction(j, jt, pa, pb, F[0], I, J)
        for w in stops:
            x = M.rot_coord(jt) if w == "turn" else M.trans_coord(jt); S = M._state0(); m = moving_mass(M, S, x)
            if not math.isfinite(m): out.append(f"joint '{j.name}': limits left out, because the joint cannot move at the start"); continue
            B = M.bodies[jt.j] if not M.bodies[jt.j].fixed else M.bodies[jt.i]; D.stop(j, w, m, math.sqrt(m / B.mass) if w == "turn" else 1.0, pa, pb, F[0], I, J); elastic = True
            out.append(f"joint '{j.name}': the rigid stop is written as a stiff spring with damping, so it gives way a little")
        if j.motor and getattr(j.motor.function(), "refs", None): out.append(f"motor on '{j.name}' LEFT OUT: its expression uses results")
        elif j.motor: f = D.time(j.motor.function()); D.add(f"MOTION/{D.id('MOTION')}", f"JOINT = {n}", "TRANSLATION" if k in LINEAR else "ROTATION", f"FUNCTION = {f}", name=j.name + "_motor")

    if sc.couplings: D.title("COUPLINGS")
    kinds = {j.name: j for j in sc.joints}
    for c in sc.couplings:
        a, b = kinds[c.joint_a], kinds[c.joint_b]
        if not {a.name, b.name} <= set(jid): out.append(f"coupling '{c.name}' LEFT OUT, because one of its joints was not exported as a joint"); continue
        if c.kind == "ratio": D.add(f"COUPLER/{D.id('COUPLER')}", f"JOINTS = {jid[a.name]}, {jid[b.name]}", "TYPE = " + ":".join("T" if x.kind in LINEAR else "R" for x in (a, b)), f"SCALES = {num(c.params['ratio'])}, -1", name=c.name); continue
        if c.kind == "cam": out.append(f"coupling '{c.name}': cam LEFT OUT"); continue
        if pid[a.a] != pid[b.a]: out.append(f"coupling '{c.name}' LEFT OUT: both joints must have the same part A (the carrier)"); continue
        jt = engine.joint_map[c.name]; B = M.bodies[jt.i]; P = B.r + B.A @ jt.s_i; h = np.array(a.axis, float) / np.linalg.norm(a.axis); r = P - np.array(a.point); r = r - (r @ h) * h
        cv = D.marker(pid[a.a], P, frame(cross(h, r), h)); D.add(f"GEAR/{D.id('GEAR')}", f"JOINTS = {jid[a.name]}, {jid[b.name]}", f"CV = {cv}", name=c.name)
        if c.params.get("pressure_angle"): out.append(f"coupling '{c.name}': the pressure angle is left out, so the force that pushes the gears apart is missing")

    D.title("FORCES"); g = np.zeros(3)
    def slow(k, x, n, low): u = f"MIN(ABS({x})/{num(low)}, 1)"; return f"-{num(k)}*MAX(ABS({x}), {num(low)})**({num(n)})*SIGN({u}*(1.5-0.5*{u}**2), {x})"      # damper with a negative exponent, as core.damping
    power = lambda k, x, n: f"-{num(k)}*({x})" if n == 1 else f"-{num(k)}*SIGN(ABS({x})**{num(n)}, {x})"
    for f in sc.forces:
        p = f.params
        if f.kind == "gravity": g = np.array(p["g"], float); continue
        if f.kind in ("spring", "torsion"):
            tors = f.kind == "torsion"; qa, qb = (p["point"],) * 2 if tors else (p["point_a"], p["point_b"]); R = frame(p["axis"]) if tors else None; I, J = D.marker(pid[p["b"]], qb, R), D.marker(pid[p["a"]], qa, R)
            if pid[p["a"]] == pid[p["b"]]: out.append(f"spring '{f.name}': between two fixed parts, not needed"); continue
            L0 = p.get("free_angle", 0.0) if tors else p.get("free_length"); L0 = float(np.linalg.norm(np.subtract(qb, qa))) if L0 is None else L0; x, v = (f"AZ({I}, {J})", f"WZ({I}, {J}, {J})") if tors else (f"DM({I}, {J})", f"VR({I}, {J})")
            x = f"{x} {'-' if L0 >= 0 else '+'} {num(abs(L0))}"; t = [slow(p[k], y, p["c_exp"], W_LOW if tors else V_LOW) if k == "c" and p.get("c_exp", 1.0) < 0 else power(p[k], y, p.get(k + "_exp", 1.0)) for k, y in (("k", x), ("c", v)) if p.get(k)]; D.add(f"SFORCE/{D.id('SFORCE')}", "ROTATION" if tors else "TRANSLATION", f"I = {I}", f"J = {J}", "FUNCTION = " + (" ".join(t) or "0"), name=f.name); continue
        fn = force_function(p.get("magnitude", 0.0))
        if getattr(getattr(fn, "f", fn), "refs", None): out.append(f"force '{f.name}' LEFT OUT: its expression uses results"); continue
        if pid[p["part"]] == 1 and (not p.get("reaction") or pid[p["reaction"]] == 1): out.append(f"force '{f.name}': acts on fixed parts only, not needed"); continue
        d = np.array(p["direction"], float); re_ = p.get("reaction"); other = pid[re_] if re_ else 1; I = D.marker(pid[p["part"]], p["point"])
        if re_ and not p.get("torque"): J = D.marker(other, p.get("reaction_point", p["point"])); D.add(f"SFORCE/{D.id('SFORCE')}", "TRANSLATION", f"I = {I}", f"J = {J}", f"FUNCTION = {D.time(fn)}", name=f.name); continue
        fr = p.get("frame", "world"); on = {"world": 1, "body": pid[p["part"]]}.get(fr) or pid[p["frame_part"]]; RM = D.marker(on, p["point"], frame(d)); J = D.id("MARKER"); D.add(f"MARKER/{J}", f"PART = {other}", "FLOATING")
        t = D.time(fn, float(np.linalg.norm(d))); c = "TZ" if p.get("torque") else "FZ"
        D.add(f"GFORCE/{D.id('GFORCE')}", f"I = {I}", f"JFLOAT = {J}", f"RM = {RM}", *(f"{q} = {t if q == c else 0}" + ("" if q == "TZ" else "\\") for q in ("FX", "FY", "FZ", "TX", "TY", "TZ")), name=f.name)
    D.add("ACCGRAV/", *(f"{a}GRAV = {num(x)}" for a, x in zip("IJK", g)))
    for n in contacts: out.append(f"contact '{n}' LEFT OUT: Adams needs the shapes as Parasolid files, which this program cannot write")
    if sc.events: out.append("the events are left out: " + ", ".join(e.name for e in sc.events))
    if sc.step_path: out.append("part shapes are not in this file; import them from the STEP file if pictures are wanted")
    D.title("OUTPUT"); D.add("OUTPUT/", "REQSAVE", "GRSAVE"); D.add("RESULTS/", "XRF")
    head = ["Motion analysis study, exported to an Adams/Solver dataset", "!", "! Lengths in m, masses in kg, forces in N.", "! This file has not been checked with Adams itself."] + (["! Left out or changed:"] + [("!   - " if k == 0 else "!     ") + l for x in out for k, l in enumerate(textwrap.wrap(x.encode("ascii", "replace").decode(), 72))] if out else [])
    with open(path, "w", encoding="ascii", newline="\n") as fh: fh.write("\n".join(head + D.lines + ["!", "END", ""]))
    base = os.path.splitext(path)[0]; n = os.path.basename(base); how = "KINEMATICS" if M.dof()[0] == 0 else "DYNAMICS"
    with open(base + ".acf", "w", encoding="utf-8", newline="\n") as fh: fh.write("\n".join([n, n] + ([f"INTEGRATOR/GSTIFF, ERROR = 1E-6, HMAX = {num(min(sc.dt, STOP_PERIOD / 10) if elastic else sc.dt)}"] if how == "DYNAMICS" else []) + [f"SIMULATE/{how}, END = {num(sc.t_end)}, DTOUT = {num(sc.dt)}", "STOP", ""]))
    return out
