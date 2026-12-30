"""Event-based motion: tasks that act on motors, forces and joints when a trigger fires (EventDef in scene.py).

Triggers (SolidWorks help c_task_triggers): time, another event (its start or end), joint travel or distance between two points
('dimension'), a part crossing a line ('proximity'), two parts overlapping ('interference'). All but time can have a delay.
Actions (r_event_based_motion_view): motor or force on, off, change, stop; motor move (displacement servo), accelerate (acceleration servo: from the present acceleration to the value, then constant); joint off, on; stop the study.
Profiles of a change: r_feature_change_action_profiles.

Own choices, because the help does not say: 'off' leaves a motor's joint free to move, 'stop' holds it. A motor or force whose first action
in the list is 'on' is off before that. An event fires once unless it is set to repeat; it repeats when its condition becomes true again.
If a speed has to jump, the parts get the momentum change of a rigid jerk (mass weighted) and a note is given, since the force is infinite.
"""
from __future__ import annotations

import csv
import heapq
import math

import numpy as np

from .functions import Function
from .interference import MIN_DEPTH, regions
from .scene import LINEAR

_pi = math.pi
# name -> shape s(x), s', s'', integral of s, for x = 0..1
SHAPES = {
    "Linear": (lambda x: x, lambda x: 1.0, lambda x: 0.0, lambda x: x * x / 2),
    "Constant Acceleration": (lambda x: 2 * x * x if x < .5 else 1 - 2 * (1 - x)**2, lambda x: 4 * x if x < .5 else 4 * (1 - x), lambda x: 4.0 if x < .5 else -4.0,
                              lambda x: 2 * x**3 / 3 if x < .5 else x - .5 + 2 * (1 - x)**3 / 3),
    "Cycloidal": (lambda x: x - math.sin(2 * _pi * x) / (2 * _pi), lambda x: 1 - math.cos(2 * _pi * x), lambda x: 2 * _pi * math.sin(2 * _pi * x),
                  lambda x: x * x / 2 + (math.cos(2 * _pi * x) - 1) / (4 * _pi**2)),
    "Harmonic": (lambda x: (1 - math.cos(_pi * x)) / 2, lambda x: _pi / 2 * math.sin(_pi * x), lambda x: _pi**2 / 2 * math.cos(_pi * x), lambda x: x / 2 - math.sin(_pi * x) / (2 * _pi)),
    "Cubic": (lambda x: 3 * x * x - 2 * x**3, lambda x: 6 * x * (1 - x), lambda x: 6 - 12 * x, lambda x: x**3 - x**4 / 2),
}


def task_table(scene, log=()):
    """Rows (dict) of the task table, with the start and end times of the last run (log = RunResult.events; several if a task repeated)."""
    lin = lambda n: any(j.name == n and j.kind in LINEAR for j in scene.joints); out = []
    for e in scene.events:
        t, a = e.trigger, e.action; k, on, op, tg = t["kind"], a["on"], a.get("op", ""), a.get("target", ""); g = lambda key, s=1.0: f"{t[key] * s:g}"
        jl = k == "joint" and lin(t["joint"]); what = {"time": lambda: "Time", "event": lambda: t["event"], "joint": lambda: f"{t['joint']} {'travel' if jl else 'angle'}", "distance": lambda: f"Distance {t['part_a']} - {t['part_b']}",
                "line": lambda: f"{t['part']} on a line", "interference": lambda: f"Overlap {t['part_a']} - {t['part_b']}"}[k]()
        sign = "<=" if t.get("when", "above" if k == "joint" else "below") == "below" else ">="
        cond = {"time": lambda: "", "event": lambda: "Task " + t.get("when", "end"), "joint": lambda: f"{sign} {g('value', 1e3 if jl else 180 / _pi)} {'mm' if jl else 'deg'}", "distance": lambda: f"{sign} {g('value', 1e3)} mm"}.get(k, lambda: "Begins" if t.get("when", "on") == "on" else "Ends")()
        T = a.get("duration", 0.0) if op in ("change", "accelerate", "move") or (on, op) == ("motor", "stop") else 0.0
        f, u = (1.0, "N or N·m") if on == "force" else {"change": (1e3, "mm/s") if lin(tg) else (30 / _pi, "rpm"), "accelerate": (1e3, "mm/s²") if lin(tg) else (180 / _pi, "deg/s²"), "move": (1e3, "mm") if lin(tg) else (180 / _pi, "deg")}.get(op, (1.0, ""))
        S = [x["t"] for x in log if x["event"] == e.name]
        out.append({"Name": e.name, "Description": e.note, "Trigger": what, "Condition": cond, "Time/Delay (s)": t.get("at", 0.0) if k == "time" else t.get("delay", 0.0), "Feature": tg or "Study", "Action": "stop" if on == "study" else op,
                    "Value": f"{a.get('value', 0.0) * f:g} {u}" if op in ("change", "accelerate", "move") else "", "Duration (s)": T, "Profile": a.get("profile", "Cubic") if T else "", "Start (s)": S, "End (s)": [x + T for x in S]})
    return out


def save_task_table(path, rows):
    """CSV for a spreadsheet; one line per start of a task."""
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:                                    # with a mark, so that spreadsheets show the units correctly
        w = csv.writer(fh); keys = list(rows[0]) if rows else []; w.writerow(keys)
        for r in rows:
            for s, e in zip(r["Start (s)"], r["End (s)"]) if r["Start (s)"] else [("", "")]: w.writerow([s if k == "Start (s)" else e if k == "End (s)" else r[k] for k in keys])


class Switched(Function):
    """A function that events replace from a given time on; the past stays as it was."""
    def __init__(self, f): self.f0 = f; self.p = [(-math.inf, (f.value, f.d1, f.d2))]
    def _f(self, t): return next(f for t0, f in reversed(self.p) if t >= t0)
    def value(self, t): return self._f(t)[0](t)
    def d1(self, t): return self._f(t)[1](t)
    def d2(self, t): return self._f(t)[2](t)
    def at(self, t, S): return self.f0.at(t, S) if hasattr(self.f0, "at") and t < min([q[0] for q in self.p[1:]], default=math.inf) else self.value(t)
    def set(self, t0, value, d1, d2): self.p.append((t0, (value, d1, d2)))


def _speed_change(t0, x0, v0, v1, T, shape):
    s, s1, _, S = SHAPES[shape]; dv = v1 - v0
    if T <= 0: return (lambda t: x0 + v1 * (t - t0)), (lambda t: v1), (lambda t: 0.0)
    def val(t):
        x = (t - t0) / T
        return x0 + v0 * (t - t0) + dv * (T * S(x) if x < 1 else T * S(1.0) + (t - t0 - T))
    return val, (lambda t: v0 + dv * s((t - t0) / T) if t < t0 + T else v1), (lambda t: dv / T * s1((t - t0) / T) if t < t0 + T else 0.0)


# integral over x of the integral of s, used by an acceleration that changes by a profile
SHAPES2 = {
    "Linear": lambda x: x**3 / 6,
    "Constant Acceleration": lambda x: x**4 / 6 if x < .5 else x * x / 2 - x / 2 + 7 / 48 - (1 - x)**4 / 6,
    "Cycloidal": lambda x: x**3 / 6 + (math.sin(2 * _pi * x) / (2 * _pi) - x) / (4 * _pi**2),
    "Harmonic": lambda x: x * x / 4 - (1 - math.cos(_pi * x)) / (2 * _pi**2),
    "Cubic": lambda x: x**4 / 4 - x**5 / 10,
}


def _acc_change(t0, x0, v0, a0, a1, T, shape):
    """Acceleration from a0 to a1 within T, then constant."""
    s, _, _, S = SHAPES[shape]; SS = SHAPES2[shape]; d = a1 - a0
    def parts(t):                                           # integrals of the profile: speed and travel per unit of d
        u = t - t0
        if T <= 0: return u, u * u / 2
        if u < T: return T * S(u / T), T * T * SS(u / T)
        r = u - T; return T * S(1.0) + r, T * T * SS(1.0) + T * S(1.0) * r + r * r / 2
    return (lambda t: x0 + v0 * (t - t0) + a0 * (t - t0)**2 / 2 + d * parts(t)[1]), (lambda t: v0 + a0 * (t - t0) + d * parts(t)[0]), (lambda t: a0 + d * s((t - t0) / T) if t < t0 + T else a1)


def _value_change(t0, a, b, T, shape):
    s, s1, s2, _ = SHAPES[shape]; d = b - a
    inside = lambda t: T > 0 and t < t0 + T
    return (lambda t: a + d * s((t - t0) / T) if inside(t) else b), (lambda t: d / T * s1((t - t0) / T) if inside(t) else 0.0), (lambda t: d / T**2 * s2((t - t0) / T) if inside(t) else 0.0)


def crosses_line(shape, r, A, p, d, L):
    """True if the segment from p along the unit vector d, length L, touches or lies in the part."""
    o, u = A.T @ (p - r), A.T @ d; T = shape.verts[shape.faces]; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    h = np.cross(u, e2); det = np.einsum("ij,ij->i", e1, h); ok = np.abs(det) > 1e-30; e1, e2, h, det, s = e1[ok], e2[ok], h[ok], det[ok], o - T[ok, 0]
    a = np.einsum("ij,ij->i", s, h) / det; q = np.cross(s, e1); b = q @ u / det; w = np.einsum("ij,ij->i", e2, q) / det
    hit = (a >= 0) & (b >= 0) & (a + b <= 1) & (w >= 0)
    if np.any(hit & (w <= L)): return True
    P = T - o; n = np.linalg.norm(P, axis=2)                          # start point inside the part: solid angle of the surface is 4 pi, else 0
    num = np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])); dot = lambda i, j: np.einsum("ij,ij->i", P[:, i], P[:, j])
    return bool(abs(np.arctan2(num, n[:, 0] * n[:, 1] * n[:, 2] + dot(0, 1) * n[:, 2] + dot(1, 2) * n[:, 0] + dot(2, 0) * n[:, 1]).sum()) > _pi)


class EventRunner:
    """Used by the three integrators. begin(S) -> S; next_time(); first(state, t0, t1) -> time of the first trigger or None; fire(S, t) -> S."""

    def __init__(self, model, scene, joint_map, motors, forces, shapes, body):
        self.M, self.joints, self.motors, self.forces, self.shapes = model, joint_map, motors, forces, shapes
        self.defs = {e.name: e for e in scene.events}; self.queue = []; self.n = 0; self.log = []; self.notes = []; self.stopped = None
        self.done, self.level, self.test, self.coord, self.burst = set(), {}, {}, {}, 0; self.dt = scene.dt
        if len(self.defs) != len(scene.events): raise ValueError("two events have the same name")
        def coord(n):
            if n not in self.joints: raise ValueError(f"joint '{n}' does not exist")
            jt = self.joints[n]
            if jt.coord is not None: return jt.coord
            if jt.axis_i is None or jt.kind not in ("revolute", "prismatic", "cylindrical", "screw"): raise ValueError(f"joint '{n}' has no single motion")
            if n not in self.coord: self.coord[n] = model.trans_coord(jt) if jt.kind == "prismatic" else model.rot_coord(jt)
            return self.coord[n]
        first = {}
        for e in scene.events:
            tr, ac = e.trigger, e.action; k = tr["kind"]
            try:
                if k == "time": self._push(tr["at"], e.name)
                elif k == "event":
                    if tr["event"] not in self.defs: raise ValueError(f"event '{tr['event']}' does not exist")
                elif k == "joint": self.test[e.name] = self._joint(coord(tr["joint"]), tr)
                elif k == "distance":
                    a, b = body(tr["part_a"]), body(tr["part_b"]); self.test[e.name] = self._dist(a.index, a.local_point(np.array(tr["point_a"], float)), b.index, b.local_point(np.array(tr["point_b"], float)), tr)
                elif k == "line": self.test[e.name] = self._line(body(tr["part"]).index, tr)
                elif k == "interference": self.test[e.name] = self._over(body(tr["part_a"]).index, body(tr["part_b"]).index, tr)
                else: raise ValueError(f"unknown trigger '{k}'")
                on, op, tg = ac["on"], ac.get("op"), ac.get("target")
                if on == "motor":
                    if tg not in motors: raise ValueError(f"there is no motor on joint '{tg}'")
                    coord(tg)
                elif on == "force":
                    if tg not in forces: raise ValueError(f"force '{tg}' does not exist")
                elif on == "joint":
                    if tg not in self.joints: raise ValueError(f"joint '{tg}' does not exist")
                    if self.joints[tg].flex: raise ValueError(f"joint '{tg}' is a bushing and cannot be switched")
                    if self.joints[tg].driver is not None: coord(tg)
                elif on != "study": raise ValueError(f"unknown action on '{on}'")
                if on != "study" and op not in dict(motor=("on", "off", "change", "accelerate", "stop", "move"), force=("on", "off", "change"), joint=("on", "off"))[on]: raise ValueError(f"'{op}' is not possible for a {on}")
                if ac.get("profile", "Cubic") not in SHAPES: raise ValueError(f"unknown profile '{ac['profile']}'")
            except (KeyError, StopIteration) as ex: raise ValueError(f"event '{e.name}': missing or unknown entry {ex}")
            except ValueError as ex: raise ValueError(f"event '{e.name}': {ex}")
            if on != "study" and (on, tg) not in first: first[on, tg] = op
        for (on, tg), op in first.items():
            if op != "on": continue
            if on == "motor": model.off.add(id(self.joints[tg].driver))
            elif on == "force": forces[tg].set(-1.0, *(lambda t: 0.0,) * 3)
            else: model.off.update(id(c) for c in self.joints[tg].constraints)

    # -- conditions
    def _joint(self, c, tr): v = tr["value"]; return (lambda S: c.value(S) >= v) if tr.get("when", "above") == "above" else (lambda S: c.value(S) <= v)
    def _dist(self, i, si, j, sj, tr):
        v = tr["value"]; f = lambda S: np.linalg.norm(S.r[i] + S.A[i] @ si - S.r[j] - S.A[j] @ sj)
        return (lambda S: f(S) >= v) if tr.get("when", "below") == "above" else (lambda S: f(S) <= v)
    def _line(self, i, tr):
        d = np.array(tr["direction"], float); n = np.linalg.norm(d)
        if n == 0: raise ValueError("the line has no direction")
        p, d, L, off = np.array(tr["point"], float), d / n, tr["range"], tr.get("when", "on") == "off"
        return lambda S: crosses_line(self.shapes[i], S.r[i], S.A[i], p, d, L) != off
    def _over(self, i, j, tr):
        off, m = tr.get("when", "on") == "off", tr.get("min_depth", MIN_DEPTH)
        return lambda S: bool(regions(self.shapes[i], S.r[i], S.A[i], self.shapes[j], S.r[j], S.A[j], m)) != off

    # -- timing
    def _push(self, t, name, what="start"): self.n += 1; heapq.heappush(self.queue, (float(t), self.n, name, what))
    def next_time(self): return self.queue[0][0] if self.queue else math.inf

    def begin(self, S):
        for n, f in self.test.items():
            self.level[n] = f(S)
            if self.level[n]: self._trigger(n, 0.0)
        return self.fire(S, 0.0)

    def _trigger(self, name, t):
        e = self.defs[name]
        if name in self.done and not e.repeat: return
        self.done.add(name); self._push(t + e.trigger.get("delay", 0.0), name)

    def _live(self): return [n for n in self.test if n not in self.done or self.defs[n].repeat]

    def first(self, state, t0, t1):
        """Time in (t0, t1] at which a condition becomes true; conditions are looked at every tenth of an output step."""
        live = self._live()
        if not live: return None
        lo = t0
        for hi in np.linspace(t0, t1, max(1, math.ceil((t1 - t0) / (0.1 * self.dt) - 1e-9)) + 1)[1:]:
            S = state(hi); new = {n: self.test[n](S) for n in live}; up = [n for n in live if new[n] and not self.level[n]]
            if up:
                a, b = lo, hi
                while b - a > 1e-10 + 1e-14 * b:
                    m = 0.5 * (a + b); S = state(m)
                    if any(self.test[n](S) for n in up): b = m
                    else: a = m
                S = state(b)
                for n in live:
                    v = self.test[n](S)
                    if v and not self.level[n]: self._trigger(n, b)
                    self.level[n] = v
                return float(b)
            self.level.update(new); lo = hi
        return None

    def check(self, S, t):
        """For fixed steps: look at the conditions now."""
        for n in self._live():
            v = self.test[n](S)
            if v and not self.level[n]: self._trigger(n, t)
            self.level[n] = v

    # -- actions
    def fire(self, S, t):
        acted = 0
        while self.queue and self.queue[0][0] <= t + 1e-12 and self.stopped is None:
            _, _, name, what = heapq.heappop(self.queue)
            if what == "start":
                self._act(self.defs[name], S, t); acted += 1; T = self.defs[name].action.get("duration", 0.0)
                if any(e.trigger["kind"] == "event" and e.trigger["event"] == name for e in self.defs.values()): self._push(t + T, name, "end")
            for e in self.defs.values():
                if e.trigger["kind"] == "event" and e.trigger["event"] == name and e.trigger.get("when", "end") == what: self._trigger(e.name, t)
            if acted > 200: raise ValueError("events trigger each other without end; give one of them a delay")
        return self._jerk(S, t) if acted else S

    def _act(self, e, S, t):
        ac = e.action; on, op, tg = ac["on"], ac.get("op"), ac.get("target"); T, sh, v = ac.get("duration", 0.0), ac.get("profile", "Cubic"), ac.get("value", 0.0); off = self.M.off
        self.log.append(dict(t=float(t), event=e.name, action="stop the study" if on == "study" else f"{on} {tg}: {op}"))
        if on == "study": self.stopped = float(t); return
        if on == "force":
            f = self.forces[tg]; now = f.value(t)
            if op == "off": f.set(t, *(lambda _: 0.0,) * 3)
            elif op == "on": b = f.p[0][1]; f.set(t, *((lambda s, g=g: g(s - t)) for g in b))
            else: f.set(t, *_value_change(t, now, v, T, sh))
            return
        jt = self.joints[tg]; d = jt.driver
        if on == "joint":
            ids = {id(c) for c in jt.constraints}
            if op == "off": off.update(ids); return
            if d is not None:
                m = self.motors[tg]; k = self.coord[tg].value(S) - m.value(t); g = m._f(t); m.set(t, lambda s: g[0](s) + k, g[1], g[2])
            off -= ids; gap = max((np.abs(c.phi(S, t)).max() for c in jt.constraints), default=0.0)
            if gap > 1e-4: raise ValueError(f"event '{e.name}': joint '{tg}' cannot be switched on at t = {t:.4g} s, its parts are out of place by {gap:.2g} (m or rad)")
            return
        m, c = self.motors[tg], self.coord[tg]; x, r = float(c.value(S)), float(c.rate(S))
        if op == "off": off.add(id(d)); return
        a0 = 0.0 if id(d) in off else m.d2(t); off.discard(id(d))
        if op == "on": g = m.p[0][1]; x -= g[0](0.0); m.set(t, lambda s: x + g[0](s - t), lambda s: g[1](s - t), lambda s: g[2](s - t))
        elif op == "accelerate": m.set(t, *_acc_change(t, x, r, a0, v, T, sh))
        elif op == "move": m.set(t, *_value_change(t, x, x + v, T, sh))
        else: m.set(t, *_speed_change(t, x, r, 0.0 if op == "stop" else v, T, sh))

    def _jerk(self, S, t):
        """Bring the speeds in line with the joints and motors that are now active: momentum is exchanged only through them."""
        M = self.M; phi, G, vel, _ = M._assemble(S, t, False, True); k = M._independent_rows(G)
        if not len(k): return S
        u = np.concatenate([np.r_[S.v[b], S.w[b]] for b in M.dyn_idx]); Mi = np.zeros((M.nd, M.nd))
        for b in M.dyn_idx:
            c = M.col[b]; Mi[c:c + 3, c:c + 3] = np.eye(3) / M.bodies[b].mass; Mi[c + 3:c + 6, c + 3:c + 6] = np.linalg.inv(S.A[b] @ M.bodies[b].inertia @ S.A[b].T)
        g = G[k]; e = g @ u - vel[k]
        if np.abs(e).max() < 1e-7: return S
        u = u - Mi @ g.T @ np.linalg.solve(g @ Mi @ g.T, e)
        for b in M.dyn_idx: c = M.col[b]; S.v[b], S.w[b] = u[c:c + 3], u[c + 3:c + 6]
        if np.abs(e).max() > 1e-4: self.notes.append(f"'{self.log[-1]['event']}' at t = {t:.4g} s makes a speed jump. The force there would be infinite; it is missing from the results. A duration avoids this.")
        return S
