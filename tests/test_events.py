"""Event-based motion, overlap check over time and the crash log, against closed forms."""
import math, subprocess, sys
import numpy as np
import pytest
import trimesh
from motion.engine import NativeEngine
from motion.events import SHAPES
from motion.interference import find_interferences
from motion.loads import balance
from motion.scene import EventDef, ForceDef, JointDef, MotorDef, Scene
import test_contact as TC

g0 = 9.80665
def E(name, trigger, action, repeat=False): return EventDef(name, trigger, action, repeat)
def speed(v): return MotorDef("constant", dict(speed=v))


def slide(motor=None, engine="smooth", forces=()):
    """1 kg cube of 100 mm on a slide along x. engine: add a far away contact pair so that the other integrators are used."""
    sc = Scene(dt=0.01); TC.add_part(sc, "block", trimesh.creation.box((.1, .1, .1)), 1000)
    sc.joints = [JointDef("s", "prismatic", "ground", "block", [0, 0, 0], [1, 0, 0], motor)]; sc.forces = list(forces)
    if engine != "smooth":
        w = trimesh.creation.box((.1, .1, .1)); w.apply_translation((0, 5, 0)); TC.add_part(sc, "wall", w, 1000, fixed=True)
        sc.forces.append(ForceDef("c", "contact", dict(model=engine, parts=["block", "wall"])))
    return sc


def run(sc, T): r = NativeEngine().run(sc, T, sc.dt); return r, r.r[:, r.body("block"), 0], r.v[:, r.body("block"), 0]


@pytest.mark.parametrize("name", list(SHAPES))
def test_shapes(name):
    s, s1, s2, S = SHAPES[name]; h = 1e-6
    assert s(0.0) == pytest.approx(0) and s(1.0) == pytest.approx(1)
    for x in (.2, .45, .7):
        assert s1(x) == pytest.approx((s(x + h) - s(x - h)) / 2 / h, abs=1e-6) and s2(x) == pytest.approx((s1(x + h) - s1(x - h)) / 2 / h, abs=1e-5) and s(x) == pytest.approx((S(x + h) - S(x - h)) / 2 / h, abs=1e-6)


@pytest.mark.parametrize("engine,tol", [("smooth", 1e-8), ("elastic", 1e-6), ("rigid", 5e-5)])
def test_motor_stops_softly_at_a_position_then_returns(engine, tol):
    sc = slide(speed(0.1), engine)
    sc.events = [E("limit", dict(kind="joint", joint="s", value=0.05), dict(on="motor", target="s", op="stop", duration=0.2, profile="Cubic")),
                 E("back", dict(kind="event", event="limit", when="end", delay=0.05), dict(on="motor", target="s", op="move", value=-0.06, duration=0.2, profile="Cycloidal"))]
    r, x, v = run(sc, 1.0); ev = {e["event"]: e["t"] for e in r.events}
    assert ev["limit"] == pytest.approx(0.5, abs=3e-4 if engine == "rigid" else 1e-6) and ev["back"] == pytest.approx(ev["limit"] + 0.25, abs=1e-6)
    assert x[72] == pytest.approx(0.06, abs=tol) and x[-1] == pytest.approx(0.0, abs=tol) and not r.notes       # 0.05 + 0.1 * 0.2 / 2
    F = r.motor_effort["s"]; assert F[60] == pytest.approx(-0.1 * 1.5 / 0.2, rel=0.01) and F[30] == pytest.approx(0, abs=1e-6)     # brakes backwards, 1 kg


@pytest.mark.parametrize("engine", ["smooth", "elastic", "rigid"])
def test_motor_off_coasts_and_force_events(engine):
    sc = slide(speed(0.2), engine, [ForceDef("f", "applied", dict(part="block", point=[0, 0, 0], direction=[1, 0, 0], magnitude=3.0))])
    sc.events = [E("free", dict(kind="time", at=0.1), dict(on="motor", target="s", op="off")), E("push", dict(kind="event", event="free", when="start", delay=0.1), dict(on="force", target="f", op="on")),
                 E("less", dict(kind="time", at=0.3), dict(on="force", target="f", op="change", value=1.0, duration=0.1, profile="Linear")), E("none", dict(kind="time", at=0.505), dict(on="force", target="f", op="off"))]
    r, x, v = run(sc, 0.6)
    assert v[19] == pytest.approx(0.2, abs=1e-6) and v[-1] == pytest.approx(0.2 + 3 * 0.1 + 2 * 0.1 + 1 * 0.105, abs=3e-5)
    assert np.allclose(r.motor_effort["s"][12:], 0) and np.allclose(r.motor_effort["s"][2:9], 0, atol=1e-6) and r.constraint_residual.max() < 1e-9
    f = next(l for l in r.loads if l["source"] == "f")["force"][:, 0]; assert f[15] == 0 and f[25] == 3 and f[35] == pytest.approx(2) and f[45] == 1 and f[55] == 0
    if engine == "smooth": assert max(balance(r, sc)["block"]) < 1e-9


def test_line_sensor_distance_and_stop():
    sc = slide(speed(0.5)); tr = dict(kind="line", part="block", point=[0.2, -1, 0], direction=[0, 1, 0], range=2.0)
    sc.events = [E("seen", tr, dict(on="motor", target="s", op="change", value=0.25, duration=0.0)), E("gone", {**tr, "when": "off", "delay": 0.0}, dict(on="motor", target="s", op="stop", duration=0.0)),
                 E("near", dict(kind="distance", part_a="block", point_a=[0, 0, 0], part_b="ground", point_b=[0.24, 0, 0], value=0.02), dict(on="study"))]
    sc.events[1].trigger["when"] = "off"
    r, x, v = run(sc, 2.0); ev = {e["event"]: e["t"] for e in r.events}
    assert "gone" in ev and ev["gone"] == 0.0                                                  # line is clear at the start: an 'off' trigger fires at once
    sc.events.pop(1); r, x, v = run(sc, 2.0); ev = {e["event"]: e["t"] for e in r.events}
    assert ev["seen"] == pytest.approx(0.3, abs=1e-6) and ev["near"] == pytest.approx(0.3 + 0.07 / 0.25, abs=1e-6) and r.t[-1] == pytest.approx(0.58)
    assert any("speed jump" in n for n in r.notes)
    sc.events[0].trigger["range"] = 0.5; assert not [e for e in run(sc, 0.5)[0].events if e["event"] == "seen"]                              # line too short
    from motion.contact import CollisionShape
    from motion.events import crosses_line
    s = CollisionShape(sc.collision["block"]["v"], sc.collision["block"]["f"]); z = np.zeros(3); y = np.array([0, 1.0, 0])
    assert crosses_line(s, z, np.eye(3), z, y, 0.01) and not crosses_line(s, z, np.eye(3), 2 * y, y, 5.0)                                    # wholly inside; pointing away


def test_repeat_moves_back_and_forth():
    sc = slide(speed(0.5)); st = lambda v: dict(on="motor", target="s", op="change", value=v, duration=0.0)
    sc.events = [E("right", dict(kind="joint", joint="s", value=0.1), st(-0.5), True), E("left", dict(kind="joint", joint="s", value=0.0, when="below"), st(0.5), True)]
    sc.events[1].trigger["value"] = -0.1; r, x, v = run(sc, 2.0)
    assert [e["event"] for e in r.events] == ["right", "left"] * 2 + ["right"] and x.max() < 0.1 + 1e-6 and x.min() > -0.1 - 1e-6
    assert [e["t"] for e in r.events] == pytest.approx([.2, .6, 1.0, 1.4, 1.8], abs=1e-5)


@pytest.mark.parametrize("engine", ["smooth", "rigid"])
def test_release_and_catch_a_part(engine):
    sc = slide(None, engine, [ForceDef("g", "gravity", dict(g=[-g0, 0, 0]))]); sc.joints.append(JointDef("hold", "fixed", "ground", "block", [0, 0, 0]))
    sc.events = [E("drop", dict(kind="time", at=0.2), dict(on="joint", target="hold", op="off"))]
    r, x, v = run(sc, 0.4); k = r.joint_names.index("hold")
    assert r.joint_force[10, k, 0] == pytest.approx(1 * g0, rel=1e-6) and np.allclose(r.joint_force[22:, k], 0) and x[-1] == pytest.approx(-g0 * 0.02, abs=1e-6)
    sc.events.append(E("grab", dict(kind="time", at=0.3), dict(on="joint", target="hold", op="on")))
    with pytest.raises(ValueError, match="out of place"): run(sc, 0.4)
    sc.events[1].trigger["at"] = 0.1; r, x, v = run(sc, 0.15); assert abs(x[-1]) < 1e-9 and len(r.events) == 1      # already on: nothing changes


def test_locking_a_spinning_joint_shares_momentum():
    """Disc 1 spins, disc 2 rests on its own hinge; at 0.1 s both are locked together: J1 w = (J1 + J2) w'."""
    sc = Scene(dt=0.01)
    for n, z, R in (("d1", 0, .05), ("d2", .05, .08)): m = trimesh.creation.cylinder(R, .02, sections=64); m.apply_translation((0, 0, z)); TC.add_part(sc, n, m, 7850)
    sc.part("d1").initial_angular_velocity = [0, 0, 10.0]; sc.joints = [JointDef(n + "j", "revolute", "ground", n, [0, 0, 0], [0, 0, 1]) for n in ("d1", "d2")] + [JointDef("clutch", "parallel", "d1", "d2", [0, 0, 0], [1, 0, 0])]
    sc.events = [E("in", dict(kind="time", at=2 * math.pi / 10), dict(on="joint", target="clutch", op="on"))]                                  # after exactly one turn
    r = NativeEngine().run(sc, 0.7, 0.01); J1, J2 = (sc.part(n).inertia[2][2] for n in ("d1", "d2")); w = r.w[:, [r.body("d1"), r.body("d2")], 2]
    assert np.allclose(w[60], [10, 0], atol=1e-9) and np.allclose(w[-1], J1 * 10 / (J1 + J2), rtol=1e-6) and r.notes


def test_bad_events_are_refused_and_study_round_trips():
    sc = slide(speed(0.1))
    for ev, msg in ((E("a", dict(kind="joint", joint="x", value=0), dict(on="study")), "joint 'x'"), (E("a", dict(kind="time", at=0), dict(on="motor", target="q", op="on")), "no motor"),
                    (E("a", dict(kind="event", event="b"), dict(on="study")), "event 'b'"), (E("a", dict(kind="time", at=0), dict(on="force", target="q", op="on")), "force 'q'")):
        sc.events = [ev]
        with pytest.raises(ValueError, match=msg): NativeEngine().run(sc, 0.1, 0.01)
    sc.events = [E("a", dict(kind="time", at=0.05), dict(on="motor", target="s", op="stop")), E("p", dict(kind="event", event="q", when="start"), dict(on="motor", target="s", op="on")), E("q", dict(kind="event", event="p", when="start"), dict(on="motor", target="s", op="on"))]
    s2 = Scene.from_json(sc.to_json()); assert s2.events == sc.events
    sc.events[0].action["op"] = "change"; sc.events += [E("z", dict(kind="event", event="a"), dict(on="motor", target="s", op="on"))]; NativeEngine().run(sc, 0.1, 0.01)


def test_overlap_over_time_volume_and_first_frame():
    sc = slide(speed(0.1)); w = trimesh.creation.box((.1, .06, .04)); w.apply_translation((.12, 0, 0)); TC.add_part(sc, "wall", w, 1000, fixed=True)
    r, x, v = run(sc, 0.5); hits = find_interferences(r, sc, ["block", "wall"])
    for h in hits: d = 0.1 * h["t"] - 0.02; assert h["volume"] == pytest.approx(d * .06 * .04, rel=1e-6) and h["centre"][0] == pytest.approx(0.07 + d / 2, abs=1e-9)
    assert hits[0]["t"] == pytest.approx(0.21) and len(hits) == 30 and len(find_interferences(r, sc, ["block", "wall"], first_only=True)) == 1
    sc.events = [E("hit", dict(kind="interference", part_a="block", part_b="wall", min_depth=1e-6), dict(on="motor", target="s", op="stop"))]
    r, x, v = run(sc, 0.5); assert r.events[0]["t"] == pytest.approx(0.2, abs=2e-5) and x[-1] == pytest.approx(0.02, abs=2e-6)


def test_crash_leaves_a_trace(tmp_path):
    f = tmp_path / "motion.log"; code = f"import sys; sys.path.insert(0, '.'); from motion.crashlog import enable; enable(r'{f}'); "
    subprocess.run([sys.executable, "-c", code + "import faulthandler; faulthandler._sigsegv()"], capture_output=True)
    t = f.read_text(); assert "program started" in t and "fatal" in t.lower() and "<module>" in t
    subprocess.run([sys.executable, "-c", code + "1/0"], capture_output=True); assert "ZeroDivisionError" in f.read_text()
