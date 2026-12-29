"""Acceleration servo, accuracy setting, units, poses during the run."""
import math
import numpy as np
import pytest
from motion.engine import NativeEngine
from motion.events import SHAPES, SHAPES2
from motion.loads import balance
from motion.project import Project
from motion.quantities import CHOICES, curve, in_units
from motion.scene import EventDef, ForceDef, GroupDef, JointDef, Scene
import test_contact as TC
import trimesh
from test_events import E, run, slide, speed


@pytest.mark.parametrize("name", list(SHAPES))
def test_second_integral(name):
    S, SS, h = SHAPES[name][3], SHAPES2[name], 1e-5
    assert SS(0.0) == pytest.approx(0, abs=1e-15)
    for x in (.01, .2, .4999, .5001, .7, .99): assert (SS(x + h) - SS(x - h)) / 2 / h == pytest.approx(S(x), abs=1e-7)


@pytest.mark.parametrize("engine,tol", [("smooth", 1e-7), ("elastic", 2e-5), ("rigid", 3e-4)])
def test_acceleration_servo(engine, tol):
    """From 0.1 m/s: the acceleration rises linearly to 2 m/s^2 within 0.2 s, stays there, then at 0.5 s jumps to -1 m/s^2."""
    sc = slide(speed(0.1), engine); sc.events = [E("up", dict(kind="time", at=.1), dict(on="motor", target="s", op="accelerate", value=2.0, duration=.2, profile="Linear")), E("down", dict(kind="time", at=.5), dict(on="motor", target="s", op="accelerate", value=-1.0, duration=0.0))]
    r, x, v = run(sc, .8); F = r.motor_effort["s"]; v5 = .1 + .2 + .4
    assert v[30] == pytest.approx(.3, abs=tol) and v[50] == pytest.approx(v5, abs=tol) and v[80] == pytest.approx(v5 - .3, abs=tol)
    assert x[30] == pytest.approx(.03 + 2 * .2**2 / 6, abs=tol) and x[80] == pytest.approx(.03 + .04 / 3 + .3 * .2 + .04 + v5 * .3 - .045, abs=tol)
    assert np.allclose(F[[20, 40, 60, 75]], [1, 2, -1, -1], atol=5e-3 if engine == "rigid" else 1e-5) and not r.notes and max(balance(r, sc)["block"]) < 1e-6


def test_acceleration_starts_from_the_present_one():
    sc = slide(speed(0.0)); sc.events = [E("a", dict(kind="time", at=.0), dict(on="motor", target="s", op="accelerate", value=2.0, duration=0.0)), E("b", dict(kind="time", at=.2), dict(on="motor", target="s", op="accelerate", value=4.0, duration=.2, profile="Cubic")),
                                          E("c", dict(kind="time", at=.6), dict(on="motor", target="s", op="off")), E("d", dict(kind="time", at=.7), dict(on="motor", target="s", op="accelerate", value=1.0, duration=.1, profile="Linear"))]
    r, x, v = run(sc, .9); F = r.motor_effort["s"]
    assert np.allclose(F[[10, 30, 50, 65, 75, 85]], [2, 3, 4, 0, .5, 1], atol=1e-6) and v[90] == pytest.approx(.4 + .6 + .8 + .05 + .1, abs=1e-7)


def fall(model, acc):
    """Free block on a slide pushed by a force sin(9 t); returns the largest error of the position."""
    sc = slide(None, model, [ForceDef("f", "applied", dict(part="block", point=[0, 0, 0], direction=[1, 0, 0], magnitude=dict(kind="expression", text="SIN(9*t)")))]); sc.settings["accuracy"] = acc
    r, x, v = run(sc, 1.0); t = r.t; return np.abs(x - (t / 9 - np.sin(9 * t) / 81)).max(), r


@pytest.mark.parametrize("model,gain", [("elastic", 3), ("rigid", 1.7)])
def test_accuracy_reduces_the_error(model, gain):
    e = [fall(model, a)[0] for a in ("normal", "high", "very high")]; print(e)
    assert e[1] < e[0] / gain and e[2] < e[1] / gain


def test_unknown_accuracy_refused():
    with pytest.raises(ValueError, match="accuracy"): fall("smooth", "best")


@pytest.mark.parametrize("unit,choice,k,name", [("mm", dict(length="in"), 1 / 25.4, "in"), ("mm/s²", dict(length="m"), 1e-3, "m/s²"), ("N", dict(force="lbf"), .22480894, "lbf"), ("N·m", {"moment": "lbf·in"}, 8.8507458, "lbf·in"),
    ("rad/s", {"angular speed": "rpm"}, 9.5492966, "rpm"), ("rad/s²", {"angular speed": "rpm"}, 57.29578, "deg/s²"), ("deg", dict(angle="rad"), .0174532925, "rad"), ("J", dict(length="in"), 1, "J"), ("mm", {}, 1, "mm")])
def test_units(unit, choice, k, name): f, n = in_units(choice, unit); assert f == pytest.approx(k, rel=1e-7) and n == name


def test_curve_units_and_saving():
    sc = slide(speed(.1)); sc.events = [E("a", dict(kind="time", at=0.), dict(on="motor", target="s", op="accelerate", value=2.0, duration=0.0))]; sc.events[0].note = "start"; pr = Project(sc); r, x, v = run(sc, .2); sc.settings["units"].update(length="in", force="lbf")
    c = dict(category="Displacement / Velocity / Acceleration", name="Linear velocity", target="block", comp="X"); t, y, lab = curve(r, pr, c); assert np.allclose(y * .0254, v) and lab.endswith("(in/s)")
    t, y, lab = curve(r, pr, dict(category="Forces", name="Motor force / torque", target="s")); assert np.allclose(y[2:-1], 2 / 4.4482216, rtol=1e-6) and lab == "Motor force [s] (lbf)"
    q = Scene.from_json(sc.to_json()); assert q.settings == sc.settings and q.events == sc.events
    import json; d = json.loads(sc.to_json()); d.pop("settings"); d["events"][0].pop("note"); q = Scene.from_json(json.dumps(d)); assert q.settings["accuracy"] == "normal" and q.settings["mesh_tol"] == .02 and q.settings["units"]["length"] == "mm"
    assert all(q.settings["units"][k] in v for k, v in CHOICES.items())


@pytest.mark.parametrize("engine", ["smooth", "elastic", "rigid"])
def test_poses_during_the_run(engine):
    sc = slide(speed(.5), engine); TC.add_part(sc, "rider", trimesh.creation.box((.02, .02, .02)), 1000); sc.groups = [GroupDef("g", ["block", "rider"])]; got = []
    r = NativeEngine().run(sc, .2, .01, live=lambda poses: got.append(poses())); assert len(got) == len(r.t)
    for n in ("block", "rider"): assert np.allclose([g[n][0, 3] for g in got], .5 * r.t, atol=1e-6) and np.allclose([g[n][:3, :3] for g in got], np.eye(3), atol=1e-9)
