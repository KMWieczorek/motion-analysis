"""Expressions with the functions of the SolidWorks help, results in expressions, function files and the material table."""
import json, math
import numpy as np
import pytest
from motion import materials
from motion.engine import NativeEngine
from motion.expressions import FUNCTIONS, Expression, offered
from motion.scene import (GROUND, LINEAR, MOTOR_JOINTS, EventDef, ForceDef, JointDef, MotorDef, PartDef, Scene, force_function, load_function, save_function)


def v(text, t=0.0): return Expression(text).value(t)


@pytest.mark.parametrize("text,want", [
    ("ABS(-3)", 3), ("acos(0.5)", math.pi / 3), ("AINT(4.6)", 4), ("AINT(-4.8)", -4), ("AINT(0.7)", 0), ("ANINT(4.6)", 5), ("ANINT(-4.6)", -5), ("ASIN(1)", math.pi / 2), ("ATAN(1)", math.pi / 4),
    ("ATAN2(1,-1)", 3 * math.pi / 4), ("COS(60D)", .5), ("SIN(30D)", .5), ("COSH(1)", math.cosh(1)), ("DIM(5,3)", 2), ("DIM(3,5)", 0), ("180*DTOR", math.pi), ("PI*RTOD", 180), ("EXP(2)", math.exp(2)),
    ("IF(-1: 1, 2, 3)", 1), ("IF(0: 1, 2, 3)", 2), ("IF(4: 1, 2, 3)", 3), ("LOG(2)", math.log(2)), ("LOG10(1000)", 3), ("MAX(2,7)", 7), ("MIN(2,7)", 2), ("MOD(45,16)", 13), ("MOD(-45,16)", -13),
    ("POLY(3,1,5,2,4)", 5 + 2 * 2 + 4 * 4), ("CHEBY(1.5,1,1,2,3,4)", 1 + 2 * .5 + 3 * (2 * .25 - 1) + 4 * (4 * .125 - 3 * .5)), ("FORCOS(2,1,3,1,2,4)", 1 + 2 * math.cos(3) + 4 * math.cos(6)),
    ("FORSIN(2,1,3,1,2,4)", 1 + 2 * math.sin(3) + 4 * math.sin(6)), ("FORCOS(2,1,90D,0,1)", 0), ("SHF(2,1,3,4,5,6)", 3 * math.sin(4 - 5) + 6), ("SIGN(3,-2)", -3), ("SIGN(-3,0)", 3), ("SINH(1)", math.sinh(1)),
    ("SQRT(16)", 4), ("STEP(1.25,1,1,2,3)", 1 + 2 * .0625 * 2.5), ("STEP(0,1,1,2,3)", 1), ("STEP(9,1,1,2,3)", 3), ("STEP5(1.25,1,1,2,3)", 1 + 2 * .25**3 * (10 - 3.75 + .375)), ("HAVSIN(1.5,1,2,2,6)", 4), ("HAVSIN(1.25,1,2,2,6)", 4 - 2 * math.sin(math.pi / 4)),
    ("TAN(45D)", 1), ("TANH(1)", math.tanh(1)), ("2 + 3*2**2/4", 5), ("-2^2", -4), ("1.5e-3*2", 3e-3),
    ("IMPACT(0.9,-2,1,100,1.5,10,0.2)", 100 * .1**1.5 + 10 * .5 * 2), ("IMPACT(0.9,50,1,100,1.5,10,0.2)", 0), ("IMPACT(1.1,-2,1,100,1.5,10,0.2)", 0),
    ("BISTOP(0.9,-2,1,3,100,1.5,10,0.2)", 100 * .1**1.5 + 10), ("BISTOP(3.1,2,1,3,100,1.5,10,0.2)", -100 * .1**1.5 - 10), ("BISTOP(2,9,1,3,100,1.5,10,0.2)", 0), ("BISTOP(3.1,-90,1,3,100,1.5,10,0.2)", 0),
    ("SWEEP(1.25,2,0,1,2,3,0.5)", 2 * math.sin(2 * math.pi * (1.25 + .5 * 1.25**2)))])
def test_functions(text, want): assert v(text) == pytest.approx(want, abs=1e-12)


def test_every_function_of_the_help_is_there():
    assert set("ABS ACOS AINT ANINT ASIN ATAN ATAN2 BISTOP CHEBY COS COSH DIM EXP FORCOS FORSIN HAVSIN IF IMPACT LOG LOG10 MAX MIN MOD POLY SHF SIGN SIN SINH SQRT STEP STEP5 SWEEP TAN TANH".split()) == set(FUNCTIONS)


@pytest.mark.parametrize("text", ["0.5*sin(3*t) + t^3", "STEP5(TIME,0,0,1,2)", "HAVSIN(t,0,1,1,4)", "SWEEP(t,2,0,1,2,3,1)", "MAX(t,0.2)*ABS(t-2)", "IF(t-0.1: t, 0, t*t)", "CHEBY(t,0,1,2,3,4,5)", "MOD(3*t,1)"])
def test_derivatives(text):
    e = Expression(text); h = 1e-5
    for t in (.31, .62, .83): assert e.d1(t) == pytest.approx((e.value(t + h) - e.value(t - h)) / 2 / h, abs=1e-5) and e.d2(t) == pytest.approx((e.d1(t + h) - e.d1(t - h)) / 2 / h, abs=1e-4)


@pytest.mark.parametrize("text,msg", [("", "empty"), ("2*(t", "cannot be read"), ("foo(t)", "unknown function 'foo'"), ("2*x", "unknown name 'x'"), ("SIN(1,2)", "takes 1 arguments, 2"), ("SIN", "brackets"),
    ("__import__('os').system('dir')", "only numbers"), ("t.real", "only numbers"), ("1/t", "no value"), ("SQRT(t-1)", "no "), ("(t-1)**0.5", "no real value"), ("CYCLE", "unknown name")])
def test_errors(text, msg):
    with pytest.raises(ValueError, match=msg): Expression(text).value(0.0)


def test_cycle_angle_as_variable():
    f = force_function(dict(kind="expression", text="SIN(CYCLE*DTOR)", cycle=2.0)); assert f.value(.5) == pytest.approx(1) and f.value(2.5) == pytest.approx(1) and f.d1(0) == pytest.approx(math.pi)


def slide(text, v0=0.0, m=2.0, **kw):
    sc = Scene(); sc.parts = [PartDef("p", 1000, False, m, [0, 0, 0], (np.eye(3) * .01).tolist(), [v0, 0, 0])]; sc.joints = [JointDef("s", "prismatic", GROUND, "p", [0, 0, 0], [1, 0, 0])]
    sc.forces = [ForceDef("f", "applied", dict(part="p", point=[0, 0, 0], direction=[1, 0, 0], magnitude=dict(kind="expression", text=text)))]; return sc


@pytest.mark.parametrize("ref", ["s.travel", "p.x"])
def test_force_from_a_result_is_a_spring(ref):
    """F = -k x with x in mm: harmonic motion with w = sqrt(k / m). The sign brings it back."""
    r = NativeEngine().run(slide(f"-0.8*{{{ref}}}", 1.0), 1.0, .01); w = math.sqrt(800 / 2); i = r.body("p"); assert np.allclose(r.r[:, i, 0], np.sin(w * r.t) / w, atol=1e-7)


def test_damper_distance_and_angle_units():
    r = NativeEngine().run(slide("-0.004*{s.speed}", 1.0), 1.0, .01); i = r.body("p"); assert np.allclose(r.v[:, i, 0], np.exp(-2 * r.t), atol=1e-8)
    sc = slide("-0.8*({ground.p.distance}-500)", 0); sc.parts[0].com = [.6, 0, 0]; r = NativeEngine().run(sc, 1., .01); assert np.allclose(r.r[:, i, 0], .5 + .1 * np.cos(20 * r.t), atol=1e-7)
    sc = slide("-0.1*{h.angle} - 0.01*{h.speed}"); sc.joints = [JointDef("h", "revolute", GROUND, "p", [0, 0, 0], [0, 0, 1])]; sc.parts[0].initial_angular_velocity = [0, 0, 3.]; sc.forces[0].params.update(torque=True, direction=[0, 0, 1])
    r = NativeEngine().run(sc, .5, .005); k, c, I = .1 * 180 / math.pi, .01 * 180 / math.pi, .01; a = c / 2 / I; w = np.sqrt(k / I - a * a + 0j); assert np.allclose(r.joint_motion["h"], (3 * np.exp(-a * r.t) * np.sin(w * r.t) / w).real, atol=1e-7)


def test_impact_stop_returns_the_speed():
    """Mass against IMPACT without damping: comes back with the same speed; deepest point from m v^2 / 2 = k d^(e+1) / (e+1)."""
    r = NativeEngine().run(slide("-IMPACT(-{p.x},-{p.vx},-10,200,1.5,0,0.1)", .5), .1, .0005); x = r.r[:, r.body("p"), 0] * 1e3; d = (2.5 * .5 * 2 * .25 / 200 * 1e3)**.4
    assert x.max() == pytest.approx(10 + d, abs=4e-3) and r.v[-1, r.body("p"), 0] == pytest.approx(-.5, abs=1e-5)


def test_result_errors():
    for text, msg in (("{q.x}", "unknown result"), ("{s.angle}", "travel"), ("{p.ax}", "unknown result")):
        with pytest.raises(ValueError, match=msg): NativeEngine().run(slide(text), .1, .01)
    sc = slide("1"); sc.joints[0].motor = MotorDef("expression", dict(text="{p.x}"))
    with pytest.raises(ValueError, match="only be used in the expression of a force"): NativeEngine().run(sc, .1, .01)
    assert "s.travel" in offered(sc, MOTOR_JOINTS, LINEAR) and all(Expression("{" + n + "}").refs == [n] for n in offered(sc, MOTOR_JOINTS, LINEAR))


def test_function_files(tmp_path):
    f = tmp_path / "a.motionfn"; p = dict(rows=[[1, 2, "Cubic"], [2, 0, "Linear"]], x0=0, y0=0, quantity="velocity"); save_function(f, "rotation", "segments", p); assert load_function(f, "rotation") == ("segments", p)
    with pytest.raises(ValueError, match="saved for a rotation"): load_function(f, "force")
    with pytest.raises(ValueError, match="not published"): load_function("x.sldfnc", "force")
    (tmp_path / "b").write_text("hello")
    with pytest.raises(ValueError, match="not a function file"): load_function(tmp_path / "b", "force")


def test_material_table(tmp_path, monkeypatch):
    monkeypatch.setenv("MOTION_MATERIALS", str(tmp_path / "m" / "t.json")); T = materials.load(); s = materials.find(T, "steel (dry)", "ALUMINIUM"); assert (s["mu_s"], s["mu_d"]) == (.61, .47) and materials.find(T, "Aluminium", "Steel (dry)") is s and all(r["source"] for r in T)
    materials.save(T + [dict(a="Rubber", b="Steel (dry)", mu_s=1, mu_d=.8, e=.6)]); assert materials.find(materials.load(), "Steel (dry)", "rubber")["e"] == .6 and materials.find(materials.load(), "Steel (dry)", "rubber")["k"] is None
    for bad, msg in ((dict(a="", b="x"), "two material names"), (dict(a="copper", b="cast iron"), "listed twice"), (dict(a="x", b="y", mu_s=.1, mu_d=.2), "dynamic"), (dict(a="x", b="y", mu_s=.1), "both"), (dict(a="x", b="y", e=2), "bounce")):
        with pytest.raises(ValueError, match=msg): materials.save(T + [bad])
    materials.file().write_text("{")
    with pytest.raises(ValueError, match="cannot be read"): materials.load()
