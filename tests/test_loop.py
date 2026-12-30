"""Accelerations and reaction loads in expressions, against formulas, with each of the three integrators."""
import math
import numpy as np
import pytest
from motion.engine import NativeEngine
from motion.loads import balance
from motion.scene import GROUND, ForceDef, JointDef, MotorDef, PartDef
import test_events as TE

g0 = 9.80665; S2 = math.sqrt(2); ENGINES = ["smooth", "elastic", "rigid"]
def grav(): return ForceDef("g", "gravity", {"g": [0, -g0, 0]})
def push(text, d=(1, 0, 0), name="f", part="block", **k): return ForceDef(name, "applied", dict(part=part, point=[0, 0, 0], direction=list(d), magnitude=dict(kind="expression", text=text), **k))
def run(sc, t=.3): return NativeEngine().run(sc, t, .01)
def ex(text, q="acceleration"): return MotorDef("expression", dict(text=text, quantity=q))


@pytest.mark.parametrize("e", ENGINES)
@pytest.mark.parametrize("name", ["block.ax", "s.acceleration"])
def test_force_against_the_acceleration_acts_like_mass(e, name):
    """F = 10 N - 0.5 kg a on 1 kg: a = 10 / 1.5."""
    r = run(TE.slide(engine=e, forces=[push(f"10 - 0.0005*{{{name}}}")])); a = r.a[:, r.body("block"), 0]; assert np.allclose(a, 10 / 1.5, rtol=1e-6)


@pytest.mark.parametrize("e", ENGINES)
def test_force_from_the_reaction_it_changes(e):
    """X = 5 + 0.5 N up at 45 deg lifts the part a little: N = m g - X / sqrt 2 (the slide pushes up with N), so N = (m g - 5 / sqrt 2) / (1 + 0.5 / sqrt 2)."""
    sc = TE.slide(engine=e, forces=[grav(), push("5 + 0.5*{s.fy}", (1 / S2, 1 / S2, 0))]); r = run(sc); k = r.joint_names.index("s"); N = (g0 - 5 / S2) / (1 + .5 / S2)
    assert np.allclose(r.joint_force[:, k, 1], N, rtol=1e-6) and np.allclose(r.a[:, r.body("block"), 0], (5 + .5 * N) / S2, rtol=1e-6)


@pytest.mark.parametrize("e", ENGINES)
def test_size_of_a_reaction_and_friction_law(e):
    """Pulled with 20 N across, braked with 0.2 times the size of the slide load (m g down, 3 N sideways)."""
    r = run(TE.slide(engine=e, forces=[grav(), push("3", (0, 0, 1), "side"), push("20 - 0.2*{s.force}")])); assert np.allclose(r.a[:, r.body("block"), 0], 20 - .2 * math.hypot(g0, 3), rtol=1e-6)


def swing(m=None, forces=()):
    sc = TE.slide(engine="smooth", forces=[grav(), *forces]); I = np.diag([.01, .012, .015]).tolist(); sc.parts.append(PartDef("arm", 1000, False, 2.0, [.3, 0, 1], I)); sc.joints.append(JointDef("h", "revolute", GROUND, "arm", [0, 0, 1], [0, 0, 1])); sc.joints[0].motor = m; return sc


def test_motor_follows_an_acceleration():
    r = run(swing(ex("0.002*DTOR*{h.acceleration}")), .8); assert np.allclose(r.a[:, r.body("block"), 0], .002 * r.alpha[:, r.body("arm"), 2], atol=1e-7) and np.ptp(r.alpha[:, r.body("arm"), 2]) > 5
    r = run(swing(ex("0.002*DTOR*{arm.alz}")), .1); assert r.a[0, r.body("block"), 0] == pytest.approx(-.002 * 2 * g0 * .3 / (.015 + 2 * .09), rel=1e-8)


def test_travel_follows_a_reaction_and_starts_from_the_pose_drawn():
    r = run(swing(ex("0.001*{h.fy}", "displacement")), .8); x = r.joint_motion["s"][0] if isinstance(r.joint_motion["s"], tuple) else r.joint_motion["s"]; F = r.joint_force[:, r.joint_names.index("h"), 1]
    assert abs(x[0]) < 1e-12 and np.allclose(x[3:], .001 * (np.interp(r.t - .002, r.t, F) - F[0])[3:], atol=2e-4) and np.ptp(x) > .01 and max(max(v) for v in balance(r, r.solved).values()) < 1e-6


def test_motor_load_and_power():
    """The second force copies the motor force: the motor then carries half of m a."""
    m = MotorDef("oscillating", dict(amplitude=.05, freq_hz=2.0)); w = 4 * math.pi; r = run(TE.slide(m, forces=[push("{s.motor}")])); a = -.05 * w * w * np.sin(w * r.t); assert np.allclose(r.motor_effort["s"], a / 2, atol=1e-7)
    r = run(swing(m, [ForceDef("t", "applied", dict(part="arm", point=[0, 0, 1], direction=[0, 0, 1], torque=True, magnitude=dict(kind="expression", text="0.1*{s.power}")))])); v = .05 * w * np.cos(w * r.t)
    assert np.allclose(next(l for l in r.loads if l["source"] == "t")["moment"][:, 2], .1 * a * v, atol=1e-6)


def test_no_solution_is_said():
    with pytest.raises(RuntimeError, match="depends on itself"): run(TE.slide(forces=[push("10 + 0.001*{block.ax}")]))       # F = 10 + m a has none
    sc = TE.slide(forces=[grav(), push("0.1*{s.force}")]); sc.joints.append(JointDef("s2", "prismatic", GROUND, "block", [.1, 0, 0], [1, 0, 0])); assert any("not reliable" in n for n in run(sc, .02).notes)
