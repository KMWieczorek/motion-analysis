"""Motor and force profiles, and the reflected load, against closed forms."""
import math
import numpy as np
import pytest
import trimesh
from scipy.integrate import quad
from motion.engine import NativeEngine
from motion.expressions import Expression
from motion.functions import SEGMENTS, Cyclic, Data, Integral, Segments, corners
from motion.scene import CouplingDef, ForceDef, JointDef, MotorDef, Scene, force_function
import test_contact as TC


def deriv_ok(f, ts, h=1e-5):
    for t in ts:
        assert f.d1(t) == pytest.approx((f.value(t + h) - f.value(t - h)) / (2 * h), abs=1e-5)
        assert f.d2(t) == pytest.approx((f.d1(t + h) - f.d1(t - h)) / (2 * h), abs=1e-4)


@pytest.mark.parametrize("kind", list(SEGMENTS))
def test_segment_shapes(kind):
    s = SEGMENTS[kind]; assert s[0](0) == pytest.approx(0, abs=1e-12) and s[0](1) == pytest.approx(1)
    deriv_ok(Segments([[1.0, 2.0, kind], [2.5, -1.0, kind]], 0.0, 0.5), [0.2, 0.7, 1.4, 2.2])
    # half way values straight from the formulas in the help
    help_ = {"Cubic": .5, "Quarter-Sine": math.sqrt(.5), "Quarter-Cosine": 1 - math.sqrt(.5), "Cycloidal": 1 - math.sqrt(.5), "Quadratic": .25}
    assert s[0](0.5) == pytest.approx(help_.get(kind, 0.5))


def test_integrated_and_cyclic_profiles():
    v = Segments([[1.0, 2.0, "Cubic"], [3.0, 2.0, "Linear"], [4.0, 0.0, "Cubic"]]); s = Integral(v, 1)
    assert s.value(4.0) == pytest.approx(1 + 4 + 1, abs=1e-12) and s.value(9.0) == pytest.approx(6, abs=1e-12); deriv_ok(s, [0.37, 2.0, 3.6])
    a = Integral(Expression("sin(3*t)"), 2)
    for t in (0.123, 0.77, 2.0): assert a.value(t) == pytest.approx(t / 3 - math.sin(3 * t) / 9, abs=1e-12)
    a = Integral(Expression("sin(3*t)"), 2); late = a.value(2.0); assert a.value(0.3) == pytest.approx(0.1 - math.sin(0.9) / 9, abs=1e-12) and late > 0    # any order
    c = Cyclic(Segments([[180, 1.0, "3-4-5-Polynomial"], [360, 0.0, "3-4-5-Polynomial"]]), 0.5); deriv_ok(c, [0.1, 0.4, 1.35])
    assert c.value(0.25) == pytest.approx(1) and c.value(1.25) == pytest.approx(1)
    i = Integral(c, 1); assert i.value(1.5) == pytest.approx(0.75, abs=1e-10) and i.value(1.3) == pytest.approx(quad(c.value, 0, 1.3, points=[.25, .5, .75, 1, 1.25], epsabs=1e-12)[0], abs=1e-10)


@pytest.mark.parametrize("m", ["akima", "cubic", "linear"])
def test_data_holds_its_end_value(m):
    d = Data([0, 1, 2, 3, 4], [0, 1, 0, 2, 1], m); assert d.value(9) == 1 and d.d1(9) == 0 and d.value(3) == pytest.approx(2)


def test_speed_jumps_are_found():
    assert corners(Segments([[1, 1, "Linear"], [2, 0, "Linear"]]), 3) == pytest.approx([1, 2])
    assert corners(Segments([[1, 1, "Cubic"], [2, 0, "Cubic"]]), 3) == [] and corners(Integral(Segments([[1, 1, "Linear"], [2, 0, "Linear"]]), 1), 3) == []


def slide(motor=None, force=None):
    sc = Scene(); TC.add_part(sc, "block", trimesh.creation.box((.1, .1, .1)), 1000)                 # 1 kg
    sc.joints = [JointDef("s", "prismatic", "ground", "block", [0, 0, 0], [1, 0, 0], motor)]
    if force is not None: sc.forces = [ForceDef("f", "applied", dict(part="block", point=[0, 0, 0], direction=[1, 0, 0], magnitude=force))]
    return sc


def test_motor_by_velocity_segments_moves_and_pushes_correctly():
    m = MotorDef("segments", dict(rows=[[0.2, 1.0, "Cubic"], [0.6, 1.0, "Linear"], [0.8, 0.0, "Cubic"]], quantity="velocity"))
    res = NativeEngine().run(slide(m), 1.0, 0.01); x = res.r[:, res.body("block"), 0]
    assert x[-1] - x[0] == pytest.approx(0.6, abs=1e-9) and res.motor_effort["s"][10] == pytest.approx(1.0 * 1.5 / 0.2, rel=1e-6)   # speeding up: pushes forwards
    assert res.motor_effort["s"][70] == pytest.approx(-7.5, rel=1e-6) and not res.notes and np.allclose(res.reflected["s"], 1.0)
    assert NativeEngine().run(slide(MotorDef("data", dict(t=[0, .5, 1], y=[0, 1, 0], method="linear"))), 1.0, 0.1).notes


def test_step_and_harmonic_force_change_momentum_by_their_impulse():
    for mag, J in ((dict(kind="step", initial=0.0, final=4.0, start=0.2, end=0.6), 4 * 0.2 + 4 * 0.4), (dict(kind="harmonic", amplitude=3.0, freq_hz=1.0, average=2.0), 2.0),
                   (dict(kind="segments", rows=[[90, 4.0, "Linear"], [360, 0.0, "Linear"]], cycle=0.5), 2.0)):
        assert quad(force_function(mag).value, 0, 1, limit=200)[0] == pytest.approx(J, abs=1e-6)
        r = NativeEngine().run(slide(force=mag), 1.0, 0.01); assert r.v[-1, r.body("block"), 0] == pytest.approx(J, rel=1e-6)


def test_reflected_inertia_through_gears():
    sc = Scene()
    for n, x in (("g1", 0.0), ("g2", 0.15)): b = trimesh.creation.cylinder(.05 if n == "g1" else .1, .02); b.apply_translation((x, 0, 0)); TC.add_part(sc, n, b, 7850)
    sc.joints = [JointDef("j1", "revolute", "ground", "g1", [0, 0, 0], [0, 0, 1], MotorDef("oscillating", dict(amplitude=.5, freq_hz=1))), JointDef("j2", "revolute", "ground", "g2", [.15, 0, 0], [0, 0, 1])]
    sc.couplings = [CouplingDef("g", "gear", "j1", "j2", dict(z1=20, z2=40))]
    r = NativeEngine().run(sc, 0.5, 0.05); J = sc.part("g1").inertia[2][2] + sc.part("g2").inertia[2][2] / 4
    assert np.allclose(r.reflected["j1"], J, rtol=1e-9)                                  # also at zero speed
    al = r.alpha[:, r.body("g1"), 2]; assert np.allclose(r.motor_effort["j1"], J * al, atol=1e-6 * J * np.abs(al).max() + 1e-9)


def test_reflected_inertia_of_slider_crank_explains_motor_torque():
    from test_project import build
    r = NativeEngine().run(build(20.0).scene, 0.32, 0.001); J = r.reflected["motor"]
    assert np.allclose(J, 2 * r.ke / 20.0**2, rtol=1e-8) and J.max() > 1.2 * J.min()          # one motor, no other freedom
    T = 0.5 * 20.0 * np.gradient(J, r.t); M = r.motor_effort["motor"]                          # constant speed: T = 1/2 dJ/dt w
    assert np.max(np.abs(T - M)[1:-1]) < 0.003 * np.abs(M).max()
