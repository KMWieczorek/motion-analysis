"""Joint friction against formulas, in the smooth solver and in the solver for rigid contact (which must hold parts still exactly)."""
import math
import numpy as np
import pytest
import trimesh
from motion import engine as E
from motion.engine import NativeEngine
from motion.loads import balance
from motion.scene import ForceDef, GROUND, JointDef, MotorDef, PartDef, Scene
import test_contact as TC

g0 = 9.80665
MODES = ["smooth", "rigid"]
def grav(*g): return ForceDef("gravity", "gravity", {"g": list(g)})


def run(sc, T, dt, mode):
    """mode rigid: two far-away blocks with a rigid contact switch the solver to the one for rigid contact."""
    if mode == "rigid":
        for k in (0, 1): b = trimesh.creation.box((.1, .1, .1)); b.apply_translation([50 + k, 50, 50]); TC.add_part(sc, f"far{k}", b, 1000, fixed=k == 0)
        sc.joints.append(JointDef("hold", "fixed", "far0", "far1", [50, 50, 50])); sc.forces.append(ForceDef("c", "contact", dict(model="rigid", parts=["far0", "far1"])))
    r = NativeEngine().run(sc, T, dt); assert all(max(x) < 1e-6 for x in balance(r, sc).values()), balance(r, sc)
    return r


def slider(mu, ang, com=(0, 0, 0), m=2.0, L=0.2, W=0.1):
    """Slide along X; gravity tilted by ang in the X-Y plane, so the slide is an incline."""
    sc = Scene(); sc.parts = [PartDef("s", 1000, False, m, list(com), np.diag([1e-2] * 3).tolist())]
    sc.joints = [JointDef("j", "prismatic", GROUND, "s", [0, 0, 0], [1, 0, 0], friction=dict(mu=mu, length=L, width=W))]; sc.forces = [grav(g0 * math.sin(ang), -g0 * math.cos(ang), 0)]; return sc


@pytest.mark.parametrize("mode", MODES)
def test_slide_on_an_incline(mode):
    th = math.radians(30); r = run(slider(0.2, th), 0.5, 0.01, mode); i = r.body("s"); a = g0 * (math.sin(th) - 0.2 * math.cos(th))
    assert r.r[-1, i, 0] == pytest.approx(0.5 * a * 0.25, rel=2e-4) and np.allclose(r.a[5:, i, 0], a, rtol=1e-6)
    assert np.allclose(r.friction_force["j"][5:], [-0.2 * 2 * g0 * math.cos(th), 0, 0], atol=1e-5)                                           # against the motion
    assert np.allclose(r.joint_force[5:, 0], [-0.2 * 2 * g0 * math.cos(th), 2 * g0 * math.cos(th), 0], atol=1e-5)                              # part of the joint load


@pytest.mark.parametrize("mode", MODES)
def test_slide_below_the_friction_angle_stays(mode):
    th = math.radians(10); r = run(slider(0.2, th), 0.5, 0.01, mode); i = r.body("s"); d = abs(r.r[-1, i, 0])
    assert d < (1e-12 if mode == "rigid" else 0.5 * 1e-4)                                                                                  # true stick / creep below 0.1 mm/s
    assert r.friction_force["j"][-1, 0] == pytest.approx(-2 * g0 * math.sin(th), rel=1e-5)                                                  # only what is needed


@pytest.mark.parametrize("mode", MODES)
def test_hanging_load_tips_the_slide(mode):
    """Mass 0.3 m off the guide, pushed along it: end loads of the 0.2 m guide W (1/2 +- 1.5) in size, their sum 3 W; sideways offset loads the width."""
    sc = slider(0.05, 0.0, com=(0.3, 0, 0.02)); sc.forces.append(ForceDef("push", "applied", dict(part="s", point=[0.3, 0, 0.02], direction=[1, 0, 0], magnitude=20.0)))
    r = run(sc, 0.3, 0.01, mode); W = 2 * g0; a = r.a[-1, r.body("s"), 0]; f = 20.0 - 2 * a
    # guide reaction at the joint point: F = (0, W, 0); M balances weight, push and friction line of action
    N = -f * 0 + 3 * W; Mz = 0.3 * W; Mx = -0.02 * W; My = 0.02 * f                                                                       # friction acts on the axis, the mass is 0.02 beside it
    end = lambda s: math.hypot(s * My / 0.2, W / 2 + s * Mz / 0.2); assert f == pytest.approx(0.05 * (end(1) + end(-1) + 2 * abs(Mx) / 0.1), rel=1e-4)


@pytest.mark.parametrize("mode", MODES)
def test_spinning_shaft_runs_down(mode):
    """Horizontal shaft in one bearing, centred load: torque mu W R, stops at w0 I / (mu W R) and stays."""
    m, I, R, mu, w0 = 3.0, 0.01, 0.02, 0.1, 40.0; T = mu * m * g0 * R; ts = w0 * I / T; sc = Scene()
    sc.parts = [PartDef("s", 1000, False, m, [0, 0, 0], np.diag([I] * 3).tolist(), initial_angular_velocity=[0, 0, w0])]
    sc.joints = [JointDef("j", "revolute", GROUND, "s", [0, 0, 0], [0, 0, 1], friction=dict(mu=mu, radius=R, length=0.05))]; sc.forces = [grav(0, -g0, 0)]
    r = run(sc, 8.0, 0.02, mode); w = r.w[:, r.body("s"), 2]; k = r.t < ts - 0.05
    assert np.allclose(w[k], w0 - T / I * r.t[k], rtol=1e-6, atol=1e-5) and np.allclose(r.friction_moment["j"][10], [0, 0, -T], atol=1e-7) and np.abs(w[r.t > ts + 0.05]).max() < 1e-6


@pytest.mark.parametrize("mode", MODES)
def test_motor_works_against_friction_with_overhang_and_thrust(mode):
    """Motor-driven disc on a tilted shaft, mass 0.1 m outside the bearing: motor torque = mu (R (N1 + N2) + Rt N axial)."""
    m, R, Rt, L, mu, e = 3.0, 0.02, 0.03, 0.05, 0.1, 0.1; sc = Scene(); sc.parts = [PartDef("d", 1000, False, m, [0, 0, e], np.diag([0.01] * 3).tolist())]
    sc.joints = [JointDef("j", "revolute", GROUND, "d", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": -5.0}), friction=dict(mu=mu, radius=R, length=L, thrust_radius=Rt))]
    sc.forces = [grav(0, -8.0, -6.0)]; r = run(sc, 0.4, 0.02, mode); Fr, Fa = m * 8.0, m * 6.0; N = Fr * (e / L + 0.5) + Fr * (e / L - 0.5)
    assert np.allclose(r.motor_effort["j"][1:-1], -mu * (R * N + Rt * Fa), rtol=1e-6) and np.allclose(r.friction_moment["j"][1:-1, 2], mu * (R * N + Rt * Fa), rtol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_cylindrical_friction_splits_between_turning_and_sliding(mode):
    """Shaft turned fast by a motor slides down almost freely: friction points against the total surface speed."""
    m, R, mu, w = 1.0, 0.01, 0.2, 50.0; sc = Scene(); sc.parts = [PartDef("s", 1000, False, m, [0, 0, 0], np.diag([1e-3] * 3).tolist())]
    sc.joints = [JointDef("j", "cylindrical", GROUND, "s", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": w}), friction=dict(mu=mu, radius=R, length=0.1))]
    sc.forces = [grav(0, -g0, -0.5)]; r = run(sc, 1.0, 0.01, mode); v = r.v[:, r.body("s"), 2][-1]                                          # 0.5 m/s2 pull against at most mu g
    s = math.hypot(w * R, v); a = r.a[-1, r.body("s"), 2]; assert v < -0.05 and a == pytest.approx(-0.5 - mu * g0 * v / s, abs=2e-3)
    assert r.friction_moment["j"][-1, 2] == pytest.approx(-mu * m * g0 * R * w * R / s, rel=1e-3)


@pytest.mark.parametrize("mode", MODES)
def test_ball_and_planar_joint(mode):
    sc = Scene(); m, R, mu = 2.0, 0.015, 0.1; I = np.diag([0.01] * 3).tolist()
    sc.parts = [PartDef("ball", 1000, False, m, [0, 0, 0], I, initial_angular_velocity=[0, 10, 0]), PartDef("puck", 1000, False, m, [1, 0, 0], I, initial_velocity=[0, 0, 3.0])]
    sc.joints = [JointDef("b", "spherical", GROUND, "ball", [0, 0, 0], friction=dict(mu=mu, radius=R)), JointDef("p", "planar", GROUND, "puck", [1, 0, 0], [0, 1, 0], friction=dict(mu=mu, radius=0.05))]
    sc.forces = [grav(0, -g0, 0)]; r = run(sc, 1.0, 0.01, mode); T = mu * m * g0 * R
    assert np.allclose(r.w[:, r.body("ball")], np.outer(10 - T / 0.01 * r.t, [0, 1, 0]), atol=1e-4) and np.allclose(r.v[:, r.body("puck")], np.outer(3 - mu * g0 * r.t, [0, 0, 1]), atol=1e-4)


def test_bushing_gives_the_same_friction():
    th = math.radians(30); sc = slider(0.2, th); sc.flex_mode = "all"; r = run(sc, 0.3, 0.01, "smooth")
    assert np.allclose(r.a[15:, r.body("s"), 0], g0 * (math.sin(th) - 0.2 * math.cos(th)), rtol=2e-3)


@pytest.mark.parametrize("mode", MODES)
def test_drawer_jam_is_reported_or_holds(mode):
    """Push far beside a short guide: 2 mu e / L > 1, so more push gives more friction (self-locking); it must not move."""
    sc = slider(0.6, 0.0, L=0.05); sc.forces = [ForceDef("push", "applied", dict(part="s", point=[0, 0.2, 0], direction=[1, 0, 0], magnitude=50.0))]
    r = run(sc, 0.1, 0.01, mode); assert abs(r.r[-1, r.body("s"), 0]) < 1e-5


def test_bad_input():
    for f, k in ((dict(mu=0.1, radius=0.0, length=1.0), "revolute"), (dict(mu=0.1), "universal"), (dict(mu=0.1, radius=0.01, length=0.0), "cylindrical")):
        sc = slider(0, 0); sc.joints = [JointDef("j", k, GROUND, "s", [0, 0, 0], [0, 0, 1], axis2=[0, 0, 1], friction=f)]
        with pytest.raises(ValueError): NativeEngine().run(sc, 0.1, 0.01)
