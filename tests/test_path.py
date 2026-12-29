"""Path mate, bushings per direction, friction in a universal joint, angle and distance mates against formulas."""
import math
import numpy as np
import pytest
from motion.engine import NativeEngine
from motion.path import Path
from motion.scene import ForceDef, GROUND, JointDef, MotorDef, PartDef, Scene

g0 = 9.80665
def part(n, com=(0, 0, 0), m=2.0, I=0.01): return PartDef(n, 1000, False, m, list(com), (np.eye(3) * I).tolist())
def grav(*g): return ForceDef("g", "gravity", {"g": list(g)})
def circle(R, n=72): t = np.linspace(0, 2 * math.pi, n + 1)[:-1]; return np.array([R * np.cos(t), R * np.sin(t), 0 * t]).T.tolist()
def study(j, *f, com=(0, 0, 0), **k): sc = Scene(); sc.parts = [part("p", com, **k)]; sc.joints = [j]; sc.forces = list(f); return sc
def run(sc, T=.5, dt=.01): return NativeEngine().run(sc, T, dt)


def test_curve_length_and_shape():
    p = Path(circle(.2), True); assert p.L == pytest.approx(2 * math.pi * .2, rel=1e-5); c, d, dd, _ = p.at(.13)
    assert np.linalg.norm(c) == pytest.approx(.2, rel=1e-5) and np.linalg.norm(d) == pytest.approx(1, abs=1e-6) and np.linalg.norm(dd) == pytest.approx(5, rel=1e-3)
    q = Path([[0, 0, 0], [1, 2, 2]]); assert q.L == pytest.approx(3) and q.nearest(np.array([.5, 1, 1.])) == pytest.approx(1.5) and np.allclose(q.at(4.)[0], [4 / 3, 8 / 3, 8 / 3])
    with pytest.raises(ValueError): Path([[0, 0, 0]])


@pytest.mark.parametrize("follow", [False, True])
def test_motor_around_a_circle_counts_laps(follow):
    """Speed 1 m/s on R = 0.2 m for more than one lap: force m v^2 / R inwards; following the path turns the part once per lap."""
    R, v = .2, 1.0; r = run(study(JointDef("j", "path", GROUND, "p", [R, 0, 0], motor=MotorDef("constant", {"speed": v}), path=dict(points=circle(R), closed=True, follow=follow, up=[0, 0, 1] if follow else None)), com=(R, 0, 0)), 1.5)
    a = v * r.t / R; e = np.array([np.cos(a), np.sin(a), 0 * a]).T; i = r.body("p"); assert np.allclose(r.r[:, i], R * e, atol=1e-6) and np.allclose(r.joint_motion["j"], v * r.t, atol=1e-9)
    assert np.allclose(r.joint_force[:, 0], -2 * v * v / R * e, atol=0.001) and np.allclose(r.motor_effort["j"], 0, atol=0.001); assert np.allclose(r.w[:, i], [0, 0, v / R if follow else 0], atol=1e-3)


def test_motor_force_along_a_straight_path_and_its_sign():
    u = np.array([.6, .8, 0]); r = run(study(JointDef("j", "path", GROUND, "p", [0, 0, 0], motor=MotorDef("expression", dict(text="0.5*2*t**2"))  , path=dict(points=[[0, 0, 0], (2 * u).tolist()])), grav(0, -g0, 0)))
    assert np.allclose(r.a[:, r.body("p")], 2 * u, atol=1e-6) and np.allclose(r.motor_effort["j"], 2 * (2 + g0 * .8), atol=1e-6)


def test_bead_slides_down_a_wire_and_off_its_end():
    """Free bead on a quarter circle: speed from the height lost; after the end it goes on straight and the program says so."""
    R = .5; t = np.linspace(0, math.pi / 2, 40); P = np.array([R * np.sin(t), R * np.cos(t), 0 * t]).T; s0 = .05
    r = run(study(JointDef("j", "path", GROUND, "p", [R * math.sin(s0), R * math.cos(s0), 0], path=dict(points=P.tolist())), grav(0, -g0, 0), com=(R * math.sin(s0), R * math.cos(s0), 0)), 1.2, .01); i = r.body("p")
    h = r.r[0, i, 1] - r.r[:, i, 1]; assert h[-1] > .5 and np.allclose(np.sum(r.v[:, i]**2, axis=1), 2 * g0 * h, atol=1e-3) and any("leaves the end" in n for n in r.notes)


def test_bushing_per_direction_and_preload():
    """Fixed joint as a bushing: deflection and turn = (load + preload) / stiffness in every direction. Joint axes of a fixed joint: read from the model."""
    kt, kr, ft, fr = [1e4, 2e4, 5e4], [20., 40., 80.], [1., -2., 3.], [.02, .01, -.03]; sc = study(JointDef("j", "fixed", GROUND, "p", [0, 0, 0], bushing=dict(kt=kt, ct=[200.] * 3, kr=kr, cr=[1.] * 3, ft=ft, fr=fr)), grav(1., -g0, 2.),
        ForceDef("t", "applied", dict(part="p", point=[0, 0, 0], direction=[1, 2, 2], magnitude=.01, torque=True)))
    r = run(sc, 1.5, .05); i = r.body("p"); e = NativeEngine(); M = e.build_model(sc); jt = e.joint_map["j"]; E = np.array([jt.f_i, jt.g_i, jt.axis_i]); assert np.allclose(np.linalg.det(E), 1)
    assert np.allclose(E @ r.r[-1, i], (E @ (2 * np.array([1., -g0, 2.])) + ft) / kt, rtol=1e-4); assert np.allclose(E @ (2 * r.q[-1, i, 1:]), (E @ (.01 * np.array([1, 2, 2.])) + fr) / kr, atol=2e-6)


def test_universal_joint_friction_torque():
    """Shafts in line, motor-free cross: a side load F on both pins. Bending about one pin needs mu r F (both ends together), about both axes at once the same per pin."""
    F, mu, r_ = 40., .15, .01; sc = study(JointDef("j", "universal", GROUND, "p", [0, 0, 0], [0, 0, 1], axis2=[0, 0, 1], friction=dict(mu=mu, radius=r_, length=.05)), ForceDef("f", "applied", dict(part="p", point=[0, 0, 0], direction=[0, 0, 1], magnitude=F)))
    e = NativeEngine(); e.build_model(sc); pin = e.joint_map["j"].f_i; sc.parts[0].initial_angular_velocity = (pin * 3).tolist(); r = run(sc, .1, .005); i = r.body("p"); assert np.allclose(r.alpha[1:-1, i], -mu * r_ * F / .01 * pin, atol=1e-3)


def test_angle_and_distance_mates_hold():
    sc = study(JointDef("j", "angle", GROUND, "p", [0, 0, 0], [0, 0, 1], axis2=[0, 1, 1])); sc.parts[0].initial_angular_velocity = [2., 1, 5]; r = run(sc)
    from motion.core import quat_to_mat
    b = np.array([quat_to_mat(q) @ [0, 1, 1] for q in r.q[:, r.body("p")]]) / math.sqrt(2); assert np.allclose(b[:, 2], math.sqrt(.5), atol=1e-9) and np.ptp(b[:, 0]) > .5
    sc = study(JointDef("j", "distance", GROUND, "p", [0, 0, 0], point2=[.3, 0, 0]), grav(0, -g0, 0), com=(.3, 0, 0)); r = run(sc); i = r.body("p"); d = r.r[:, i]
    assert np.allclose(np.linalg.norm(d, axis=1), .3, atol=1e-9) and np.allclose(np.sum(r.v[:, i]**2, axis=1), -2 * g0 * d[:, 1], atol=1e-6) and np.abs(np.cross(r.joint_force[:, 0], d)).max() < 1e-8


def test_path_errors():
    with pytest.raises(ValueError, match="no path"): run(study(JointDef("j", "path", GROUND, "p")))
    with pytest.raises(ValueError, match="almost parallel"): run(study(JointDef("j", "angle", GROUND, "p", axis2=[0, 0, 1])))
    with pytest.raises(ValueError, match="same"): run(study(JointDef("j", "distance", GROUND, "p")))
