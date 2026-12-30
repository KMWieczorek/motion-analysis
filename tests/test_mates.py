"""Distance and angle mates that change during the motion, and motors that follow a result, against formulas and an independent integration."""
import math
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from motion.engine import NativeEngine
from motion.loads import balance
from motion.mates import Follower
from motion.scene import EventDef, ForceDef, GROUND, JointDef, MotorDef, PartDef, Scene

g0 = 9.80665; T = Follower.T
def part(n, com, m=2.0, I=(.01, .012, .015)): return PartDef(n, 1000, False, m, list(com), np.diag(I).tolist())
def grav(): return ForceDef("g", "gravity", {"g": [0, -g0, 0]})
def expr(text, q="displacement"): return MotorDef("expression", dict(text=text, quantity=q))
def run(parts, joints, t=1.0, forces=None, dt=.01, **k): sc = Scene(); sc.parts, sc.joints, sc.forces = parts, joints, [grav()] if forces is None else forces; [setattr(sc, a, v) for a, v in k.items()]; return NativeEngine().run(sc, t, dt), sc


def test_hoist():
    """Weight on a distance mate that is pulled in: F = m (g + L'') up while L gets shorter; the motor force is the force on B along the line from A to B."""
    A, w = .05, 2 * math.pi * 1.5; r, sc = run([part("p", (0, -.4, 0))], [JointDef("s", "prismatic", GROUND, "p", [0, -.4, 0], [0, 1, 0]), JointDef("d", "distance", GROUND, "p", [0, 0, 0], point2=[0, -.4, 0], motor=MotorDef("oscillating", dict(amplitude=A, freq_hz=1.5)))])
    i = r.body("p"); x = A * np.sin(w * r.t); assert np.allclose(r.r[:, i, 1], -.4 - x, atol=1e-9) and np.allclose(r.joint_motion["d"], x, atol=1e-9); F = 2 * (g0 + A * w * w * np.sin(w * r.t)); assert np.allclose(r.joint_force[:, 1, 1], F, atol=1e-5) and np.allclose(r.motor_effort["d"], -F, atol=1e-5)
    assert np.allclose(r.motor_power["d"], -F * A * w * np.cos(w * r.t), atol=1e-4) and r.dof == 0


def test_pendulum_with_changing_length():
    """L(t) = 0.4 + 0.1 sin(3 t): theta'' = -(g sin theta + 2 L' theta') / L."""
    L = lambda t: .4 + .1 * math.sin(3 * t); D = lambda t: .3 * math.cos(3 * t); a = .6; s = solve_ivp(lambda t, y: [y[1], -(g0 * math.sin(y[0]) + 2 * D(t) * y[1]) / L(t)], (0, 2), [a, 0], rtol=1e-11, atol=1e-12, dense_output=True)
    c = .4 * np.array([math.sin(a), -math.cos(a), 0]); r, sc = run([part("p", c)], [JointDef("f", "planar", GROUND, "p", c, [0, 0, 1]), JointDef("d", "distance", GROUND, "p", [0, 0, 0], point2=c.tolist(), motor=MotorDef("oscillating", dict(amplitude=.1, freq_hz=3 / (2 * math.pi))))], 2.0)
    sc.parts[0].initial_velocity = (.3 * c / .4).tolist(); r = NativeEngine().run(sc, 2.0, .01); q = r.r[:, r.body("p")]; th = np.arctan2(q[:, 0], -q[:, 1]); assert np.allclose(th, s.sol(r.t)[0], atol=1e-6) and np.allclose(np.linalg.norm(q, axis=1), [L(t) for t in r.t], atol=1e-9) and max(balance(r, sc)["p"]) < 1e-7


def test_angle_mate_equals_a_hinge_motor():
    """The same swing through an angle mate and through the motor of the hinge: same motion, same torque, also with its sign."""
    m = MotorDef("oscillating", dict(amplitude=.5, freq_hz=1.0)); hinge = lambda **k: JointDef("h", "revolute", GROUND, "p", [0, 0, 0], [0, 0, 1], **k); out = []
    for J in ([hinge(motor=m)], [hinge(), JointDef("a", "angle", GROUND, "p", [0, 0, 0], [0, -1, 0], axis2=[math.sin(.8), -math.cos(.8), 0], motor=m)]): r, sc = run([part("p", (.3, 0, 0))], J); out.append(r)
    a, b = out; assert np.allclose(a.q, b.q, atol=1e-8) and np.allclose(a.motor_effort["h"], b.motor_effort["a"], atol=1e-5) and np.allclose(b.joint_motion["a"], .5 * np.sin(2 * math.pi * b.t), atol=1e-9) and np.allclose(a.motor_power["h"], b.motor_power["a"], atol=1e-4)


def test_mates_that_reach_their_end_are_refused():
    with pytest.raises(RuntimeError, match="reached 0"): run([part("p", (0, -.4, 0))], [JointDef("s", "prismatic", GROUND, "p", [0, -.4, 0], [0, 1, 0]), JointDef("d", "distance", GROUND, "p", [0, 0, 0], point2=[0, -.4, 0], motor=MotorDef("constant", dict(speed=-1.0)))])
    with pytest.raises(RuntimeError, match="180"): run([part("p", (.3, 0, 0))], [JointDef("h", "revolute", GROUND, "p", [0, 0, 0], [0, 0, 1]), JointDef("a", "angle", GROUND, "p", [0, 0, 0], [0, -1, 0], axis2=[1, 0, 0], motor=MotorDef("constant", dict(speed=3.0)))])


def two(m):  # a free pendulum and a second arm whose motor watches it
    return [part("a", (.3, 0, 0)), part("b", (.3, 0, .5))], [JointDef("ja", "revolute", GROUND, "a", [0, 0, 0], [0, 0, 1]), JointDef("jb", "revolute", GROUND, "b", [0, 0, .5], [0, 0, 1], motor=m)]


def test_motor_follows_an_angle_without_pushing_back():
    r, sc = run(*two(expr("-0.5*DTOR*{ja.angle}"))); free, _ = run([two(None)[0][0]], [two(None)[1][0]]); a, b = r.joint_motion["ja"], r.joint_motion["jb"]; assert np.allclose(a, free.joint_motion["ja"], atol=1e-7)                      # the watched pendulum swings as if alone
    lag = np.interp(r.t - 2 * T, r.t, -.5 * a); assert np.allclose(b[5:], lag[5:], atol=2e-3) and np.abs(b).max() > .5 and max(max(v) for v in balance(r, sc).values()) < 1e-6                         # second-order follower: behind by 2 T
    i = r.body("b"); I = .015 + 2 * .3**2; al = r.alpha[:, i, 2]; th = b; assert np.allclose(r.motor_effort["jb"], I * al + 2 * g0 * .3 * np.cos(th), atol=1e-5)


def test_speed_and_acceleration_from_results():
    r, _ = run(*two(expr("0.5*DTOR*{ja.speed}", "velocity"))); w = r.w[:, r.body("a"), 2]; assert np.allclose(r.w[5:, r.body("b"), 2], .5 * np.interp(r.t - T, r.t, w)[5:], atol=3e-3)
    k = 25.0; r, _ = run([part("p", (0, 0, 0))], [JointDef("s", "prismatic", GROUND, "p", [0, 0, 0], [1, 0, 0], motor=expr(f"3 - {k}*{{s.travel}}/1000", "acceleration"))], 2.0, []); assert np.allclose(r.joint_motion["s"], 3 / k * (1 - np.cos(5 * r.t)), atol=1e-7)      # x'' = 3 - k x


def test_position_of_a_part_and_changing_distance():
    """A distance mate follows the height of another part; the value at the start is taken off."""
    r, sc = run([part("a", (.5, .2, 0)), part("p", (0, -.4, 0))], [JointDef("s", "prismatic", GROUND, "p", [0, -.4, 0], [0, 1, 0]), JointDef("d", "distance", GROUND, "p", [0, 0, 0], point2=[0, -.4, 0], motor=expr("0.0005*({a.y} - 200)")), JointDef("m", "prismatic", GROUND, "a", [.5, .2, 0], [0, 1, 0], motor=MotorDef("oscillating", dict(amplitude=.1, freq_hz=1.0)))])
    x = .05 * np.sin(2 * math.pi * (r.t - 2 * T)); assert np.allclose(r.joint_motion["d"][5:], x[5:], atol=2e-5)


def test_refused_cases():
    p, j = two(expr("DTOR*{nobody.angle}"))
    with pytest.raises(ValueError, match="nobody"): run(p, j)
    p, j = two(expr("DTOR*{ja.angle}"))
    with pytest.raises(ValueError, match="event"): run(p, j, events=[EventDef("e", dict(kind="time", at=.1), dict(on="motor", target="jb", op="off"))])
    p, j = two(expr("DTOR*{ja.angle}")); j[0].limits = dict(turn=[-1.0, 1.0])
    with pytest.raises(ValueError, match="follows results"): run(p, j)
