"""Curve-to-curve contact: always touching (joint) and intermittent, against formulas."""
import math
import numpy as np
import pytest
from motion.engine import NativeEngine
from motion.loads import balance
from motion.scene import ForceDef, GROUND, JointDef, MotorDef, PartDef, Scene

g0 = 9.80665; W = 2 * math.pi
def part(n, com=(0, 0, 0), m=2.0, I=0.01, fixed=False): return PartDef(n, 1000, fixed, m, list(com), (np.eye(3) * I).tolist())
def ring(R, c=(0, 0), n=90, b=None, z=0.0): t = np.linspace(0, 2 * math.pi, n + 1)[:-1]; return np.array([c[0] + R * np.cos(t), c[1] + (b or R) * np.sin(t), 0 * t + z]).T.tolist()
def line(p, q, z=0.0): return [[*p, z], [*q, z]]
def grav(): return ForceDef("g", "gravity", {"g": [0, -g0, 0]})
def run(sc, T=1.0, dt=.01): return NativeEngine().run(sc, T, dt)


def cam(shape, follower, y0, motor=W, closed2=False, extra=()):
    """Cam 'c' turns about the origin, follower 'f' slides along y."""
    sc = Scene(); sc.parts = [part("c"), part("f", (0, y0, 0), 1.5)]; sc.forces = [grav(), *extra]
    sc.joints = [JointDef("h", "revolute", GROUND, "c", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": motor})), JointDef("s", "prismatic", GROUND, "f", [0, y0, 0], [0, 1, 0]), JointDef("k", "curve", "c", "f", [0, 0, 0], path=dict(points=shape, closed=True), path2=dict(points=follower, closed=closed2))]; return sc


def test_eccentric_cam_and_flat_follower():
    """Flat follower on a circle whose centre is e beside the axis: lift e sin(w t); the reaction carries weight and inertia and acts below the circle's centre."""
    R, e = .05, .01; sc = cam(ring(R, (e, 0)), line((-.1, R), (.1, R)), R); r = run(sc); a = W * r.t; f = r.body("f"); assert np.allclose(r.r[:, f, 1], R + e * np.sin(a), atol=1e-7) and np.allclose(r.a[:, f, 1], -e * W * W * np.sin(a), atol=2e-4)
    k = r.joint_names.index("k"); F = r.joint_force[:, k]; assert np.allclose(F[:, 1], 1.5 * (g0 - e * W * W * np.sin(a)), atol=1e-3) and np.allclose(F[:, [0, 2]], 0, atol=1e-6); assert np.allclose(r.joint_point[:, k, 0], e * np.cos(a), atol=2e-5)
    assert np.allclose(r.motor_effort["h"], F[:, 1] * e * np.cos(a), atol=1e-4) and not r.notes and r.dof == 0 and max(max(v) for v in balance(r, sc).values()) < 1e-8           # cam carries the follower: torque = force x arm


def test_ellipse_cam_and_flat_follower():
    A, B = .06, .04; r = run(cam(ring(A, n=240, b=B), line((-.1, B), (.1, B)), B)); a = W * r.t; assert np.allclose(r.r[:, r.body("f"), 1], np.sqrt((A * np.sin(a))**2 + (B * np.cos(a))**2), atol=1e-7)


def test_round_follower_and_offset_plane():
    """Roller of radius q on the eccentric circle, its curve in a parallel plane 20 mm away: centre height e sin a + sqrt((R + q)^2 - (e cos a)^2)."""
    R, e, q = .05, .01, .02; y = math.sqrt((R + q)**2 - e * e); sc = cam(ring(R, (e, 0)), ring(q, (0, y), z=.02), y, closed2=True); r = run(sc); a = W * r.t
    assert np.allclose(r.r[:, r.body("f"), 1], e * np.sin(a) + np.sqrt((R + q)**2 - (e * np.cos(a))**2), atol=1e-7) and max(max(v) for v in balance(r, sc).values()) < 1e-8


def test_moving_frame_and_free_parts():
    """Both parts move: a disc hangs by its rim inside a ring that itself swings; energy stays."""
    sc = Scene(); sc.parts = [part("ring", (0, -.2, 0), 1.0), part("disc", (0, -.27, 0), .8, 4e-4)]; sc.forces = [grav()]
    sc.joints = [JointDef("h", "revolute", GROUND, "ring", [0, 0, 0], [0, 0, 1]), JointDef("p", "planar", "ring", "disc", [0, -.27, 0], [0, 0, 1]), JointDef("k", "curve", "ring", "disc", [0, 0, 0], path=dict(points=ring(.1, (0, -.2)), closed=True), path2=dict(points=ring(.03, (0, -.27)), closed=True))]
    sc.parts[0].initial_angular_velocity = [0, 0, 2.0]; sc.parts[0].initial_velocity = [.4, 0, 0]; sc.parts[1].initial_velocity = [.54, 0, 0]; r = run(sc, 1.5); E = r.ke + r.pe; d = np.linalg.norm(r.r[:, r.body("disc")] - r.r[:, r.body("ring")], axis=1)
    assert np.allclose(d, .07, atol=1e-7) and np.ptp(E) < 1e-6 * np.abs(E).max() + 1e-6 and max(max(v) for v in balance(r, sc).values()) < 1e-8 and r.dof == 3


def test_pull_is_reported():
    r = run(cam(ring(.05, (.01, 0)), line((-.1, .05), (.1, .05)), .05, motor=40.0), .5); assert any("pull at each other" in n for n in r.notes)      # e w^2 = 16 m/s^2 > g


def test_leaving_the_end_of_a_curve_is_reported():
    r = run(cam(ring(.05, (.01, 0)), line((-.005, .05), (.02, .05)), .05)); assert any("leaves the end" in n for n in r.notes)


@pytest.mark.parametrize("a,b,msg", [(ring(.05), np.array(ring(.05, (0, .1)))[:, [0, 2, 1]].tolist(), "parallel"), ([[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 0, 0]], "common plane|touch")])
def test_bad_curves(a, b, msg):
    with pytest.raises(ValueError, match=msg): run(cam(a, b, .05), .1)


# ---------------------------------------------------------------- intermittent
RIGID = dict(model="rigid", e=0.0, mu_s=0.0, mu_d=0.0); SOFT = dict(model="elastic", k=1e8, exp=1.5, cmax=300., dmax=1e-5, mu_s=0.0, mu_d=0.0)
def plate(sc, moving, shape, ground, law, closed=True, ground_closed=False, **k):
    """'b' moves in the plane z = 0 only; the curve of the ground part 'g' is fixed."""
    sc.parts = [part("g", fixed=True), moving]; sc.forces = [grav(), ForceDef("c", "contact", dict(curves=[dict(part="g", pieces=ground, closed=ground_closed), dict(part="b", pieces=shape, closed=closed)], **{**law, **k}))]
    sc.joints = [JointDef("p", "planar", GROUND, "b", moving.com, [0, 0, 1])]; return sc


@pytest.mark.parametrize("law,tol", [(RIGID, 2e-5), (SOFT, 1e-4)])
def test_disc_rests_then_rolls_down_a_slope(law, tol):
    """Rolling without slip: a = g sin b / (1 + I / m R^2); normal force m g cos b."""
    R, b, m, I = .05, .3, 2.0, .0025; n = np.array([math.sin(b), math.cos(b)]); u = np.array([math.cos(b), -math.sin(b)]); c = R * n; sc = plate(Scene(), part("b", (*c, 0), m, I), [ring(R, c, 180)], [line(-.2 * u, 3 * u)], law, mu_s=.4, mu_d=.35)
    r = run(sc, .5); i = r.body("b"); a = g0 * math.sin(b) / (1 + I / (m * R * R)); assert np.allclose(r.r[-1, i, :2], c + u * a * .5**2 / 2, atol=2e-4 if law is RIGID else 2e-3) and np.allclose(r.r[:, i, :2] @ n, R, atol=tol)
    F = r.contact_force["g | b"]; assert np.allclose(-F[10:-1, :2] @ n, m * g0 * math.cos(b), rtol=2e-2) and max(balance(r, sc)["b"]) < 1e-6


def test_disc_bounces():
    R, h, e = .05, .1, .6; r = run(plate(Scene(), part("b", (0, R + h, 0)), [ring(R, (0, R + h))], [line((-.3, 0), (.3, 0))], RIGID, e=e), .6); t1 = math.sqrt(2 * h / g0); x = r.impacts
    assert x[0]["t"] == pytest.approx(t1, abs=1e-4) and x[1]["t"] == pytest.approx(t1 * (1 + 2 * e), abs=1e-3) and np.linalg.norm(x[0]["impulse"]) == pytest.approx(2 * g0 * t1 * (1 + e), rel=1e-3)


def square(s, c, turn=0.0):
    P = s / 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]); R = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]); P = P @ R.T + c; return [line(P[k], P[(k + 1) % 4]) for k in range(4)]


@pytest.mark.parametrize("law", [RIGID, SOFT])
def test_square_with_corners_rests_flat(law):
    sc = plate(Scene(), part("b", (0, .05, 0)), square(.1, (0, .05)), [line((-.3, 0), (.3, 0))], law); r = run(sc, .5); i = r.body("b"); assert np.allclose(r.r[:, i, 1], .05, atol=2e-6 if law is RIGID else 5e-5) and np.allclose(r.w[-1, i], 0, atol=1e-5) and np.allclose(r.contact_force["g | b"][25:-1, 1], -2 * g0, rtol=1e-2) and max(balance(r, sc)["b"]) < 1e-6


def test_square_falls_onto_its_corner_then_onto_its_side():
    r = run(plate(Scene(), part("b", (0, .09, 0), 2.0, 2 * .01 / 6), square(.1, (0, .09), .5), [line((-.4, 0), (.4, 0))], RIGID, mu_s=.6, mu_d=.5), 1.0); i = r.body("b"); q = r.q[-1, i]; a = 2 * math.atan2(q[3], q[0]) + .5
    assert r.r[-1, i, 1] == pytest.approx(.05, abs=1e-5) and abs(math.remainder(a, math.pi / 2)) < 1e-4 and np.linalg.norm(r.v[-1, i]) < 1e-5


def test_corner_of_the_ground_carries_a_disc_and_disc_inside_a_ring():
    """A disc balanced on the top corner of a square; and a disc sliding to and fro in a hollow with the period of a pendulum of length R - q."""
    r = run(plate(Scene(), part("b", (0, .05, 0)), [ring(.05, (0, .05))], square(.1, (0, -.1 / math.sqrt(2)), math.pi / 4), RIGID, ground_closed=True), .1); assert np.allclose(r.r[:, r.body("b"), 1], .05, atol=1e-5) and np.allclose(r.contact_force["g | b"][1:-1, 1], -2 * g0, rtol=1e-3)
    L, a0 = .25, .1; c = L * np.array([math.sin(a0), -math.cos(a0)]); r = run(plate(Scene(), part("b", (*c, 0)), [ring(.05, c)], [ring(.3, n=180)], RIGID, ground_closed=True), 1.2); i = r.body("b"); T = 2 * math.pi * math.sqrt(L / g0) * (1 + a0**2 / 16)
    assert np.allclose(np.linalg.norm(r.r[:, i], axis=1), L, atol=1e-5) and np.interp(T, r.t, r.r[:, i, 0]) == pytest.approx(c[0], rel=2e-3) and np.interp(T / 2, r.t, r.r[:, i, 0]) == pytest.approx(-c[0], rel=2e-3)


def test_same_part_and_crossing_curves_refused():
    sc = plate(Scene(), part("b", (0, .05, 0)), [ring(.05, (0, .0))], [line((-.3, 0), (.3, 0))], RIGID)
    with pytest.raises(ValueError, match="cross"): run(sc, .1)
    sc.forces[1].params["curves"][1]["part"] = "g"
    with pytest.raises(ValueError, match="same part"): run(sc, .1)


def test_geneva_drive_from_the_sample_file():
    """Pin on a crank in the slots of a wheel (outlines picked from the parts, with corners): one turn of the crank turns the wheel by a quarter, the other way round.
    In between: tan(wheel) = sin(b) / (sqrt(2) - cos(b)), b = crank angle from the line of centres."""
    import os
    from motion.project import Project
    from motion.step_import import outline
    pr = Project.from_step(os.path.join(os.path.dirname(__file__), "..", "samples", "geneva.step")); sc = pr.scene; pin, c1 = outline(pr.geom("crank").shape, np.array([-50, 0, 8]) * 1e-3); star, c2 = outline(pr.geom("wheel").shape, np.array([30, 3, 8]) * 1e-3)
    assert c1 and len(pin) == 1 and not c2 and len(star) == 16; P = np.vstack([p[:-1] for p in star]); assert np.allclose(star[0][0], star[-1][-1], atol=1e-6) and np.allclose(np.linalg.norm(np.array(pin[0]) - [-.05, 0, .008], axis=1), .005, atol=1e-7)
    d = .05 * math.sqrt(2); sc.joints = [JointDef("h", "revolute", GROUND, "crank", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": W})), JointDef("w", "revolute", GROUND, "wheel", [d, 0, 0], [0, 0, 1])]
    as_list = lambda q: [np.asarray(x).tolist() for x in q]; sc.forces = [ForceDef("c", "contact", dict(curves=[dict(part="crank", pieces=as_list(pin), closed=True), dict(part="wheel", pieces=as_list(star), closed=False)], **RIGID))]
    r = NativeEngine().run(sc, .7, .005); a = r.joint_motion["w"]; k = np.arange(80, 123); b = W * r.t[k] - math.pi; want = np.arctan2(np.sin(b), math.sqrt(2) - np.cos(b)); print(np.degrees(np.abs(-a[k] - math.pi / 4 - want).max()), np.degrees(a[-1]))
    assert np.allclose(a[:70], 0, atol=1e-9) and np.allclose(-a[k] - math.pi / 4, want, atol=math.radians(.35))              # play 0.05 mm at the smallest arm of 20.7 mm: 0.14 deg on each side
