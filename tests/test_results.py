"""Result types against formulas: orientation angles, motion seen from a moving part, 3-point angle, energies, friction force."""
import math
import types
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Ro
from motion.engine import NativeEngine
from motion.quantities import ALL, SPECIAL, evaluate, orientation, relative_motion
from motion.scene import ForceDef, GROUND, JointDef, MotorDef, PartDef, Scene
import test_contact as TC

g0 = 9.80665
KIN = "Displacement / Velocity / Acceleration"
def pr(sc): return types.SimpleNamespace(scene=sc)


def test_rotation_sequences_against_scipy():
    rng = np.random.default_rng(1); a = np.stack([rng.uniform(-179, 179, 50), rng.uniform(1, 89, 50), rng.uniform(-179, 179, 50)], 1)
    assert np.allclose(orientation("Euler angles", Ro.from_euler("ZXZ", a, degrees=True).as_matrix()), a)              # capitals: body-fixed axes
    assert np.allclose(orientation("Bryant angles", Ro.from_euler("XYZ", a, degrees=True).as_matrix()), a)
    assert np.allclose(orientation("Yaw / pitch / roll", Ro.from_euler("ZYX", a * [1, -1, 1], degrees=True).as_matrix()), a)
    n = np.array([1, 2, 2]) / 3; A = Ro.from_rotvec(np.outer([0, 1.0, 3.0], n)).as_matrix()
    assert np.allclose(orientation("Rodrigues parameters", A), np.outer(np.tan([0, 0.5, 1.5]), n))
    assert np.isnan(orientation("Rodrigues parameters", np.diag([1.0, -1, -1])[None])).all()                            # half turn: infinite
    for k in range(3):
        y = orientation("Projection angles", Ro.from_rotvec(np.eye(3)[[k]] * 0.7).as_matrix())[0]; assert np.allclose(y, np.degrees(0.7) * np.eye(3)[k])


@pytest.mark.parametrize("name,seq,s", [("Euler angles", "ZXZ", 1), ("Bryant angles", "XYZ", 1), ("Yaw / pitch / roll", "ZYX", -1)])
def test_locked_positions_still_describe_the_same_rotation(name, seq, s):
    mid = 0 if seq == "ZXZ" else 90
    A = Ro.from_euler(seq, [[30, s * mid, 25], [-80, s * -mid, 10]], degrees=True).as_matrix(); y = orientation(name, A) * [1, s, 1]
    assert np.allclose(Ro.from_euler(seq, y, degrees=True).as_matrix(), A, atol=1e-6)


def arm(speed=2.0, slide=0.0):
    """Arm turning about Z at the origin; a block slides outward on it."""
    sc = Scene(); I = np.diag([1e-3, 2e-3, 3e-3]).tolist()
    sc.parts = [PartDef("arm", 1000, False, 1.0, [0.1, 0, 0], I), PartDef("block", 1000, False, 0.5, [0.2, 0, 0], I)]
    sc.joints = [JointDef("pin", "revolute", GROUND, "arm", [0, 0, 0], [0, 0, 1], motor=MotorDef("constant", {"speed": speed})),
                 JointDef("slide", "prismatic", "arm", "block", [0.2, 0, 0], [1, 0, 0], motor=MotorDef("constant", {"speed": slide}))]
    sc.forces = [ForceDef("gravity", "gravity", {"g": [0, -g0, 0]})]; return sc


def test_motion_seen_from_a_turning_part_and_its_directions():
    sc = arm(2.0, 0.3); r = NativeEngine().run(sc, 1.0, 0.05); t = r.t; x = 0.2 + 0.3 * t
    p, v, a, w, al, A = relative_motion(r, "block", [0.2, 0, 0], "arm", [0, 0, 0])
    assert np.allclose(p, np.outer(x, [1, 0, 0]), atol=1e-9) and np.allclose(v, [0.3, 0, 0], atol=1e-9)
    assert max(np.abs(q).max() for q in (a, w, al, A - np.eye(3))) < 1e-8                                                # centrifugal and Coriolis removed
    ev = lambda n, c, **k: evaluate(r, pr(sc), KIN, n, "block", c, **k)[1]
    assert np.allclose(ev("Linear velocity", "Radial"), 300) and np.allclose(ev("Linear velocity", "X", ref="arm", ref_point=[0, 0, 0]), 300)
    s = np.hypot(0.3, 2 * x); assert np.allclose(ev("Linear acceleration", "Tangential"), 1e3 * 4 * x * 0.3 / s)                 # a = (-4x, 2*2*0.3)
    assert np.allclose(ev("Linear acceleration", "Normal"), 1e3 * (8 * x * x + 0.36) / s)
    assert np.allclose(ev("Position of point", "Magnitude", ref="arm", ref_point=[0.1, 0, 0]), 1e3 * (x - 0.1))
    y = evaluate(r, pr(sc), "Orientation", "Projection angles", "block", "About Z axis")[1]; assert np.allclose(y, np.degrees(2 * t))


def test_angle_from_three_points():
    sc = arm(1.0); r = NativeEngine().run(sc, 1.0, 0.05); f = lambda **k: evaluate(r, pr(sc), KIN, "Angle from 3 points", "block", "Magnitude", [0.2, 0, 0], **k)[1]
    assert np.allclose(f(ref=None, ref_point=[0.5, 0, 0], corner=(None, [0, 0, 0])), np.degrees(r.t), atol=1e-5)
    assert np.allclose(f(ref="arm", ref_point=[0.1, 0.1, 0], corner=("arm", [0.1, 0, 0])), 90)
    with pytest.raises(ValueError): f(ref=None, ref_point=[0, 0, 0], corner=(None, [0, 0, 0]))


def test_energies_per_part_and_total():
    sc = arm(2.0); r = NativeEngine().run(sc, 1.0, 0.05); e = lambda n, p: evaluate(r, pr(sc), "Momentum / Energy / Power", n, p)[1]
    assert np.allclose(e("Translational kinetic energy", "block"), 0.5 * 0.5 * 0.4 ** 2) and np.allclose(e("Angular kinetic energy", "block"), 0.5 * 3e-3 * 4)
    assert np.allclose(e("Potential energy change", "arm"), g0 * 0.1 * np.sin(2 * r.t), atol=1e-7)
    assert np.allclose(e("Total kinetic energy", ALL), r.ke) and np.allclose(e("Potential energy change", ""), r.pe - r.pe[0])


@pytest.mark.parametrize("model", ["rigid", "elastic"])
def test_contact_friction_on_a_slope(model):
    import trimesh
    th, mu = math.radians(30), 0.3; R = trimesh.transformations.rotation_matrix(th, (0, 0, 1)); n = np.array([-math.sin(th), math.cos(th), 0]); up = np.array([math.cos(th), math.sin(th), 0])
    sc = Scene(); f = trimesh.creation.box((6, .2, 2)); f.apply_transform(R); b = trimesh.creation.box((.2, .1, .2)); b.apply_transform(R); b.apply_translation(n * .15 + up)
    TC.add_part(sc, "floor", f, 1000, fixed=True); TC.add_part(sc, "block", b, 500); sc.forces = [ForceDef("gravity", "gravity", {"g": [0, -g0, 0]})]
    if model == "rigid": sc.forces.append(ForceDef("c", "contact", dict(model="rigid", parts=["floor", "block"], e=0.0, mu_s=mu, mu_d=mu)))
    else: TC.contact(sc, ["floor", "block"], cmax=2e4)
    r = NativeEngine().run(sc, 0.3, 0.02); fr = lambda k: np.stack([evaluate(r, pr(sc), "Forces", "Contact friction force", k, c)[1] for c in "XYZ"], 1)[-1]
    W = sc.part("block").mass * g0; assert np.allclose(fr("block | floor"), mu * W * math.cos(th) * up, atol=2e-3 * W)                # on the block: UP the slope
    assert np.allclose(fr("floor | block"), -fr("block | floor"))
