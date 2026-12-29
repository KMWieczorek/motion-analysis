"""Contact between real CAD parts with hollows: a Geneva drive from a STEP file, against its closed-form motion."""
import math
import numpy as np
import pytest
from motion.engine import NativeEngine
from motion.project import Project
from motion.scene import ForceDef, JointDef, MotorDef

A, D = 0.05, 0.05 * math.sqrt(2)


def geneva(rpm=60.0):
    pr = Project.from_step("samples/geneva.step"); sc = pr.scene
    sc.joints = [JointDef("crank pivot", "revolute", "ground_base", "crank", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": rpm * 2 * math.pi / 60})),
                 JointDef("wheel pivot", "revolute", "ground_base", "wheel", [D, 0, 0], [0, 0, 1])]
    sc.forces = [ForceDef("contact", "contact", dict(parts=["crank", "wheel"], k=1e8, exp=1.5, cmax=500.0, dmax=1e-5, mu_s=0.1, mu_d=0.08, v_s=1e-3, v_d=1e-2))]
    pr.prepare_collision()
    return pr


def angle(res, name):
    q = res.q[:, res.body(name)]
    return np.unwrap(2 * np.arctan2(q[:, 3], q[:, 0]), period=2 * math.pi)


def test_geneva_wheel_follows_closed_form_and_indexes_90_degrees():
    pr = geneva(); res = NativeEngine().run(pr.scene, 1.0, 0.005)
    th = angle(res, "crank") + math.pi                       # pin angle, starts at 180 deg
    wh = angle(res, "wheel")
    al = th - 2 * math.pi                                    # 0 = pin on the line of centres
    eng = np.abs(al) < math.radians(42)
    ideal = -math.pi / 4 - np.arctan2(A * np.sin(al), D - A * np.cos(al))      # wheel turns against the crank
    play = 0.00015 / (D - A)                                 # slot, disc clearance and compression at the smallest radius
    assert np.max(np.abs(wh - ideal)[eng]) < play
    assert np.max(np.abs(wh[al < -math.radians(50)])) < 0.02                   # locked before the pin enters
    assert np.max(np.abs(wh[al > math.radians(50)] + math.pi / 2)) < 0.02      # one 90 deg step, then locked
    # contact force: slot force x distance to the pin = wheel inertia x closed-form angular acceleration
    w = 2 * math.pi; t = np.linspace(0, 1, 100001); a2 = w * t - math.pi
    acc = np.gradient(np.gradient(-np.arctan2(A * np.sin(a2), D - A * np.cos(a2)), t), t)
    I = pr.scene.part("wheel").inertia[2][2]
    sel = (np.abs(al) > math.radians(13)) & (np.abs(al) < math.radians(31))
    rho = np.sqrt(A**2 + D**2 - 2 * A * D * np.cos(al))
    Fc = np.linalg.norm(res.contact_force["crank | wheel"], axis=1)
    ratio = Fc[sel] * rho[sel] / (I * np.abs(np.interp(res.t, t, acc))[sel])
    print("force ratio", ratio.round(3))
    assert np.median(ratio) == pytest.approx(1.0, abs=0.03)
