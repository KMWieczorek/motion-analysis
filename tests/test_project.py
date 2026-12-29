import math
import numpy as np
from motion.project import Project
from motion.scene import JointDef, MotorDef, ForceDef, Scene
from motion.engine import NativeEngine

STEP = "samples/slider_crank.step"
r_, l_, th0 = 0.1, 0.3, 0.5


def build(omega=20.0):
    pr = Project.from_step(STEP)
    x0 = r_ * math.cos(th0) + math.sqrt(l_**2 - (r_ * math.sin(th0)) ** 2)
    B = [r_ * math.cos(th0), r_ * math.sin(th0), 0]
    sc = pr.scene
    sc.joints = [
        JointDef("motor", "revolute", "ground_rail", "crank", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": omega})),
        JointDef("crank-rod", "revolute", "crank", "rod", B, [0, 0, 1]),
        JointDef("rod-piston", "revolute", "rod", "piston", [x0, 0, 0], [0, 0, 1]),
        JointDef("slide", "prismatic", "ground_rail", "piston", [x0, 0, 0], [1, 0, 0]),
    ]
    return pr


def test_step_import_mass_properties():
    pr = Project.from_step(STEP)
    names = [p.name for p in pr.scene.parts]
    assert names == ["ground_rail", "crank", "rod", "piston"]
    rail = pr.scene.part("ground_rail")
    assert rail.fixed and abs(rail.mass - 7850 * 600 * 40 * 10e-9) < 1e-6
    assert np.allclose(rail.com, [0.2, 0, -0.03], atol=1e-9)
    # box inertia about the centre of mass, global axes: Izz = m (a^2 + b^2)/12 with a = 0.6, b = 0.04
    assert rail.inertia[2][2] == np.float64(rail.inertia[2][2]) and abs(rail.inertia[2][2] - rail.mass * (0.6**2 + 0.04**2) / 12) < 1e-9


def test_end_to_end_slider_crank_from_step():
    pr = build()
    res = NativeEngine().run(pr.scene, 0.4, 0.002)
    assert (res.dof, res.redundant) == (0, 3) and not [w for w in res.warnings if "did not match" in w]
    om = 20.0
    th = th0 + om * res.t
    x = r_ * np.cos(th) + np.sqrt(l_**2 - r_**2 * np.sin(th) ** 2)
    p, v, a = res.point_kinematics("piston", [r_ * math.cos(th0) + math.sqrt(l_**2 - (r_ * math.sin(th0)) ** 2), 0, 0])
    assert np.max(np.abs(p[:, 0] - x)) < 1e-8
    assert v[0, 0] < 0 and np.max(np.abs(p[:, 1:])) < 1e-9
    # motor power balance incl. gravity-free: P = T*om = dKE/dt (gravity absent in this scene)
    T = res.motor_effort["motor"]
    dke = np.gradient(res.ke, res.t)
    assert np.max(np.abs((T * om - dke)[1:-1])) < 0.003 * np.max(np.abs(T * om))      # finite-difference tolerance
    # scene round trip
    sc2 = Scene.from_json(pr.scene.to_json())
    res2 = NativeEngine().run(sc2, 0.1, 0.01)
    assert np.allclose(res2.r, res.r[::5][:len(res2.t)], atol=1e-8)
