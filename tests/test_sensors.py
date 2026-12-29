"""Own coordinate systems, stored curves and sensors against formulas (pendulum arm turning at constant speed)."""
import math
import numpy as np
import pytest
from motion.engine import NativeEngine
from motion.project import Project
from motion.quantities import curve, sensor
from motion.scene import GROUND, CsysDef, ForceDef, JointDef, MotorDef, PartDef, Scene, SensorDef

KIN, W, R, M = "Displacement / Velocity / Acceleration", 2 * math.pi, .3, 2.0


@pytest.fixture(scope="module")
def run():
    sc = Scene(); sc.parts = [PartDef("p", 1000, False, M, [R, 0, 0], (np.eye(3) * .01).tolist())]; sc.joints = [JointDef("h", "revolute", GROUND, "p", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": W}))]
    sc.forces = [ForceDef("g", "gravity", {"g": [0, -9.80665, 0]})]; sc.csys = [CsysDef("fix", GROUND, [.1, .2, 0], [0, 0, 2], [0, 3, 1]), CsysDef("rad", "p", [0, 0, 0], [0, 0, 1], [1, 0, 0]), CsysDef("tip", "p", [R, 0, 0], [1, 0, 0], [0, 1, 0])]
    pr = Project(sc); return NativeEngine().run(sc, 1.0, .01), pr


def C(name, comp, axes=None, target="p", cat=KIN, **k): return dict(category=cat, name=name, target=target, comp=comp, axes=axes, **k)


def test_fixed_axes(run):
    """'fix': X is world Y, Y is world -X, origin at (0.1, 0.2)."""
    r, pr = run; a = W * r.t; f = lambda *x: curve(r, pr, C(*x))[1]
    assert np.allclose(f("Position of point", "X", "fix"), 1e3 * (R * np.sin(a) - .2), atol=1e-5) and np.allclose(f("Position of point", "Y", "fix"), -1e3 * (R * np.cos(a) - .1), atol=1e-5)
    assert np.allclose(f("Linear velocity", "X", "fix"), 1e3 * R * W * np.cos(a), atol=1e-4) and np.allclose(f("Linear velocity", "Magnitude", "fix"), 1e3 * R * W)


def test_moving_axes(run):
    r, pr = run; a = W * r.t; F = "Forces"; f = lambda *x, **k: curve(r, pr, C(*x, **k))[1]
    assert np.allclose(f("Linear acceleration", "X", "rad"), -1e3 * R * W**2, atol=1e-3) and np.allclose(f("Linear acceleration", "Y", "rad"), 0, atol=1e-3) and np.allclose(f("Linear velocity", "Y", "rad"), 1e3 * R * W)
    assert np.allclose(f("Reaction force", "X", "rad", target="h", cat=F), -M * R * W**2 + M * 9.80665 * np.sin(a), atol=1e-6) and np.allclose(f("Reaction force", "Y", "rad", target="h", cat=F), M * 9.80665 * np.cos(a), atol=1e-6)
    assert np.allclose(f("Position of point", "Magnitude", "tip"), 0, atol=1e-6) and np.allclose(f("Linear acceleration", "Z", "tip"), -1e3 * R * W**2, atol=1e-3)       # Z of 'tip' points outwards
    assert np.allclose(f("Linear velocity", "Y", "rad", ref="p", ref_point=[0, 0, 0]), 0, atol=1e-6) and "in rad" in curve(r, pr, C("Linear velocity", "Y", "rad"))[2]


def test_errors(run):
    r, pr = run
    with pytest.raises(ValueError, match="no coordinate system"): curve(r, pr, C("Linear velocity", "X", "nix"))
    with pytest.raises(ValueError, match="along Z"): CsysDef("q", GROUND, [0] * 3, [0, 0, 1], [0, 0, 2]).axes()
    with pytest.raises(ValueError, match="Z direction"): CsysDef("q", GROUND, [0] * 3, [0, 0, 0]).axes()


@pytest.mark.parametrize("what,want", [("largest", R), ("smallest", -R), ("average", 0), ("root mean square", R / math.sqrt(2)), ("last value", R), ("value at a time", R * math.cos(W * .3))])
def test_sensor_values(run, what, want): assert sensor(*run, SensorDef("s", C("Position of point", "X"), what, .3))[0] == pytest.approx(1e3 * want, abs=1e-3)


@pytest.mark.parametrize("alert,low,high,on", [("above", 200, 0, True), ("above", 400, 0, False), ("below", 0, 400, True), ("below", 0, 200, False), ("between", 200, 400, True), ("between", 0, 100, False), ("not between", 0, 100, True), ("not between", 200, 400, False), ("", 0, 0, False)])
def test_alerts(run, alert, low, high, on): assert sensor(*run, SensorDef("s", C("Position of point", "X"), "largest", 0, alert, low, high))[1] is on


def test_sensor_past_the_end_and_saving(run):
    r, pr = run
    with pytest.raises(ValueError, match="run ends"): sensor(r, pr, SensorDef("s", C("Position of point", "X"), "value at a time", 5))
    sc = pr.scene; sc.sensors = [SensorDef("s", C("Position of point", "X", "fix"), "average", 0, "between", 1, 2)]; sc.curves = [C("Linear velocity", "Y")]; q = Scene.from_json(sc.to_json()); assert q.sensors == sc.sensors and q.csys == sc.csys and q.curves == sc.curves
    import json; d = json.loads(sc.to_json()); [d.pop(k) for k in ("sensors", "csys", "curves")]; old = Scene.from_json(json.dumps(d)); assert old.sensors == [] and old.csys == [] and old.curves == []        # studies saved before
