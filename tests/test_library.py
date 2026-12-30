"""Library of motion elements, and the shape of the springs in the 3D view."""
import math, os
import numpy as np
import pytest
from motion import coil, library as L
from motion.engine import NativeEngine
from motion.scene import ForceDef, GROUND, JointDef, MotorDef, PartDef, Scene


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch): monkeypatch.setenv("MOTION_LIBRARY", str(tmp_path / "lib")); return tmp_path / "lib"


def scene(name="b", com=(.1, 0, 0)): sc = Scene(); sc.parts = [PartDef("base", fixed=True), PartDef(name, 1000, False, 2.0, list(com), (np.eye(3) * .01).tolist())]; return sc
SPRING = ForceDef("s", "spring", dict(a=GROUND, b="b", k=200.0, c=1.0, k_exp=1.0, c_exp=1.0, point_a=[0, 0, 0], point_b=[.1, 0, 0], free_length=.08, display={}))


def test_motor_and_forces_come_back(folder):
    m = MotorDef("oscillating", dict(amplitude=.2, freq_hz=2.0)); L.save("Shaker", L.element(m, "prismatic")); L.save("Soft spring", L.element(SPRING)); L.save("Earth", L.element(ForceDef("g", "gravity", dict(g=[0, -9.80665, 0]))))
    items, bad = L.load(); assert not bad and list(items) == ["Earth", "Shaker", "Soft spring"]; assert items["Shaker"]["moves"] == "slide" and MotorDef(**items["Shaker"]["data"]) == m and "sliding" in L.label(items["Shaker"])
    f, gone = L.place(items["Soft spring"], scene(), "new"); assert not gone and f.params == SPRING.params and f.name == "new"
    f.params["point_b"][0] = 9; assert items["Soft spring"]["data"]["params"]["point_b"][0] == .1                                                        # the saved one is not changed


def test_part_that_is_missing():
    f, gone = L.place(L.element(SPRING), scene("arm", (.3, .1, 0)), "s"); assert gone == ["b"] and f.params["b"] == "arm" and f.params["point_b"] == [.3, .1, 0] and f.params["a"] == GROUND
    a = ForceDef("t", "applied", dict(part="x", point=[1, 1, 1], direction=[1, 0, 0], magnitude=3.0, reaction="y", reaction_point=[0, 0, 0], torque=False)); f, gone = L.place(L.element(a), scene(), "t"); assert gone == ["x", "y"] and f.params["part"] == "b" and f.params["reaction"] == GROUND


def test_contact_is_saved_as_a_law():
    c = ForceDef("c", "contact", dict(model="rigid", e=.3, mu_s=.2, mu_d=.1, parts=["a", "b"], curves=[1, 2])); p = L.element(c)["data"]["params"]; assert p == dict(model="rigid", e=.3, mu_s=.2, mu_d=.1) and len(c.params["curves"]) == 2


def test_names_replacing_deleting_and_bad_files(folder):
    e = L.element(SPRING); L.save("s", e)
    with pytest.raises(FileExistsError): L.save("s", e)
    L.save("s", e, replace=True)
    for n in ("", "a/b", "..\\x", "a.", "x:y"):
        with pytest.raises(ValueError): L.save(n, e)
    (folder / "junk.json").write_text("{oops"); (folder / "other.json").write_text('{"a": 1}'); (folder / "list.json").write_text("[1]"); items, bad = L.load(); assert list(items) == ["s"] and len(bad) == 3
    L.remove("s"); assert not L.load()[0]


def test_display_does_not_change_the_motion():
    out = []
    for d in ({}, None, dict(coil_d=.02, coils=5.0, wire_d=.001)): sc = scene(); f = ForceDef("s", "spring", {**SPRING.params, "display": d}); sc.forces = [f]; assert Scene.from_json(sc.to_json()).forces[0].params["display"] == d; out.append(NativeEngine().run(sc, .3, .01).r)
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])


@pytest.mark.parametrize("p,q", [((0, 0, 0), (0, 0, .1)), ((.01, .02, 0), (-.05, .02, .03)), ((0, 0, 0), (.2, 0, 0))])
def test_helix(p, q):
    """Ends at the two points, radius D/2, the number of turns asked for, tube at half the wire diameter from the centre line."""
    D, n, d = .02, 6.0, .002; C = coil.helix(p, q, D, n); assert np.allclose(C[0], p) and np.allclose(C[-1], q); u = np.subtract(q, p) / np.linalg.norm(np.subtract(q, p)); X = C - p; r = X - np.outer(X @ u, u); assert np.linalg.norm(r, axis=1).max() == pytest.approx(D / 2)
    m = r[8:-8]; m = m / np.linalg.norm(m, axis=1, keepdims=True); turn = np.arccos(np.clip((m[1:] * m[:-1]).sum(1), -1, 1)).sum() / (2 * math.pi); assert turn == pytest.approx(n * (len(m) - 1) / (n * 20), rel=1e-6)
    T = coil.tube(C, d); assert np.allclose(np.linalg.norm(T.reshape(len(C), coil.SIDES, 3) - C[:, None], axis=2), d / 2); F = coil.faces(len(C)).reshape(-1, 5); assert F[:, 1:].max() == len(T) - 1 and len(F) == (len(C) - 1) * coil.SIDES


def test_spiral_turns_with_the_part_and_zero_length_is_harmless():
    a, b = (coil.spiral((0, 0, 0), (0, 0, 1), .02, 5, t) for t in (0.0, .5)); assert np.allclose(a[-1], b[-1], atol=1e-12); assert math.atan2(b[0][1], b[0][0]) - math.atan2(a[0][1], a[0][0]) == pytest.approx(.5)       # inner end turns by +0.5 rad, outer end stays
    assert np.isfinite(coil.tube(coil.helix((0, 0, 0), (0, 0, 0), .02, 5), .001)).all()
