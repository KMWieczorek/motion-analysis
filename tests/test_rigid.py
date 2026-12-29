"""Rigid contact against exact answers: impact, stick, slip, hollow parts, a CAD mechanism, and the loads file for FEA."""
import json, math
import numpy as np
import pytest
import trimesh
from motion.engine import NativeEngine
from motion.loads import balance, export_loads
from motion.scene import ForceDef, JointDef, Scene
import test_contact as TC
import test_contact_cad as CAD

g0 = 9.80665
def rigid(parts, **k): return ForceDef("contact", "contact", {**dict(model="rigid", parts=parts, e=0.0, mu_s=0.3, mu_d=0.25, v_impact=0.01), **k})
def gravity(*g): return ForceDef("gravity", "gravity", {"g": list(g)})


@pytest.mark.parametrize("e", [0.0, 0.5])
def test_ball_impact_impulse_and_rebound(e):
    sc = TC.ball_scene(0.0); sc.forces = [gravity(0, -g0, 0), rigid(["floor", "ball"], e=e)]
    res = NativeEngine().run(sc, 0.7, 0.01); y = res.r[:, res.body("ball"), 1] - 0.05; m = sc.part("ball").mass; v = math.sqrt(2 * g0 * 0.3)
    x = res.impacts[0]
    assert x["t"] == pytest.approx(v / g0, abs=1e-6) and x["speed"] == pytest.approx(v, rel=1e-5) and (x["a"], x["b"]) == ("floor", "ball")
    assert np.allclose(x["impulse"], [0, m * v * (1 + e), 0], atol=1e-5)                       # pushes the ball UP
    assert y.min() > -1e-6                                                                     # no penetration
    if e: assert y[26:].max() == pytest.approx(0.3 * e * e, rel=1e-3)
    else: assert len(res.impacts) == 1 and np.allclose(res.contact_force["floor | ball"][-1], [0, -m * g0, 0], atol=1e-6)


@pytest.mark.parametrize("mu", [0.3, 0.7])
def test_block_on_incline_slides_or_truly_sticks(mu):
    th = math.radians(30); R = trimesh.transformations.rotation_matrix(th, (0, 0, 1)); n = np.array([-math.sin(th), math.cos(th), 0]); up = np.array([math.cos(th), math.sin(th), 0])
    sc = Scene(); f = trimesh.creation.box((6, .2, 2)); f.apply_transform(R); b = trimesh.creation.box((.2, .1, .2)); b.apply_transform(R); b.apply_translation(n * .15 + up)
    TC.add_part(sc, "floor", f, 1000, fixed=True); TC.add_part(sc, "block", b, 500); sc.forces = [gravity(0, -g0, 0), rigid(["floor", "block"], mu_s=mu, mu_d=mu)]
    res = NativeEngine().run(sc, 0.5, 0.01); d = res.r[-1, 2] - res.r[0, 2]; W = sc.part("block").mass * g0
    s = 0.5 * g0 * (math.sin(th) - mu * math.cos(th)) * 0.25 if mu < math.tan(th) else 0.0
    assert -d @ up == pytest.approx(s, abs=1e-8) and abs(d @ n) < 1e-8
    F = -res.contact_force["floor | block"]; ft = min(mu * math.cos(th), math.sin(th))
    assert np.allclose(F, W * (math.cos(th) * n + ft * up), atol=1e-6 * W)                     # friction acts UP the slope
    assert all(max(x) < 1e-6 * W for x in balance(res, sc).values())


def test_ball_in_hollow_bowl_never_overlaps():
    from motion.contact import CollisionShape
    from motion.rigid import find
    bowl = trimesh.Trimesh(np.load(f"{TC.DATA}/bowl_mesh_v.npy"), np.load(f"{TC.DATA}/bowl_mesh_f.npy")); ball = trimesh.creation.icosphere(subdivisions=2, radius=.02); ball.apply_translation((.01, 0, .03))
    sc = Scene(); TC.add_part(sc, "bowl", bowl, 1000, fixed=True); TC.add_part(sc, "ball", ball, 800); sc.forces = [gravity(0, 0, -g0), rigid(["bowl", "ball"])]
    res = NativeEngine().run(sc, 0.5, 0.005); z = res.r[:, 2, 2]
    a, b = (CollisionShape(sc.collision[n]["v"], sc.collision[n]["f"], n) for n in ("bowl", "ball")); from motion.core import quat_to_mat
    gaps = [p.gap for k in range(len(z)) for p in find(a, res.r[k, 1], np.eye(3), b, res.r[k, 2], quat_to_mat(res.q[k, 2]), 1, 2, {})]
    assert min(gaps) > -1e-6 and z[res.t > 0.2].max() < -0.068 and z.min() == pytest.approx(-0.07, abs=2e-4)
    assert np.max(np.diff(res.ke + res.pe)) < 1e-5


def test_geneva_motion_force_and_loads_file(tmp_path):
    pr = CAD.geneva(); sc = pr.scene; sc.forces = [rigid(["crank", "wheel"], mu_s=0.1, mu_d=0.08), gravity(0, 0, -g0)]; A, D = CAD.A, CAD.D
    res = NativeEngine().run(sc, 0.75, 0.005); al = 2 * math.pi * res.t - math.pi; wh = CAD.angle(res, "wheel")
    ideal = -math.pi / 4 - np.arctan2(A * np.sin(al), D - A * np.cos(al)); eng = np.abs(al) < math.radians(42)
    assert np.max(np.abs(wh - ideal)[eng]) < 0.00015 / (D - A) and wh[-1] == pytest.approx(-math.pi / 2, abs=0.01)
    t = np.linspace(0, 1, 100001); a2 = 2 * math.pi * t - math.pi; acc = np.gradient(np.gradient(-np.arctan2(A * np.sin(a2), D - A * np.cos(a2)), t), t)
    sel = (np.abs(al) > math.radians(13)) & (np.abs(al) < math.radians(31)); rho = np.sqrt(A**2 + D**2 - 2 * A * D * np.cos(al))
    ratio = np.linalg.norm(res.contact_force["crank | wheel"], axis=1)[sel] * rho[sel] / (sc.part("wheel").inertia[2][2] * np.abs(np.interp(res.t, t, acc))[sel])
    assert np.median(ratio) == pytest.approx(1, abs=0.03) and np.max(np.abs(ratio - 1)) < 0.12
    # loads file: rebuild the balance of the wheel from the file alone, in STEP coordinates
    f = tmp_path / "loads.json"; export_loads(f, res, sc); d = json.loads(f.read_text()); w = next(p for p in d["parts"] if p["name"] == "wheel")
    assert d["averaged_over_output_step"] and {l["source"] for l in w["loads"]} == {"wheel pivot", "crank | wheel"}
    c = np.array(w["centre_of_mass"]); I = np.array(w["inertia"]); mx = max(np.abs(l["force"]).max() for l in w["loads"])
    F = w["mass"] * (np.array(w["gravity"]) - np.array(w["acceleration"])); om, aa = np.array(w["angular_velocity"]), np.array(w["angular_acceleration"]); T = -aa @ I - np.cross(om, om @ I)
    for l in w["loads"]: F = F + l["force"]; T = T + l["moment"] + np.cross(np.array(l["point"]) - c, l["force"])
    assert np.abs(F).max() < 0.02 * mx and np.abs(T).max() < 0.02 * mx * A
    on = np.array(w["loads"][1]["active"]) & eng; P = np.array(next(l for l in w["loads"] if l["kind"] == "contact")["point"])[on] - [D, 0, 0]
    slot = np.abs(np.abs(P[:, 0]) - np.abs(P[:, 1])) / math.sqrt(2)                             # slots of the drawn wheel run at 45 deg, 5.05 mm half width
    assert np.median(np.abs(slot - 0.005)) < 2e-4


def test_loads_not_fixed_by_rigid_mechanics_are_marked():
    sc = Scene(); b = trimesh.creation.box((.4, .1, .1)); TC.add_part(sc, "door", b, 1000); sc.forces = [gravity(0, 0, -g0)]
    sc.joints = [JointDef(n, "revolute", "ground", "door", [0, 0, z], [0, 0, 1]) for n, z in (("top", .04), ("bottom", -.04))]
    assert set(NativeEngine().run(sc, 0.02, 0.01).shared) == {"top", "bottom"}
    sc.joints = sc.joints[:1]; assert not NativeEngine().run(sc, 0.02, 0.01).shared


def test_joint_loads_of_a_fast_overhung_rotor_are_averaged_in_fixed_directions():
    """Rotor 0.1 m outside its hinge, 30 rad/s (0.6 rad per output step): the hinge carries W and the bending moment 0.1 W, constant in space."""
    from motion.scene import GROUND, MotorDef, PartDef
    sc = Scene(); sc.parts = [PartDef("d", 1000, False, 3.0, [0, 0, 0.1], np.diag([0.01] * 3).tolist())]
    for k in (0, 1): b = trimesh.creation.box((.1, .1, .1)); b.apply_translation([50 + k, 50, 50]); TC.add_part(sc, f"far{k}", b, 1000, fixed=k == 0)
    sc.joints = [JointDef("j", "revolute", GROUND, "d", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": 30.0})), JointDef("hold", "fixed", "far0", "far1", [50, 50, 50])]
    sc.forces = [gravity(0, -g0, 0), rigid(["far0", "far1"])]; res = NativeEngine().run(sc, 0.4, 0.02); W = 3 * g0
    assert np.allclose(res.joint_force[:, 0], [0, W, 0], atol=1e-6) and np.allclose(res.joint_moment[:, 0], [-0.1 * W, 0, 0], atol=1e-6)
    assert all(max(x) < 1e-6 for x in balance(res, sc).values())
