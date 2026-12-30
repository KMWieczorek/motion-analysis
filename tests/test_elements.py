"""Torsional springs, action-reaction forces, spring exponents, joint limits, rigid groups, program version: against formulas and conservation laws."""
import json, math
import numpy as np
import pytest
import trimesh
from motion.engine import NativeEngine
from motion.loads import balance, export_loads
from motion.scene import CouplingDef, EventDef, ForceDef, GROUND, GroupDef, JointDef, MotorDef, PartDef, Scene
import test_contact as TC

g0 = 9.80665
def grav(*g): return ForceDef("gravity", "gravity", {"g": list(g)})
def part(n, m=2.0, com=(0, 0, 0), I=0.01, **k): return PartDef(n, 1000, False, m, list(com), (np.eye(3) * I if np.isscalar(I) else np.array(I)).tolist(), **k)
def hinge(b="d", a=GROUND, name="j", pt=(0, 0, 0), ax=(0, 0, 1), **k): return JointDef(name, "revolute", a, b, list(pt), list(ax), **k)


def run(sc, T, dt, rigid=False, tol=1e-6):
    if rigid:                                               # two far-away blocks with rigid contact switch the solver
        for k in (0, 1): b = trimesh.creation.box((.1, .1, .1)); b.apply_translation([50 + k, 50, 50]); TC.add_part(sc, f"far{k}", b, 1000, fixed=k == 0)
        sc.joints.append(JointDef("hold", "fixed", "far0", "far1", [50, 50, 50])); sc.forces.append(ForceDef("c", "contact", dict(model="rigid", parts=["far0", "far1"])))
    r = NativeEngine().run(sc, T, dt); assert all(max(x) < tol for x in balance(r, sc).values()), balance(r, sc); return r


# ---------------------------------------------------------------- torsional spring
@pytest.mark.parametrize("rigid", [False, True])
def test_torsional_spring_and_damper_swing(rigid):
    """Disc on a hinge: angle = free angle (1 - decaying cosine). Sign: a positive free angle turns part B in the positive sense."""
    k, c, I, a = 2.0, 0.02, 0.01, 0.5; sc = Scene(); sc.parts = [part("d")]; sc.joints = [hinge()]
    sc.forces = [ForceDef("s", "torsion", dict(a=GROUND, b="d", point=[0, 0, 0], axis=[0, 0, 2], k=k, c=c, free_angle=a))]
    r = run(sc, 0.5, 0.005, rigid); d = c / (2 * I); w = math.sqrt(k / I - d * d); t = r.t
    assert np.allclose(r.joint_motion["j"], a * (1 - np.exp(-d * t) * (np.cos(w * t) + d / w * np.sin(w * t))), atol=5e-6 if rigid else 1e-7)
    assert r.joint_motion["j"][5] > 0


def test_torsional_spring_counts_full_turns():
    """Three full turns wind the spring up to k 6 pi; the motor must supply it and the ground carries nothing but the hinge load."""
    sc = Scene(); sc.parts = [part("d")]; sc.joints = [hinge(motor=MotorDef("constant", {"speed": 6 * math.pi}))]
    sc.forces = [ForceDef("s", "torsion", dict(a=GROUND, b="d", point=[0, 0, 0], axis=[0, 0, 1], k=0.7))]; r = run(sc, 1.0, 0.02)
    assert np.allclose(r.motor_effort["j"], 0.7 * 6 * math.pi * r.t, atol=1e-8)


def test_torsional_spring_between_two_parts_and_exponent():
    """Two free discs: opposite torques, no change of angular momentum; torque = k angle^2 with the sign kept."""
    sc = Scene(); sc.parts = [part("a", I=0.01), part("b", I=0.02, com=(0, 0, 0.1))]
    sc.forces = [ForceDef("s", "torsion", dict(a="a", b="b", point=[0, 0, 0.05], axis=[0, 0, 1], k=3.0, k_exp=2.0, free_angle=0.4))]; r = run(sc, 0.4, 0.01); i, j = r.body("a"), r.body("b")
    assert np.allclose(0.01 * r.w[:, i] + 0.02 * r.w[:, j], 0, atol=1e-9); assert r.alpha[0, j, 2] == pytest.approx(3 * 0.4**2 / 0.02) and r.alpha[0, i, 2] == pytest.approx(-3 * 0.4**2 / 0.01)
    l = {x["part"]: x for x in r.loads}; assert l["a"]["kind"] == "spring" and np.allclose(l["a"]["moment"], -l["b"]["moment"]) and l["b"]["moment"][0, 2] == pytest.approx(0.48)


def test_nonlinear_linear_spring_and_exponents_that_cannot_work():
    sc = Scene(); sc.parts = [part("m", m=1.0)]; f = dict(a=GROUND, b="m", point_a=[-0.2, 0, 0], point_b=[0, 0, 0], k=500.0, c=0.0, free_length=0.15, k_exp=3.0); sc.forces = [ForceDef("s", "spring", f)]
    r = run(sc, 0.1, 0.01); assert r.a[0, r.body("m"), 0] == pytest.approx(-500 * 0.05**3)
    f.update(free_length=0.25, k_exp=2.0); assert NativeEngine().run(sc, 0.01, 0.01).a[0, r.body("m"), 0] == pytest.approx(500 * 0.05**2)       # pushes when short
    f.update(k_exp=-1.0); assert NativeEngine().run(sc, 0.001, 0.001).a[0, r.body("m"), 0] == pytest.approx(500 / 0.05)
    f.update(free_length=None)
    with pytest.raises(ValueError, match="infinite force where it is relaxed"): NativeEngine().run(sc, 0.01, 0.01)
    f.update(k_exp=1.0, c_exp=0.0)
    with pytest.raises(ValueError, match="cannot be 0"): NativeEngine().run(sc, 0.01, 0.01)


@pytest.mark.parametrize("n", [-1, -2, -3, -4])
def test_damper_with_a_negative_exponent(n):
    """m dv/dt = -c v^n: v^(1-n) = v0^(1-n) - (1-n) c t / m, standstill at 1 s, where the part stays. The same for a disc, in rad."""
    p = 1 - n; v0 = 0.5; c = v0**p / p; sc = Scene(); sc.parts = [part("m", m=1.0, initial_velocity=[v0, 0, 0]), part("d", com=(0, 1, 0), I=1.0, initial_angular_velocity=[0, 0, -v0])]; sc.joints = [hinge(pt=(0, 1, 0))]
    sc.forces = [ForceDef("s", "spring", dict(a=GROUND, b="m", point_a=[-1, 0, 0], point_b=[0, 0, 0], k=0.0, c=c, c_exp=float(n))), ForceDef("t", "torsion", dict(a=GROUND, b="d", point=[0, 1, 0], axis=[0, 0, 1], k=0.0, c=c, c_exp=float(n)))]
    r = run(sc, 1.2, 0.02); v = v0 * np.clip(1 - r.t, 0, None)**(1 / p); far = r.t < 0.97
    for q in (r.v[:, r.body("m"), 0], -r.w[:, r.body("d"), 2]): assert np.allclose(q[far], v[far], atol=2e-5) and np.abs(q[r.t > 1.05]).max() < 1e-6
    assert any("standstill" in x and "s, t" in x for x in r.notes); assert not run(sc, 0.5, 0.02).notes


@pytest.mark.parametrize("rigid", [False, True])
def test_damper_with_exponent_minus_one_takes_constant_power(rigid):
    """F v = c: the kinetic energy falls evenly. Too stiff a damper is refused with rigid contact."""
    sc = Scene(); sc.parts = [part("m", m=1.0, initial_velocity=[1, 0, 0])]; f = dict(a=GROUND, b="m", point_a=[-1, 0, 0], point_b=[0, 0, 0], k=0.0, c=1e-3, c_exp=-1.0); sc.forces = [ForceDef("s", "spring", f)]
    r = run(sc, 0.2, 0.01, rigid); assert np.allclose(r.v[:, r.body("m"), 0], np.sqrt(1 - 2e-3 * r.t), atol=1e-8); f.update(c=1.0)
    if rigid:
        with pytest.raises(ValueError, match="too stiff near standstill"): NativeEngine().run(sc, 0.2, 0.01)


# ---------------------------------------------------------------- action and reaction
def test_action_reaction_force_acts_along_the_line_and_keeps_momentum():
    sc = Scene(); sc.parts = [part("a", m=1.0), part("b", m=3.0, com=(0.3, 0.4, 0))]
    sc.forces = [ForceDef("f", "applied", dict(part="b", point=[0.3, 0.4, 0.02], direction=[0, 0, 1], magnitude=10.0, reaction="a", reaction_point=[0, 0, 0.02]))]
    r = run(sc, 0.2, 0.01); i, j = r.body("a"), r.body("b"); assert np.allclose(r.a[0, j], np.array([6, 8, 0]) / 3) and np.allclose(r.a[0, i], [-6, -8, 0])       # positive pushes apart
    m = np.array([1.0, 3.0]); assert np.allclose(m[0] * r.v[:, i] + m[1] * r.v[:, j], 0, atol=1e-10)
    L = sum(k * np.cross(r.r[:, b], r.v[:, b]) + 0.01 * r.w[:, b] for k, b in zip(m, (i, j))); assert np.allclose(L, 0, atol=1e-9)
    assert sorted(x["part"] for x in r.loads) == ["a", "b"]


def test_action_reaction_torque_and_direction_fixed_to_another_part():
    """Torque about an axis fixed to part a, which a motor tilts: the direction must follow a, not the world and not b."""
    sc = Scene(); sc.parts = [part("a"), part("b", com=(0.5, 0, 0))]; sc.joints = [hinge("a", ax=(1, 0, 0), motor=MotorDef("constant", {"speed": math.pi})), JointDef("s", "spherical", GROUND, "b", [0.5, 0, 0])]
    p = dict(part="b", point=[0.5, 0, 0], direction=[0, 0, 1], magnitude=0.2, torque=True, frame="part", frame_part="a", reaction="a", reaction_point=[0, 0, 0]); sc.forces = [ForceDef("t", "applied", p)]
    r = run(sc, 0.5, 0.01); d = np.array([0 * r.t, -np.sin(math.pi * r.t), np.cos(math.pi * r.t)]).T; assert np.allclose(r.alpha[:, r.body("b")], 0.2 / 0.01 * d, atol=1e-6)
    assert np.allclose(r.joint_moment[:, 0], 0.2 * d, atol=1e-7)                                          # the hinge holds a against the reaction -0.2 d


def test_force_errors():
    sc = Scene(); sc.parts = [part("a"), part("b", com=(1, 0, 0))]; p = dict(part="a", point=[0, 0, 0], direction=[1, 0, 0], magnitude=1.0, reaction="b", reaction_point=[0, 0, 0]); sc.forces = [ForceDef("f", "applied", p)]
    with pytest.raises(ValueError, match="no direction"): NativeEngine().run(sc, 0.01, 0.01)
    p.update(reaction="a", reaction_point=[1, 0, 0])
    with pytest.raises(ValueError, match="same part"): NativeEngine().run(sc, 0.01, 0.01)


# ---------------------------------------------------------------- joint limits
def test_slide_falls_onto_its_stop_and_rests():
    """Free fall of 20 mm: impulse m v at sqrt(2 h/g), then the stop carries the weight as part of the joint load."""
    sc = Scene(); sc.parts = [part("s")]; sc.joints = [JointDef("j", "prismatic", GROUND, "s", [0, 0, 0], [0, 1, 0], limits={"slide": [-0.02, None], "e": 0.0})]; sc.forces = [grav(0, -g0, 0)]
    r = run(sc, 0.2, 0.01); v = math.sqrt(2 * g0 * 0.02); y = r.r[:, r.body("s"), 1]; assert y.min() > -0.02 - 3e-7 and np.allclose(y[8:], -0.02, atol=3e-7)
    assert len(r.impacts) == 1; x = r.impacts[0]; assert x["t"] == pytest.approx(v / g0, rel=1e-4) and np.allclose(x["impulse"], [0, 2 * v, 0], rtol=1e-4) and x["stop"] == "j"
    assert np.allclose(r.stop_effort["j"]["slide"][8:], 2 * g0, rtol=1e-6) and np.allclose(r.joint_force[8:, 0], [0, 2 * g0, 0], atol=1e-5) and np.allclose(r.stop_effort["j"]["slide"][:5], 0)


def test_pendulum_bounces_between_angle_limits():
    """Rod let go level, stop 30 deg below: speed from energy, comes back with half of it; angle never beyond the stop."""
    m, L, e, lim = 1.5, 0.2, 0.5, math.radians(30); sc = Scene(); I = 0.004; sc.parts = [part("d", m=m, com=(L, 0, 0), I=I)]
    sc.joints = [hinge(limits={"turn": [-lim, 0.1], "e": e})]; sc.forces = [grav(0, -g0, 0)]; r = run(sc, 0.3, 0.002); J = I + m * L * L; w = math.sqrt(2 * m * g0 * L * math.sin(lim) / J)
    x = r.impacts[0]; assert np.allclose(x["moment"], [0, 0, J * w * (1 + e)], rtol=1e-3) and np.allclose(x["impulse"], 0)
    assert r.joint_motion["j"].min() > -lim - 1e-6; k = np.searchsorted(r.t, x["t"]) + 1
    assert r.w[k, r.body("d"), 2] == pytest.approx(e * w - m * g0 * L * math.cos(lim) / J * (r.t[k] - x["t"]), rel=1e-2)
    jo = x["joints"]["j"][1]; vy = -w * L; dv = (1 + e) * w * L; assert np.linalg.norm(jo) == pytest.approx(m * dv, rel=1e-3)                          # the pin takes the jerk of the rod


def test_cylindrical_joint_with_both_limits_and_friction_in_the_same_joint():
    sc = Scene(); sc.parts = [part("s")]; sc.joints = [JointDef("j", "cylindrical", GROUND, "s", [0, 0, 0], [0, 1, 0], limits={"slide": [-0.01, 0.01], "turn": [None, 0.2]}, friction=dict(mu=0.1, radius=0.01, length=0.05))]
    sc.forces = [grav(2.0, -g0, 0), ForceDef("t", "applied", dict(part="s", point=[0, 0, 0], direction=[0, 1, 0], magnitude=0.05, torque=True))]; r = run(sc, 0.6, 0.02)
    assert r.r[-1, r.body("s"), 1] == pytest.approx(-0.01, abs=3e-7) and r.joint_motion["j"][-1] == pytest.approx(0.2, abs=1e-5)
    assert r.joint_force[-1, 0, 1] == pytest.approx(2 * g0, rel=1e-6) and r.joint_moment[-1, 0, 1] == pytest.approx(-0.05, rel=1e-6)                   # stops plus friction


def test_limit_errors():
    def sc(lim, kind="revolute", **k): s = Scene(); s.parts = [part("d")]; s.joints = [JointDef("j", kind, GROUND, "d", [0, 0, 0], [0, 0, 1], limits=lim, **k)]; return s
    run_ = lambda s: NativeEngine().run(s, 0.5, 0.01)
    with pytest.raises(ValueError, match="outside the limits"): run_(sc({"turn": [0.1, 0.5]}))
    with pytest.raises(ValueError, match="no slide limit"): run_(sc({"slide": [0, 0.5]}))
    with pytest.raises(RuntimeError, match="motor drives joint 'j' beyond"): run_(sc({"turn": [0, 0.5]}, motor=MotorDef("constant", {"speed": 2.0})))
    with pytest.raises(ValueError, match="bushings"): run_(sc({"turn": [0, 0.5]}, bushing=dict(kt=1e6, ct=1e3, kr=1e3, cr=10)))


# ---------------------------------------------------------------- rigid groups
def pend(groups):
    A = np.array([[.01, .001, 0], [.001, .02, 0], [0, 0, .015]]); sc = Scene(); sc.parts = [part("a", 1.0, (0.1, 0, 0), A), part("b", 2.0, (0.3, 0.05, 0.02), 2 * A), part("c", 0.5, (0.45, 0, 0), 0.001)]
    sc.joints = [hinge("a"), JointDef("weld", "fixed", "a", "b", [0.2, 0, 0]), hinge("c", "b", "p", (0.4, 0, 0))]
    sc.forces = [grav(0, -g0, 0), ForceDef("f", "applied", dict(part="b", point=[0.35, 0, 0], direction=[0, 1, 0], magnitude=5.0, frame="body"))]
    if groups: sc.groups = [GroupDef("G", ["a", "b"])]
    return sc


@pytest.mark.parametrize("rigid", [False, True])
def test_group_moves_and_loads_like_welded_parts(rigid):
    r0, r1 = run(pend(False), 0.3, 0.01, rigid, 5e-3 if rigid else 1e-6), run(pend(True), 0.3, 0.01, rigid, 5e-3 if rigid else 1e-6); tol = 1e-3 if rigid else 1e-6         # rigid: the step error of that solver
    for n in "abc":
        for k in ("r", "v", "w", "q"): assert np.allclose(getattr(r0, k)[:, r0.body(n)], getattr(r1, k)[:, r1.body(n)], atol=tol), (n, k)
    if not rigid: assert np.allclose(r0.a[:, r0.body("b")], r1.a[:, r1.body("b")], atol=1e-5)
    for j in ("j", "p"):
        a, b = r0.joint_names.index(j), r1.joint_names.index(j); assert np.allclose(r0.joint_force[:, a], r1.joint_force[:, b], atol=20 * tol) and np.allclose(r0.joint_moment[:, a], r1.joint_moment[:, b], atol=20 * tol)
    assert "weld" not in r1.joint_names and any("weld" in n for n in r1.notes) and {l["part"] for l in r1.loads} >= {"G", "c"} and r1.dof == r0.dof


def test_group_with_a_fixed_part_is_fixed_and_errors():
    sc = pend(True); sc.parts[1].fixed = True; r = run(sc, 0.05, 0.01); assert np.allclose(r.r[-1, r.body("a")], [0.1, 0, 0])
    sc = pend(True); sc.groups.append(GroupDef("H", ["b"]))
    with pytest.raises(ValueError, match="in the rigid groups 'G' and 'H'"): NativeEngine().run(sc, 0.01, 0.01)
    sc = pend(True); sc.couplings = [CouplingDef("k", "ratio", "j", "weld", {"ratio": 1.0})]
    with pytest.raises(ValueError, match="inside a rigid group"): NativeEngine().run(sc, 0.01, 0.01)


@pytest.mark.parametrize("model", ["rigid", "elastic"])
def test_group_of_touching_blocks_rests_on_the_floor(model):
    sc = Scene(); f = trimesh.creation.box((1, 0.1, 1)); f.apply_translation([0, -0.05, 0]); TC.add_part(sc, "floor", f, 1000, fixed=True)
    for n, x in (("a", 0.0), ("b", 0.1)): b = trimesh.creation.box((.1, .1, .1)); b.apply_translation([x, 0.05, 0]); TC.add_part(sc, n, b, 1000)
    sc.groups = [GroupDef("G", ["a", "b"])]; c = dict(parts=["floor", "a", "b"], model=model); c.update({} if model == "rigid" else dict(k=1e8, exp=1.5, cmax=500.0, dmax=1e-5)); sc.forces = [grav(0, -g0, 0), ForceDef("c", "contact", c)]
    r = NativeEngine().run(sc, 0.3, 0.01); key = next(iter(r.contact_force)); a, b = key.split(" | "); assert {a, b} == {"floor", "G"}
    F = r.contact_force[key] * (1 if a == "G" else -1); assert np.allclose(F[-3:], [0, 2 * g0, 0], atol=2e-2) and np.allclose(r.r[-1, r.body("b")], [0.1, 0.05, 0], atol=5e-6 if model == "rigid" else 5e-5)


# ---------------------------------------------------------------- files
def test_study_file_and_loads_file(tmp_path):
    sc = pend(True); sc.joints[0].limits = {"turn": [-3.0, None], "e": 0.1}; s2 = Scene.from_json(sc.to_json()); assert s2.groups == sc.groups and s2.joints[0].limits == sc.joints[0].limits
    r = NativeEngine().run(sc, 0.02, 0.01); export_loads(tmp_path / "l.json", r, sc); d = json.load(open(tmp_path / "l.json")); w = d["written_by"]
    assert d["version"] == 1 and w["program"] == "motion-analysis" and len(w["commit"]) == 40 and w["commit_date"][:2] == "20" and w["modified"] in (True, False)
    g = next(p for p in d["parts"] if p["name"] == "G"); assert g["members"] == ["a", "b"] and g["max_unbalanced_force"] < 1e-6 and [p["name"] for p in d["parts"]] == ["G", "c"]


def test_averaged_hinge_loads_of_a_swinging_mechanism_match_the_smooth_solver():
    """A free hinge cannot carry a moment about its axis, and the last output step must be as good as the others."""
    a, b = run(pend(False), 0.3, 0.01), run(pend(False), 0.3, 0.01, True, 5e-3); assert np.abs(b.joint_moment[:, [0, 2], 2]).max() < 1e-12
    assert np.abs(a.joint_force[:, :3] - b.joint_force[:, :3]).max() < 0.05 and np.abs(a.joint_force).max() > 40
