"""One check for every feature: the exported loads file alone must explain the motion of every part at every output step, first and last included.
In part axes: sum of forces + gravity = m a; sum of moments about the centre of mass = I alpha + w x I w. A new feature gets a line in CASES."""
import copy, json, math
import numpy as np
import pytest
import trimesh
from motion.engine import NativeEngine
from motion.loads import export_loads
from motion.scene import CouplingDef, EventDef, ForceDef, GROUND, GroupDef, JointDef, MotorDef, PartDef, Scene
import test_contact as TC

G = ForceDef("gravity", "gravity", {"g": [1.0, -9.0, 2.0]}); I0 = np.array([[.012, .002, -.001], [.002, .02, .003], [-.001, .003, .017]])
def part(n, com, m=1.5, **k): return PartDef(n, 1000, False, m, list(com), (I0 * m).tolist(), **k)
def J(n, kind, a, b, pt, ax=(0, 0, 1), **k): return JointDef(n, kind, a, b, list(pt), list(ax), **k)
def F(n, kind, **p): return ForceDef(n, kind, p)
def spin(w): return MotorDef("constant", {"speed": w})
def box(sc, n, at, size=(.1, .1, .1), **k): b = trimesh.creation.box(size); b.apply_translation(at); TC.add_part(sc, n, b, 1000, **k)


def arm(**k):
    """Two links in space, hinge axes not parallel, so that all three moment equations matter."""
    sc = Scene(); sc.parts = [part("a", (.1, .02, .03)), part("b", (.3, 0, .05), 0.7)]
    sc.joints = [J("j1", "revolute", GROUND, "a", (0, 0, 0), (0, 0, 1)), J("j2", "revolute", "a", "b", (.2, 0, 0), (0, 1, 0))]; sc.forces = [copy.deepcopy(G)]
    for n, v in k.items(): setattr(sc, n, getattr(sc, n) + v)
    return sc


def one(kind, **k):
    sc = arm(); sc.joints[1] = J("j2", kind, "a", "b", (.2, 0, 0), k.pop("ax", (0, 1, 0)), **k); return sc


def plus(f): sc = arm(); sc.forces.append(f); return sc
def with_motor(m): sc = arm(); sc.joints[0].motor = m; return sc
def with_(n, **k): sc = arm(); [setattr(sc.joints[n], a, v) for a, v in k.items()]; return sc
def free(sc, v=(.3, .1, 0), w=(2, 9, 1)): sc.parts[0].initial_velocity, sc.parts[0].initial_angular_velocity = list(v), list(w); return sc


def coupled(kind, **p):
    sc = Scene(); sc.parts = [part("a", (.02, 0, .01)), part("b", (.22, .01, 0), 0.7)]; second = J("k2", "prismatic", GROUND, "b", (.05, .05, 0), (1, 0, 0)) if kind == "rack" else J("k2", "revolute", GROUND, "b", (.2, 0, 0))
    sc.joints = [J("k1", "revolute", GROUND, "a", (0, 0, 0)), second]; sc.couplings = [CouplingDef("c", kind, "k1", "k2", p)]; sc.forces = [copy.deepcopy(G)]; return sc


def drop(model, two=False):
    sc = Scene(); box(sc, "floor", (0, -.05, 0), (1, .1, 1), fixed=True); box(sc, "x", (0, .052, 0)); box(sc, "y", (.03, .1545, .01)); sc.parts[1].initial_velocity = [.4, 0, .1]; sc.parts[2].initial_angular_velocity = [0, 3, 0]
    p = dict(model=model, mu_s=.3, mu_d=.2); p.update(dict(group_a=["floor", "y"], group_b=["x"]) if two else dict(parts=["floor", "x", "y"])); p.update(dict(e=.3) if model == "rigid" else dict(k=1e8, exp=1.5, cmax=500., dmax=1e-5)); sc.forces = [F("g", "gravity", g=[0, -9.81, 0]), F("c", "contact", **p)]; return sc


def on_path(m=None, **k):
    t = np.linspace(0, 2 * math.pi, 61)[:-1]; sc = arm(); sc.joints[1] = J("j2", "path", "a", "b", (.3, 0, .05), motor=m, path=dict(points=np.array([.2 + .1 * np.cos(t), .06 * np.sin(t), .05 + .02 * np.sin(2 * t)]).T.tolist(), closed=True, **k)); return sc


ROT = dict(part="b", point=[.35, .01, 0], direction=[.6, 0, .8], magnitude=dict(kind="harmonic", amplitude=4.0, freq_hz=3.0))
def ring(R, c, z=0.0): t = np.linspace(0, 2 * math.pi, 91)[:-1]; return np.array([c[0] + R * np.cos(t), c[1] + R * np.sin(t), 0 * t + z]).T.tolist()


def curves():
    """Cam on a swinging arm drives a roller on a slide of the same arm; the curves lie in different planes."""
    y = math.sqrt(.07**2 - .01**2); sc = Scene(); sc.parts = [part("a", (.1, .02, .03)), part("cam", (.2, 0, 0), .8), part("f", (.2, y, .02), .4)]; sc.forces = [copy.deepcopy(G)]
    sc.joints = [J("j1", "revolute", GROUND, "a", (0, 0, 0), (1, 0, .2)), J("m", "revolute", "a", "cam", (.2, 0, 0), motor=MotorDef("constant", dict(speed=9.0))), J("s", "prismatic", "a", "f", (.2, y, .02), (0, 1, 0)),
                 J("k", "curve", "cam", "f", (0, 0, 0), path=dict(points=ring(.05, (.21, 0)), closed=True), path2=dict(points=ring(.02, (.2, y), .02), closed=True))]; return sc


def disc(model):
    """Spinning disc dropped on a line of a moving slide."""
    sc = Scene(); sc.parts = [part("s", (0, -.05, 0)), part("d", (0, .0502, .01), .8)]; sc.forces = [copy.deepcopy(G)]; sc.parts[1].initial_angular_velocity = [0, 0, 6.0]; sc.joints = [J("x", "prismatic", GROUND, "s", (0, 0, 0), (1, 0, 0)), J("p", "planar", GROUND, "d", (0, .05, 0))]
    p = dict(model=model, mu_s=.3, mu_d=.2, curves=[dict(part="s", pieces=[[[-.4, 0, 0], [.4, 0, 0]]], closed=False), dict(part="d", pieces=[ring(.05, (0, .0502), .01)], closed=True)]); p.update(dict(e=.2) if model == "rigid" else dict(k=1e8, exp=1.5, cmax=300., dmax=1e-5)); sc.forces.append(F("c", "contact", **p)); return sc


def servo():
    """Motor on the second joint: its acceleration ramps up, then jumps to another value between two output steps."""
    sc = with_(1, motor=MotorDef("constant", dict(speed=1.0))); acc = lambda n, at, v, T: EventDef(n, dict(kind="time", at=at), dict(on="motor", target=sc.joints[1].name, op="accelerate", value=v, duration=T, profile="Cubic"))
    sc.events = [acc("u", .05, 40., .06), acc("d", .1537, -25., 0.0)]; return sc


def precise(sink=0.0, **k):
    """sink (mm): starts at this depth; elastic contact carries the weight from the first moment only at its depth of rest, (m g / k)^(2/3) = 4.4828 um here."""
    import cadquery as cq
    from test_precise import cad
    sc = cad(dict(floor=(cq.Workplane().box(300, 80, 20).translate((0, 0, -10)).val(), True), roll=(cq.Workplane().cylinder(30, 12).edges(">Z").fillet(3).val().rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 90).moved(cq.Location(cq.Vector(0, 0, 12 - sink))), False)), **{**dict(mu_s=.3, mu_d=.2), **k})
    sc.forces[0].params["g"] = [2.0, 0, -9.0]; return sc


CASES = {
    "hinges": arm, "free body spinning": lambda: free(Scene(parts=[part("a", (0, 0, 0))], forces=[G])),
    **{k: (lambda k=k: one(k)) for k in ("prismatic", "cylindrical", "spherical", "fixed", "planar", "inplane", "inline", "parallel")},
    "universal": lambda: one("universal", ax=(1, 0, 0), axis2=[1, .3, 0]), "screw": lambda: one("screw", lead=.02), "angle": lambda: one("angle", ax=(1, 0, 0), axis2=[1, 1, 0]), "distance": lambda: one("distance", point2=[.3, .1, .05]),
    "path": on_path, "path with motor": lambda: on_path(spin(.8)), "path followed": lambda: on_path(spin(.8), follow=True, up=[0, 0, 1]), "perpendicular": lambda: one("perpendicular", ax=(1, 0, 0), axis2=[0, 1, 0]),
    "motor": lambda: with_motor(spin(7.0)), "oscillating motor": lambda: with_motor(MotorDef("oscillating", dict(amplitude=.5, freq_hz=2.0))),
    "gear": lambda: coupled("gear", z1=20, z2=40, pressure_angle=.35), "internal gear": lambda: coupled("gear", z1=20, z2=60, internal=True, pressure_angle=.35), "rack": lambda: coupled("rack", radius=.05, pressure_angle=.35),
    "ratio": lambda: coupled("ratio", ratio=-2.0), "cam": lambda: (lambda s: (setattr(s.joints[0], "motor", spin(6.0)), s)[1])(coupled("cam", lift=.4, rise=1.5, dwell=.5, fall=1.5)),
    "spring": lambda: arm(forces=[F("s", "spring", a=GROUND, b="b", point_a=[.3, .2, 0], point_b=[.35, 0, .05], k=300., c=2., k_exp=2.)]), "torsional spring": lambda: arm(forces=[F("s", "torsion", a="a", b="b", point=[.2, 0, 0], axis=[0, 1, 0], k=3., c=.02, free_angle=.5)]),
    "force": lambda: arm(forces=[F("f", "applied", **ROT)]), "force on the part": lambda: arm(forces=[F("f", "applied", frame="body", **ROT)]), "torque from another part": lambda: arm(forces=[F("f", "applied", torque=True, frame="part", frame_part="a", reaction="a", **ROT)]),
    "action-reaction": lambda: arm(forces=[F("f", "applied", reaction="a", reaction_point=[.05, .1, 0], **ROT)]),
    "joint friction": lambda: with_(1, friction=dict(mu=.1, radius=.01, length=.05, thrust_radius=.012)), "joint limits": lambda: with_(1, limits={"turn": [-.1, .15], "e": .4}),
    "force from results": lambda: arm(forces=[F("f", "applied", part="b", point=[.5, 0, .05], direction=[0, 1, 0], magnitude=dict(kind="expression", text="-0.02*{b.vy} - 0.05*{j2.angle} + STEP(t,0,0,0.1,2)"))]),
    "universal joint friction": lambda: one("universal", ax=(1, 0, 0), axis2=[1, .3, 0], friction=dict(mu=.1, radius=.008, length=.04)),
    "bushing per direction": lambda: with_(1, bushing=dict(kt=[1e5, 2e5, 4e4], ct=[50., 80., 100.], kr=[300., 200., 0.], cr=[.5, .4, .1], ft=[3., 0, -2.], fr=[.1, .2, 0])), "bushing": lambda: with_(1, bushing=dict(kt=1e5, ct=100., kr=300., cr=.5)), "redundant joints": lambda: arm(joints=[J("j3", "revolute", GROUND, "a", (0, 0, .1), (0, 0, 1))]),
    "rigid group": lambda: arm(parts=[part("c", (.4, .1, 0))], groups=[GroupDef("Q", ["b", "c"])]), "event": lambda: arm(forces=[F("f", "applied", **ROT)], events=[EventDef("e", dict(kind="time", at=.103), dict(on="force", target="f", op="off")), EventDef("d", dict(kind="time", at=.15), dict(on="joint", target="j2", op="off"))]),
    "acceleration servo": servo,
    "distance that changes": lambda: one("distance", point2=[.3, .1, .05], motor=MotorDef("oscillating", dict(amplitude=.03, freq_hz=3.0))), "angle that changes": lambda: one("angle", ax=(1, 0, 0), axis2=[1, 1, 0], motor=MotorDef("distance", dict(displacement=.4, start=0.0, duration=.15))),
    "motor follows a result": lambda: with_(1, motor=MotorDef("expression", dict(text="2*DTOR*{j1.angle}", quantity="displacement"))),
    "damper with a negative exponent": lambda: arm(forces=[F("s", "spring", a=GROUND, b="b", point_a=[.3, .2, 0], point_b=[.35, 0, .05], k=300., c=2e-5, c_exp=-1.)]),
    "force from an acceleration": lambda: plus(F("fa", "applied", part="a", point=[.2, 0, 0], direction=[0, 1, 0], magnitude=dict(kind="expression", text="-0.0005*{a.ay} + 0.2*{j1.force}"))),
    "touching curves": curves, "curve contact, rigid": lambda: disc("rigid"), "curve contact, elastic": lambda: disc("elastic"),
    "precise contact": precise, "precise contact, elastic": lambda: precise(sink=.0044828, model="elastic", k=1e8, exp=1.5, cmax=500., dmax=1e-5), "rigid contact": lambda: drop("rigid"), "elastic contact": lambda: drop("elastic"), "contact groups": lambda: drop("rigid", True),
}
NOT_RIGID = {"precise contact, elastic", "motor follows a result", "curve contact, elastic", "bushing", "bushing per direction", "elastic contact"}; ALREADY = {"precise contact", "curve contact, rigid", "rigid contact", "contact groups", "joint limits"}


def check_file(path, tol):
    d = json.load(open(path)); worst = {}
    for p in d["parts"]:
        if p["fixed"]: continue
        a, al, w, g = (np.array(p[k]) for k in ("acceleration", "angular_acceleration", "angular_velocity", "gravity")); m, I, c = p["mass"], np.array(p["inertia"]), np.array(p["centre_of_mass"])
        f = m * (g - a); t = -al @ I - np.cross(w, w @ I); big = np.linalg.norm(m * g, axis=1) + np.linalg.norm(m * a, axis=1); size = math.sqrt(np.trace(I) / m)
        for l in p["loads"]:
            x = np.array(l["force"]); on = np.array(l["active"])[:, None]; f = f + x; q = np.array(l["moment"]) + np.cross(np.where(on, np.array(l["point"]) - c, 0), x); t = t + q; big = big + np.linalg.norm(x, axis=1) + np.linalg.norm(q, axis=1) / size
        k = int(np.argmax(np.linalg.norm(f, axis=1) + np.linalg.norm(t, axis=1) / size)); e = (np.linalg.norm(f[k]) + np.linalg.norm(t[k]) / size) / big[k]
        assert e < tol, (p["name"], "output step", k, "of", len(f), "relative rest", e, f[k], t[k]); worst[p["name"]] = e
    assert worst; return d


@pytest.mark.parametrize("mode", ["own solver", "rigid contact solver"])
@pytest.mark.parametrize("name", CASES)
def test_loads_explain_the_motion(name, mode, tmp_path):
    sc = CASES[name]()
    if mode == "rigid contact solver":
        if name in NOT_RIGID or name in ALREADY: pytest.skip("covered by the other mode")
        for k in (0, 1): box(sc, f"far{k}", (50 + k, 50, 50), fixed=k == 0)
        sc.joints.append(J("hold", "fixed", "far0", "far1", (50, 50, 50))); sc.forces.append(F("c", "contact", model="rigid", parts=["far0", "far1"]))
    r = NativeEngine().run(sc, 0.2, 0.01); assert len(r.t) == 21; export_loads(tmp_path / "l.json", r, sc); check_file(tmp_path / "l.json", 1e-6); assert not [n for n in r.notes if "check failed" in n]
    s = r.solved                                                                    # the results in the plots must tell the same as the file
    for l in r.loads:
        if l["source"] in r.joint_names and next((j.b for j in s.joints if j.name == l["source"]), None) == l["part"]: assert np.allclose(l["force"], r.joint_force[:, r.joint_names.index(l["source"])], atol=1e-6 * (1 + np.abs(l["force"]).max()))
    for p in s.parts:                                                               # and the accelerations must add up to the speeds
        i = r.body(p.name); a, v = r.a[:, i], r.v[:, i]
        if p.fixed or r.impacts or name in ("event", "elastic contact", "curve contact, elastic", "joint friction"): continue
        assert np.allclose(v[-1] - v[0], np.trapezoid(a, r.t, axis=0), atol=0.02 * (np.abs(v).max() + .01)), p.name


def test_the_check_notices_a_wrong_load():
    from motion.loads import unbalanced
    sc = arm(); r = NativeEngine().run(sc, .05, .01); assert not unbalanced(r, sc)
    l = r.loads[0]["force"]; l[-1] *= 1.01; assert "Do not use" in unbalanced(r, sc)[0]
