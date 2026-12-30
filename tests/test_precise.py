"""Precise contact: distances against OpenCascade for many shapes and poses, motions against formulas."""
import math
import cadquery as cq
import numpy as np
import pytest
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from scipy.integrate import quad
from scipy.spatial.transform import Rotation
from motion import rigid
from motion.contact import CollisionShape
from motion.engine import NativeEngine
from motion.loads import balance
from motion.precise import Solid
from motion.scene import ForceDef, GroupDef, PartDef, Scene
from motion.step_import import PartGeom, _mass_props

W, g0 = cq.Workplane, 9.80665
def lens(): return W("XZ").moveTo(0, -4).spline([(6, -2.5), (11, 1), (8, 5), (0, 6)], tangents=[(1, 0), (-1, 0)], includeCurrent=True).close().revolve(360, (0, 0, 0), (0, 1, 0)).val()
SHAPES = dict(ball=lambda: W().sphere(10).val(), box=lambda: W().box(20, 14, 9).val(), cylinder=lambda: W().cylinder(18, 6).val(), cone=lambda: cq.Solid.makeCone(8, 0, 15), frustum=lambda: cq.Solid.makeCone(8, 3, 12),
              torus=lambda: cq.Solid.makeTorus(12, 4), rounded=lambda: W().box(20, 14, 9).edges().fillet(2.5).val(), spline=lens)


def cad(parts, precise=True, tol=.02, **contact):
    """Scene from OpenCascade shapes. parts: {name: (shape in mm, fixed)}."""
    sc = Scene(); sc.settings["precise"] = precise
    for n, (s, fixed) in parts.items():
        vol, com, I = _mass_props(s); g = PartGeom(n, None, None, None, [], vol, com, I, None, s); v, f = g.collision_mesh(tol); sc.parts.append(PartDef(n, 7850, fixed, 7850 * vol, com.tolist(), (7850 * I).tolist())); sc.collision[n] = dict(v=v - com, f=f, shapes=[s])
    sc.forces = [ForceDef("g", "gravity", {"g": [0, 0, -g0]}), ForceDef("c", "contact", {**dict(model="rigid", parts=list(parts), e=0.0, mu_s=.8, mu_d=.8), **contact})]; return sc


@pytest.fixture(scope="module")
def shapes():
    out = {}
    for n, f in SHAPES.items():
        s = f(); c = np.array(s.Center().toTuple()) * 1e-3; v, t = PartGeom(n, None, None, None, [], 0, c, None, None, s).collision_mesh(); out[n] = []
        for _ in range(2): x = CollisionShape(v - c, t, n); x.exact = Solid([s], c); out[n].append((x, c, s))
    return out


def moved(s, c, R, r):
    q = Rotation.from_matrix(R).as_rotvec(); a = np.linalg.norm(q); s = s.moved(cq.Location(cq.Vector(*(-c * 1e3)))).moved(cq.Location(cq.Vector(0, 0, 0), cq.Vector(*(q / a)), np.degrees(a))); return s.moved(cq.Location(cq.Vector(*(r * 1e3))))
def far(a, b): return BRepExtrema_DistShapeShape(a.wrapped, b.wrapped).Value() * 1e-3


@pytest.mark.parametrize("a", SHAPES)
def test_smallest_gap_equals_the_distance_of_the_cad_library(shapes, a):
    """Random poses a few micrometres apart. A smaller gap than the library's counts only if both ends of it lie on the parts (then the library missed it)."""
    rng = np.random.default_rng(5); n = 0
    for b in SHAPES:
        for _ in range(2):
            (A, ca, sa), (B, cb, sb) = shapes[a][0], shapes[b][1]; Ra, Rb = (Rotation.random(random_state=rng).as_matrix() for _ in range(2)); u = rng.normal(size=3); u /= np.linalg.norm(u); r = .1 * u; pa = moved(sa, ca, Ra, np.zeros(3)); want = rng.uniform(1e-6, 1.5e-5)
            for _ in range(80):
                d = far(pa, moved(sb, cb, Rb, r))
                if abs(d - want) < 1e-9: break
                r = r - u * (d - want) if d > 0 else r + 1e-5 * u
            if d <= 0: continue
            P = rigid.find_precise(A, np.zeros(3), Ra, B, r, Rb, 0, 1, {}, [0, 0]); assert P, (a, b); k = min(P, key=lambda p: p.gap); n += 1
            if abs(k.gap - d) > 2e-9:
                ends = [cq.Vertex.makeVertex(*((k.p + s * k.gap / 2 * k.n) * 1e3)) for s in (-1, 1)]; assert 0 < k.gap < d and far(ends[0], pa) < 1e-12 and far(ends[1], moved(sb, cb, Rb, r)) < 1e-12, (a, b, k.gap, d)
    assert n >= 14


def test_parts_with_poles_and_tips_have_a_closed_surface(shapes): assert {"ball", "cone", "rounded"} <= set(shapes)          # their triangles with two equal corners were taken for holes


@pytest.mark.parametrize("precise", [True, False])
def test_cylinder_rolls_down_a_slope(precise):
    """a = 2/3 g sin(10 deg), N = m g cos, friction m g sin / 3; triangles make a polygon that shakes the normal force."""
    th = math.radians(10); sc = cad(dict(floor=(W().box(400, 60, 20).translate((0, 0, -10)).val(), True), roll=(cq.Solid.makeCylinder(15, 40, cq.Vector(-100, -20, 15), cq.Vector(0, 1, 0)), False)), precise)
    sc.forces[0].params["g"] = [g0 * math.sin(th), 0, -g0 * math.cos(th)]; r = NativeEngine().run(sc, .3, .005); i = r.body("roll"); m = sc.part("roll").mass; F = r.contact_force["floor | roll"][2:-2] * -1; a = 2 / 3 * g0 * math.sin(th); x = r.r[:, i, 0] + .1
    N = np.abs(F[:, 2] / (m * g0 * math.cos(th)) - 1).max()
    if not precise: assert N > 1e-2; return                                                     # shows that the comparison can tell the two apart
    assert N < 1e-6 and np.allclose(F[:, 0], -m * g0 * math.sin(th) / 3, rtol=1e-5) and np.allclose(x, a * r.t**2 / 2, atol=2e-6) and np.abs(r.r[:, i, 2] - .015).max() < 1e-9 and not r.impacts and np.allclose(r.w[:, i, 1], r.v[:, i, 0] / .015, rtol=1e-4, atol=1e-6)


def test_ball_rolls_to_and_fro_in_a_trough():
    """Rolling without slip in a groove of radius R: 7/5 (R - r) th'' = -g sin th; period from the elliptic integral."""
    R, q, th0 = .06, .01, .5; s = W("XZ").rect(140, 70).extrude(30, both=True).translate((0, 0, -35)).cut(W("XZ").circle(60).extrude(40, both=True)).val(); c = (R - q) * np.array([math.sin(th0), 0, -math.cos(th0)])
    sc = cad(dict(trough=(s, True), ball=(W().sphere(10).translate(tuple(c * 1e3)).val(), False))); w0 = math.sqrt(5 * g0 / (7 * (R - q))); T = 4 / w0 * quad(lambda x: 1 / math.sqrt(1 - (math.sin(th0 / 2) * math.sin(x))**2), 0, math.pi / 2)[0]
    r = NativeEngine().run(sc, 1.1 * T, T / 100); p = r.r[:, r.body("ball")]; assert np.abs(np.hypot(p[:, 0], p[:, 2]) - (R - q)).max() < 1.01 * rigid.TOUCH and np.abs(p[:, 1]).max() < 1e-8                      # never leaves the groove, never enters it
    th = np.arctan2(p[:, 0], -p[:, 2]); k = [n for n in range(len(th) - 1) if th[n] * th[n + 1] < 0]; t = [r.t[n] - th[n] * (r.t[n + 1] - r.t[n]) / (th[n + 1] - th[n]) for n in k]; assert t[0] == pytest.approx(T / 4, rel=2e-3) and t[1] == pytest.approx(3 * T / 4, rel=2e-3)
    assert max(balance(r, sc)["ball"]) < 1e-6


def test_flat_parts_stand_still():
    """A standing cylinder keeps its area contact: no tipping, load m g."""
    sc = cad(dict(floor=(W().box(100, 100, 10).translate((0, 0, -5)).val(), True), can=(W().cylinder(30, 12).translate((0, 0, 15)).val(), False))); r = NativeEngine().run(sc, .2, .01); i = r.body("can"); assert np.abs(r.r[:, i] - r.r[0, i]).max() < 1e-9 and np.abs(r.w[:, i]).max() < 1e-8 and np.allclose(r.contact_force["floor | can"][:, 2], -sc.part("can").mass * g0, rtol=1e-8)


def test_groups_and_notes():
    two = dict(floor=(W().box(400, 100, 10).translate((0, 0, -5)).val(), True), a=(W().sphere(10).translate((0, 0, 10)).val(), False), b=(W().sphere(10).translate((40, 0, 10)).val(), False), c=(W().sphere(10).translate((20, 40, 10)).val(), False)); sc = cad(two); sc.groups = [GroupDef("trio", ["a", "b", "c"])]
    r = NativeEngine().run(sc, .1, .01); assert np.abs(r.r[:, r.body("a"), 2] - .01).max() < 1e-9 and np.allclose(r.contact_force["floor | trio"][:, 2], -sum(sc.part(n).mass for n in "abc") * g0, rtol=1e-7)
    sc = cad(two); del sc.collision["a"]["shapes"]; assert any("no CAD surfaces for a" in n for n in NativeEngine().run(sc, .02, .01).notes)
    assert Scene().settings["precise"] is True


# ---------------------------------------------------------------- elastic contact
LAW = dict(model="elastic", k=1e8, exp=1.5, cmax=200., dmax=1e-5, mu_s=.8, mu_d=.8)
def floor(x=100): return W().box(x, 100, 10).translate((0, 0, -5)).val(), True


@pytest.mark.parametrize("what", ["ball", "can"])
def test_elastic_part_sinks_in_by_the_contact_law(what):
    """At rest k g^1.5 = m g, where g is the depth of the true surfaces."""
    s = W().sphere(10).translate((0, 0, 10)).val() if what == "ball" else W().cylinder(30, 12).translate((0, 0, 15)).val(); sc = cad(dict(floor=floor(), p=(s, False)), **LAW); r = NativeEngine().run(sc, .1, .002); i = r.body("p"); z = sc.part("p").com[2]
    assert z - r.r[-1, i, 2] == pytest.approx((sc.part("p").mass * g0 / 1e8)**(2 / 3), rel=1e-7 if what == "ball" else 1e-3) and np.abs(r.w[:, i]).max() < 1e-9 and not r.notes


@pytest.mark.parametrize("precise", [True, False])
def test_elastic_cylinder_rolls_down_a_slope(precise):
    th = math.radians(10); sc = cad(dict(floor=floor(400), roll=(cq.Solid.makeCylinder(15, 40, cq.Vector(-100, -20, 15), cq.Vector(0, 1, 0)), False)), precise, **LAW); sc.forces[0].params["g"] = [g0 * math.sin(th), 0, -g0 * math.cos(th)]
    r = NativeEngine().run(sc, .3, .005); i = r.body("roll"); m = sc.part("roll").mass; F = -r.contact_force["floor | roll"][10:]; N = np.abs(F[:, 2] / (m * g0 * math.cos(th)) - 1).max()
    if not precise: assert N > .05; return
    assert N < 1e-5 and np.allclose(F[:, 0], -m * g0 * math.sin(th) / 3, rtol=1e-3) and r.r[-1, i, 0] + .1 == pytest.approx(g0 * math.sin(th) / 3 * r.t[-1]**2, rel=3e-4) and max(balance(r, sc)["roll"]) < 1e-6


@pytest.mark.parametrize("what", ["box", "can", "rounded"])
def test_elastic_part_falls_on_its_edge_and_comes_to_rest(what):
    """Dropped at 12 degrees: contact changes between edge, rim, rounding and face. In the end it lies flat and carries its weight."""
    s = dict(box=W().box(20, 14, 9), can=W().cylinder(9, 9), rounded=W().box(20, 14, 9).edges().fillet(2.5))[what].val().rotate(cq.Vector(0, 0, 0), cq.Vector(1, .4, 0), 12).translate(cq.Vector(0, 0, 9)); sc = cad(dict(floor=floor(), p=(s, False)), **{**LAW, "cmax": 500., "mu_s": .3, "mu_d": .2})
    r = NativeEngine().run(sc, .25, .005); i = r.body("p"); g = (sc.part("p").mass * g0 / 1e8)**(2 / 3); assert .0045 - r.r[-1, i, 2] == pytest.approx(g, rel=.02) and np.abs(r.v[-1, i]).max() < 1e-6 and np.abs(r.w[-1, i]).max() < 1e-4 and max(balance(r, sc)["p"]) < 1e-5


def test_balls_without_any_load_in_the_output_give_no_false_alarm():
    """Glancing blow of two equal balls without friction or damping: the struck one leaves along the line of centres and the energy stays."""
    sc = cad(dict(a=(W().sphere(10).val(), False), b=(W().sphere(10).translate((21, 1, 0)).val(), False)), **{**LAW, "mu_s": 0., "mu_d": 0., "cmax": 0.}); sc.forces[0].params["g"] = [0, 0, 0]; sc.parts[0].initial_velocity = [1, 0, 0]
    r = NativeEngine().run(sc, .01, .0005); u, v = r.v[-1, r.body("a")], r.v[-1, r.body("b")]; assert not r.notes and v[0] == pytest.approx(1 - .05**2, abs=1e-3) and v[1] == pytest.approx(.05, abs=1e-3) and u @ u + v @ v == pytest.approx(1, abs=1e-4)
