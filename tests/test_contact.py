"""Penalty contact: restitution limit, Coulomb friction on an incline, and a NON-convex part (bowl)."""
import math
import numpy as np
import trimesh
import pytest

from motion.scene import Scene, PartDef, ForceDef
from motion.engine import NativeEngine

g0 = 9.80665
DATA = __import__("os").path.join(__import__("os").path.dirname(__file__), "data")


def add_part(sc, name, mesh_world, density, fixed=False):
    """mesh_world: trimesh in world coordinates at t0."""
    m = mesh_world
    mass = density * m.volume; com = m.center_mass
    I = m.moment_inertia * density / m.density if m.density else m.moment_inertia * density
    sc.parts.append(PartDef(name, density, fixed, mass, com.tolist(), I.tolist()))
    sc.collision[name] = {"v": m.vertices - com, "f": m.faces}
    return sc.parts[-1]


def contact(sc, parts, **kw):
    p = dict(parts=parts, k=2e6, exp=1.5, cmax=0.0, dmax=1e-4, mu_s=0.3, mu_d=0.3, v_s=1e-4, v_d=1e-2); p.update(kw)
    sc.forces.append(ForceDef("contact", "contact", p))


def run(sc, T, dt=0.002):
    return NativeEngine().run(sc, T, dt)


def ball_scene(cmax, h0=0.3, R=0.05):
    sc = Scene()
    ground = trimesh.creation.box((2, 0.2, 2)); ground.apply_translation((0, -0.1, 0))
    ball = trimesh.creation.icosphere(subdivisions=2, radius=R); ball.apply_translation((0, h0 + R, 0))
    add_part(sc, "floor", ground, 1000, fixed=True); add_part(sc, "ball", ball, 500)
    sc.forces.append(ForceDef("gravity", "gravity", {"g": [0, -g0, 0]}))
    contact(sc, ["floor", "ball"], cmax=cmax)
    return sc


def sc_mass(res, rho, R): return rho * trimesh.creation.icosphere(subdivisions=2, radius=R).volume


def test_elastic_ball_returns_to_drop_height_and_damping_reduces_it():
    R, h0 = 0.05, 0.3
    res = run(ball_scene(0.0), 0.9, 0.002)
    y = res.r[:, res.body('ball'), 1] - R                     # lowest point of the ball
    i_imp = int(np.argmax(y < 0.002))
    assert abs(res.t[i_imp] - math.sqrt(2 * h0 / g0)) < 0.01                   # free fall time
    apex = y[i_imp + 5:i_imp + 120].max()
    assert apex == pytest.approx(h0, rel=0.05)                                 # conservative contact: energy returns
    assert np.min(y) > -0.01                                                    # penetration stays small
    # force on the ball is upward during contact (sign) and the contact result is recorded
    fc = res.contact_force["floor | ball"]
    W = sc_mass(res, 500, R) * g0
    assert np.min(fc[:, 1]) < -2 * W and np.max(fc[:, 1]) <= 1e-9               # floor is pushed DOWN, never pulled up
    res2 = run(ball_scene(60.0), 0.9, 0.002)
    y2 = res2.r[:, res2.body('ball'), 1] - R
    apex2 = y2[i_imp + 5:i_imp + 120].max()
    assert 0.02 < apex2 < 0.8 * apex                                           # damping lowers the rebound


@pytest.mark.parametrize("mu", [0.3, 0.7])
def test_block_on_incline_friction(mu):
    th = math.radians(30)
    R = trimesh.transformations.rotation_matrix(th, (0, 0, 1))
    sc = Scene()
    ground = trimesh.creation.box((6, 0.2, 2)); ground.apply_transform(R)
    blk = trimesh.creation.box((0.2, 0.1, 0.2))
    n = np.array([-math.sin(th), math.cos(th), 0]); tan_up = np.array([math.cos(th), math.sin(th), 0])
    blk.apply_transform(R); blk.apply_translation(n * (0.1 + 0.05 - 1e-4) + tan_up * 1.0)
    add_part(sc, "floor", ground, 1000, fixed=True); add_part(sc, "block", blk, 500)
    sc.forces.append(ForceDef("gravity", "gravity", {"g": [0, -g0, 0]}))
    contact(sc, ["floor", "block"], mu_s=mu, mu_d=mu, k=5e6, cmax=300.0, dmax=1e-4, v_s=1e-4, v_d=1e-3)
    res = run(sc, 1.5, 0.005)
    down = -tan_up
    ib = res.body('block'); s = (res.r[:, ib] - res.r[0, ib]) @ down
    if math.tan(th) > mu:
        sel = res.t > 0.5
        a = np.polyfit(res.t[sel], np.gradient(s, res.t)[sel], 1)[0]
        assert a == pytest.approx(g0 * (math.sin(th) - mu * math.cos(th)), rel=0.04)
        assert s[-1] > 0.5                                                      # slides DOWN the slope (sign)
    else:
        assert abs(s[-1]) < 0.003                                               # sticks (creep < 3 mm in 1.5 s)


def test_ball_falls_into_nonconvex_bowl():
    """The ball must fall INTO the hollow. A convex-hull model of the bowl would stop it at the rim."""
    bowl = trimesh.Trimesh(np.load(f"{DATA}/bowl_mesh_v.npy"), np.load(f"{DATA}/bowl_mesh_f.npy"))   # axis z, bottom z = -0.10
    R = 0.02
    sc = Scene()
    ball = trimesh.creation.icosphere(subdivisions=2, radius=R); ball.apply_translation((0.01, 0.0, 0.03))    # above the rim, off-centre
    add_part(sc, "bowl", bowl, 1000, fixed=True); add_part(sc, "ball", ball, 800)
    sc.forces.append(ForceDef("gravity", "gravity", {"g": [0, 0, -g0]}))
    contact(sc, ["bowl", "ball"], k=3e6, cmax=200.0, dmax=1e-4, mu_s=0.3, mu_d=0.25, v_s=1e-4, v_d=1e-2)
    res = run(sc, 0.5, 0.005)
    ib = res.body('ball'); z = res.r[:, ib, 2]; rad = np.hypot(res.r[:, ib, 0], res.r[:, ib, 1])
    late = res.t > 0.2                                                          # landed; it keeps rolling to and fro (no rolling resistance)
    assert np.max(rad) < 0.0101 and np.max(z[late]) < -0.068                    # stays in the hollow, about 70 mm below the rim (z = 0)
    assert np.min(z[late]) == pytest.approx(-0.09 + R, abs=0.0005)              # lowest point: ball touching the inner bottom (z = -0.09)
    E = res.ke + res.pe
    assert np.max(E - E[0]) < 1e-3 * abs(res.pe[0] - res.pe[-1])                # contact never creates energy
    W = res.contact_force["bowl | ball"]
    assert np.max(W[:, 2]) <= 1e-9 and np.min(W[:, 2]) < 0                      # the ball only pushes the bowl down
