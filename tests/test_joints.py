"""Universal, planar and primitive joints, gears, rack, screw, cam and bushings against closed-form answers (value and sign)."""
import math
import numpy as np
import pytest
from motion.core import AppliedForce, Gravity, Model
from motion.functions import CamRise, CamTable, Constant, Linear

g0 = 9.80665
Z = (0, 0, 1)


def spin(res, b): return np.array([f.S.w[b.index] for f in res.frames])
def acc(res, b): return np.array([f.a[b.index] for f in res.frames])
def turn(res, k): return np.array([f.S.aux[k] for f in res.frames])
def Iz(z, t=1e-3): return np.diag([t, t, z])


def test_universal_joint_speed_ripple():
    be = math.radians(30); a = np.array([0, 0, 1.0]); b = np.array([math.sin(be), 0, math.cos(be)])
    M = Model(); s1 = M.add_body("s1", 1, np.eye(3) * 1e-3, r=-0.1 * a); s2 = M.add_body("s2", 1, np.eye(3) * 1e-3, r=0.1 * b)
    M.add_revolute("in", M.ground, s1, -0.1 * a, a, motor=Linear(10.0)); M.add_universal("u", s1, s2, (0, 0, 0), a, b)
    out = M.add_revolute("out", M.ground, s2, 0.1 * b, b); c = M.rot_coord(out)
    res = M.simulate(1.0, 0.01); th = 10 * res.t
    ref = np.unwrap(np.arctan2(math.cos(be) * np.sin(th), np.cos(th)))
    assert np.max(np.abs(turn(res, c.k) - ref)) < 1e-7                                 # tan(out) = cos(beta) tan(in)
    w = spin(res, s2) @ b
    assert w.max() == pytest.approx(10 / math.cos(be), rel=2e-3) and w.min() == pytest.approx(10 * math.cos(be), rel=2e-3)


@pytest.mark.parametrize("internal", [False, True])
def test_gear_pair_acceleration_tooth_force_and_pivot_loads(internal):
    z1, z2, C, T, pa = 20, 60, 0.08, 0.5, math.radians(20)
    r1 = C * z1 / (z2 - z1 if internal else z1 + z2); r2 = 3 * r1; I1, I2 = 2e-4, 5e-3
    M = Model(); g1 = M.add_body("g1", 1, Iz(I1)); g2 = M.add_body("g2", 3, Iz(I2), r=(C, 0, 0))
    p1 = M.add_revolute("p1", M.ground, g1, (0, 0, 0), Z); p2 = M.add_revolute("p2", M.ground, g2, (C, 0, 0), (0, 0, -1))   # opposite axis on purpose
    gj = M.add_gear("mesh", p1, p2, z1, z2, internal, pa); M.add_force(AppliedForce(g1.index, Z, Constant(T), torque=True))
    assert M.dof() == (1, 0)
    res = M.simulate(0.5, 0.05)
    s = 1 if internal else -1; a1 = T / (I1 + I2 / 9)
    assert np.allclose(spin(res, g1)[:, 2], a1 * res.t, rtol=1e-6); assert np.allclose(spin(res, g2)[:, 2], s * a1 / 3 * res.t, rtol=1e-6)
    Ft = I2 * a1 / 3 / r2                                                              # tangential force that turns gear 2
    P = -r1 if internal else r1; assert gj.s_i[0] == pytest.approx(P)
    # gear 1 turns +z: its tooth at (P, 0) moves along +-y and pushes gear 2 that way; the separating force pushes gear 2 off gear 1
    d = np.sign(P); F = np.array([d * Ft * math.tan(pa), d * Ft, 0])
    assert np.allclose(res.joint_reaction(gj)[0], F, rtol=1e-6, atol=1e-6)
    assert np.allclose(res.joint_reaction(p2)[0], -F, rtol=1e-6, atol=1e-6) and np.allclose(res.joint_reaction(p1)[0], F, rtol=1e-6, atol=1e-6)


def test_gear_flank_changes_with_load_direction_but_teeth_always_separate():
    for T in (0.5, -0.5):
        M = Model(); g1 = M.add_body("g1", 1, Iz(1e-4)); g2 = M.add_body("g2", 1, Iz(1e-3), r=(0.1, 0, 0))
        p1 = M.add_revolute("p1", M.ground, g1, (0, 0, 0), Z); p2 = M.add_revolute("p2", M.ground, g2, (0.1, 0, 0), Z)
        gj = M.add_gear("m", p1, p2, 1, 1); M.add_force(AppliedForce(g1.index, Z, Constant(T), torque=True))
        F = M.simulate(0.05, 0.05).joint_reaction(gj)[0][0]
        assert F[0] > 0 and np.sign(F[1]) == np.sign(T) and F[0] == pytest.approx(abs(F[1]) * math.tan(math.radians(20)))


def test_planetary_gear_and_many_turns_between_output_steps():
    zs, zp, zr, C, wc = 24, 12, 48, 0.036, 40.0                                        # output step 0.4 s = several turns
    M = Model(); sun = M.add_body("sun", 1, Iz(1e-4)); car = M.add_body("carrier", 1, Iz(1e-4)); pl = M.add_body("planet", 0.1, Iz(1e-5), r=(C, 0, 0))
    ring = M.add_body("ring", 1, Iz(1e-3))
    js = M.add_revolute("js", M.ground, sun, (0, 0, 0), Z, motor=Linear(0.0)); M.add_revolute("jc", M.ground, car, (0, 0, 0), Z, motor=Linear(wc))
    jp = M.add_revolute("jp", car, pl, (C, 0, 0), Z); jr = M.add_revolute("jr", M.ground, ring, (0, 0, 0), Z)
    M.add_gear("sp", js, jp, zs, zp); M.add_gear("pr", jp, jr, zp, zr, internal=True)
    assert M.dof() == (0, 0)
    res = M.simulate(2.0, 0.4)
    assert np.allclose(spin(res, pl)[:, 2], wc * (1 + zs / zp), rtol=1e-8) and np.allclose(spin(res, ring)[:, 2], wc * (1 + zs / zr), rtol=1e-8)
    assert res.constraint_residual().max() < 1e-9


@pytest.mark.parametrize("side", [1, -1])
def test_rack_and_pinion(side):
    r, w = 0.03, 5.0
    M = Model(); p = M.add_body("pinion", 1, Iz(1e-4)); k = M.add_body("rack", 2, np.eye(3) * 1e-3, r=(0, side * 0.05, 0))
    jp = M.add_revolute("jp", M.ground, p, (0, 0, 0), Z, motor=Linear(w)); jr = M.add_prismatic("jr", M.ground, k, (0, side * 0.05, 0), (1, 0, 0))
    rk = M.add_rack("rk", jp, jr, r); M.add_force(AppliedForce(k.index, (1, 0, 0), Constant(-50.0)))
    res = M.simulate(3.0, 0.5)                                                         # more than 2 turns
    x = res.position(k)[:, 0]
    assert np.allclose(x, -side * r * w * res.t, atol=1e-9)                            # top of a +z pinion moves to -x
    F = res.joint_reaction(rk)[0]
    assert np.allclose(F, [50, side * 50 * math.tan(math.radians(20)), 0], atol=1e-6)  # balances the load, pushes the rack away
    assert np.allclose(res.driver_effort(jp), -side * 50 * r, atol=1e-6)


def test_screw_lifts_a_weight():
    lead, m = 0.005, 4.0
    M = Model(); b = M.add_body("nut", m, np.eye(3) * 1e-3)
    j = M.add_screw("s", M.ground, b, (0, 0, 0), Z, lead, motor=Linear(20.0)); M.add_force(Gravity((0, 0, -g0)))
    res = M.simulate(2.0, 0.5)
    assert np.allclose(res.position(b)[:, 2], lead / (2 * math.pi) * 20 * res.t, atol=1e-10)      # right-hand thread: +turn, +travel
    assert np.allclose(res.driver_effort(j), m * g0 * lead / (2 * math.pi), rtol=1e-8)
    assert np.allclose(res.joint_reaction(j)[0], [0, 0, m * g0], atol=1e-8)


def test_ratio_coupling_between_two_slides():
    M = Model(); a = M.add_body("a", 2); b = M.add_body("b", 3, r=(0, 1, 0))
    ja = M.add_prismatic("ja", M.ground, a, (0, 0, 0), (1, 0, 0)); jb = M.add_prismatic("jb", M.ground, b, (0, 1, 0), (0, 1, 0))
    c = M.add_coupler("c", ja, jb, Linear(-0.5)); M.add_force(AppliedForce(a.index, (1, 0, 0), Constant(10.0)))
    res = M.simulate(1.0, 0.25); aa = 10 / (2 + 3 * 0.25)
    assert np.allclose(acc(res, a)[:, 0], aa) and np.allclose(acc(res, b)[:, 1], -aa / 2) and np.allclose(res.coupling_effort(c), -1.5 * aa)


@pytest.mark.parametrize("cam", ["rise", "table"])
def test_cam_follower_lift_and_force(cam):
    w, m, L = 10.0, 0.5, 0.012
    f = CamRise(L, math.radians(90), math.radians(60), math.radians(120), start=math.radians(30)) if cam == "rise" else \
        CamTable(np.arange(0, 360, 10), L / 2 * (1 - np.cos(np.radians(np.arange(0, 360, 10)))))
    M = Model(); c = M.add_body("cam", 1, Iz(1e-4)); fo = M.add_body("follower", m, r=(0, 0.1, 0))
    jc = M.add_revolute("jc", M.ground, c, (0, 0, 0), Z, motor=Linear(w)); jf = M.add_prismatic("jf", M.ground, fo, (0, 0.1, 0), (0, 1, 0))
    k = M.add_coupler("cam", jc, jf, f); M.add_force(Gravity())
    res = M.simulate(1.0, 0.01); x = (w * res.t)
    if cam == "rise":
        u = (x - math.radians(30)) % (2 * math.pi); up = u < math.radians(90); s = u / math.radians(90)
        lift = np.where(up, L * (10 * s**3 - 15 * s**4 + 6 * s**5), np.nan); a = np.where(up, L * (60 * s - 180 * s**2 + 120 * s**3) * (w / math.radians(90)) ** 2, np.nan)
    else: lift = L / 2 * (1 - np.cos(x)); a = L / 2 * np.cos(x) * w * w; up = np.ones(len(x), bool)
    y = res.position(fo)[:, 1] - 0.1
    assert np.max(np.abs(y - lift)[up]) < 1e-6 and 0.0119 < y.max() < 0.0121
    assert np.max(np.abs(res.coupling_effort(k) - m * (g0 + a))[up]) < 2e-2 * m * g0
    P = res.driver_effort(jc) * w; E = res.coupling_effort(k) * res.velocity(fo)[:, 1]
    assert np.allclose(P, E, atol=1e-8)                                                # motor power goes into the follower


def test_primitives_freedoms_and_planar_reaction():
    rows = dict(planar=3, inplane=1, inline=2, parallel=2, perpendicular=1)
    for kind, n in rows.items():
        M = Model(); b = M.add_body("b", 2, r=(0.1, 0, 0)); M.add_primitive("j", kind, M.ground, b, (0, 0, 0), Z, (1, 0, 0))
        assert M.dof() == (6 - n, 0), kind
    M = Model(); b = M.add_body("b", 2, np.eye(3) * 0.01, r=(0.1, 0, 0), v=(1, 0.5, 0), w=(0, 0, 3))
    j = M.add_primitive("j", "planar", M.ground, b, (0, 0, 0), Z); M.add_force(Gravity((0, 0, -g0)))
    res = M.simulate(1.0, 0.1)
    assert np.allclose(res.position(b)[-1], [1.1, 0.5, 0], atol=1e-9) and np.allclose(spin(res, b)[:, 2], 3)
    assert np.allclose(res.joint_reaction(j)[0], [0, 0, 2 * g0], atol=1e-9)


@pytest.mark.parametrize("flex", [False, True])
def test_door_on_two_hinges(flex):
    """Two hinges in line are redundant: rigid joints give one hinge no axial load; bushings share it equally."""
    m, d, e = 20.0, 1.6, 0.4
    M = Model(); b = M.add_body("door", m, np.eye(3), r=(e, 0, 0))
    if flex: M.flex = dict(kt=1e7, ct=2e4, kr=0.01, cr=0.01)
    js = [M.add_revolute(n, M.ground, b, (0, 0, z), Z) for n, z in (("top", d / 2), ("bottom", -d / 2))]
    M.add_force(Gravity((0, 0, -g0)))
    res = M.simulate_stiff(0.4, 0.1) if flex else M.simulate(0.2, 0.1)
    W = m * g0; top, bot = (res.joint_reaction(j)[0][-1] for j in js)
    if flex:
        assert M.dof()[1] == 0
        assert np.allclose(top, [-W * e / d, 0, W / 2], atol=2e-3 * W) and np.allclose(bot, [W * e / d, 0, W / 2], atol=2e-3 * W)
    else:
        assert M.dof()[1] == 5 and bot[2] == 0 and top[2] == pytest.approx(W)
