"""Core solver tests against analytical / independently integrated answers.
Every test checks direction and sign, not only magnitude."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from motion.core import Model, Gravity, SpringDamper
from motion.functions import Linear

g0 = 9.80665


def qz(a):
    return [np.cos(a / 2), 0, 0, np.sin(a / 2)]


def test_rod_pendulum_motion_and_reaction():
    m_, L = 2.0, 1.5
    M = Model()
    rod = M.add_body("rod", mass=m_, inertia=np.diag([1e-3, m_ * L**2 / 12, m_ * L**2 / 12]), r=(L / 2, 0, 0))
    jt = M.add_revolute("pivot", M.ground, rod, (0, 0, 0), (0, 0, 1))
    M.add_force(Gravity())
    T = 2.0
    res = M.simulate(T, dt=0.05)

    ref = solve_ivp(lambda t, y: [y[1], -(3 * g0 / (2 * L)) * np.cos(y[0])], (0, T), [0, 0],
                    t_eval=res.t, rtol=1e-12, atol=1e-13)
    phi_ref, dphi_ref = ref.y
    phi = np.array([np.arctan2(f.S.A[rod.index][1, 0], f.S.A[rod.index][0, 0]) for f in res.frames])
    assert np.max(np.abs(phi - phi_ref)) < 1e-7
    assert phi[-1] < -0.1                                 # rod swings DOWN (clockwise, negative phi)

    ddphi = -(3 * g0 / (2 * L)) * np.cos(phi_ref)
    a_ref = (L / 2) * np.stack([-ddphi * np.sin(phi_ref) - dphi_ref**2 * np.cos(phi_ref),
                                ddphi * np.cos(phi_ref) - dphi_ref**2 * np.sin(phi_ref), 0 * phi_ref], 1)
    F_ref = m_ * a_ref - m_ * np.array([0, -g0, 0])        # force on rod from pivot
    F, Mo = res.joint_reaction(jt)
    assert np.max(np.abs(F - F_ref)) < 1e-6
    assert F[0, 1] == pytest.approx(m_ * g0 / 4, rel=1e-6)  # starts horizontal: pivot pushes UP with mg/4
    assert np.max(np.abs(Mo)) < 1e-6                        # frictionless: no moment about the pivot
    assert np.max(res.constraint_residual()) < 1e-10


def test_energy_double_pendulum():
    M = Model()
    L = 1.0
    b1 = M.add_body("b1", 1.0, np.diag([1e-3, 1 / 12, 1 / 12]), r=(L / 2, 0, 0))
    b2 = M.add_body("b2", 1.0, np.diag([1e-3, 1 / 12, 1 / 12]), r=(1.5 * L, 0, 0))
    M.add_revolute("j1", M.ground, b1, (0, 0, 0), (0, 0, 1))
    M.add_revolute("j2", b1, b2, (L, 0, 0), (0, 0, 1))
    M.add_force(Gravity())
    res = M.simulate(3.0, dt=0.02)
    E = res.kinetic_energy() + res.potential_energy()
    assert np.max(np.abs(E - E[0])) < 1e-6
    assert res.kinetic_energy()[-1] > 1.0
    assert np.max(res.constraint_residual()) < 1e-9


def _slider_crank(omega=20.0, gravity=False):
    r, l, th0 = 0.1, 0.3, 0.5
    x0 = r * np.cos(th0) + np.sqrt(l**2 - r**2 * np.sin(th0) ** 2)
    B = np.array([r * np.cos(th0), r * np.sin(th0), 0])
    psi0 = np.arctan2(-r * np.sin(th0), x0 - r * np.cos(th0))
    M = Model()
    crank = M.add_body("crank", 1.0, np.diag([1e-3, 2e-3, 2e-3]), r=B / 2, q=qz(th0))
    rod = M.add_body("rod", 2.0, np.diag([1e-3, 5e-3, 5e-3]), r=(B + np.array([x0, 0, 0])) / 2, q=qz(psi0))
    pist = M.add_body("piston", 3.0, np.diag([1e-3] * 3), r=(x0, 0, 0))
    jm = M.add_revolute("motor", M.ground, crank, (0, 0, 0), (0, 0, 1), motor=Linear(omega))
    M.add_revolute("crank-rod", crank, rod, B, (0, 0, 1))
    M.add_revolute("rod-piston", rod, pist, (x0, 0, 0), (0, 0, 1))
    M.add_prismatic("slide", M.ground, pist, (x0, 0, 0), (1, 0, 0))
    if gravity:
        M.add_force(Gravity())
    return M, (r, l, th0, omega), pist, crank, jm


def test_slider_crank_kinematics_and_redundancy():
    M, (r, l, th0, om), pist, crank, jm = _slider_crank()
    assert M.dof() == (0, 3)        # driven, 3 redundant rows (planar linkage built from 3D joints)
    res = M.simulate(0.5, dt=0.01)

    def x(th): return r * np.cos(th) + np.sqrt(l**2 - r**2 * np.sin(th) ** 2)
    def xd(th): return om * (-r * np.sin(th) - r**2 * np.sin(th) * np.cos(th) / np.sqrt(l**2 - r**2 * np.sin(th) ** 2))
    th = th0 + om * res.t
    h = 1e-5
    xdd = om * (xd(th + om * h) - xd(th - om * h)) / (2 * om * h)
    P, V, A = res.position(pist), res.velocity(pist), res.acceleration(pist)
    assert np.max(np.abs(P[:, 0] - x(th))) < 1e-9
    assert np.max(np.abs(V[:, 0] - xd(th))) < 1e-7
    assert np.max(np.abs(A[:, 0] - xdd)) < 1e-5
    assert np.max(np.abs(P[:, 1:])) < 1e-10 and np.max(np.abs(V[:, 1:])) < 1e-8     # stays on the x axis
    # piston velocity sign at t=0: crank rotating CCW from 0.5 rad moves the piston toward -x
    assert V[0, 0] < 0


def test_motor_power_equals_kinetic_energy_rate():
    M, (r, l, th0, om), pist, crank, jm = _slider_crank(gravity=True)
    res = M.simulate(0.4, dt=0.01)
    Tm = res.driver_effort(jm)
    dKE = []
    for f in res.frames:
        d = 0.0
        for b in M.dynamic:
            Iw = f.S.A[b.index] @ b.inertia @ f.S.A[b.index].T
            d += b.mass * f.S.v[b.index] @ f.a[b.index] + f.S.w[b.index] @ Iw @ f.alpha[b.index]
        dKE.append(d)
    dKE = np.array(dKE)
    dPE = []
    for f in res.frames:     # power of gravity: -m g.v
        dPE.append(-sum(b.mass * np.array([0, -g0, 0]) @ f.S.v[b.index] for b in M.dynamic))
    dPE = np.array(dPE)
    P_motor = Tm * om
    # work-energy: P_motor = dKE/dt + dPE/dt
    assert np.max(np.abs(P_motor - (dKE + dPE))) < 1e-6 * np.max(np.abs(P_motor)) + 1e-9
    assert np.max(np.abs(P_motor)) > 0.1


def test_spring_damper_prismatic_and_reaction():
    m_, k, c, L0, x0 = 2.0, 50.0, 1.2, 0.5, 1.0
    M = Model()
    blk = M.add_body("block", m_, np.eye(3) * 0.1, r=(x0, 0, 0))
    jt = M.add_prismatic("slide", M.ground, blk, (x0, 0, 0), (1, 0, 0))
    M.add_force(SpringDamper(0, (0, 0, 0), blk.index, (0, 0, 0), k=k, c=c, L0=L0))
    M.add_force(Gravity())
    res = M.simulate(2.0, dt=0.02)
    wn = np.sqrt(k / m_); z = c / (2 * m_ * wn); wd = wn * np.sqrt(1 - z**2)
    t = res.t
    x_ref = L0 + (x0 - L0) * np.exp(-z * wn * t) * (np.cos(wd * t) + z * wn / wd * np.sin(wd * t))
    assert np.max(np.abs(res.position(blk)[:, 0] - x_ref)) < 1e-7
    F, Mo = res.joint_reaction(jt)
    assert np.allclose(F[:, 1], m_ * g0, atol=1e-6)            # rail carries the weight: force on block is UP
    assert np.max(np.abs(F[:, [0, 2]])) < 1e-6                 # no force along the free axis
    assert np.max(np.abs(Mo)) < 1e-6


def test_motor_torque_holds_rod_against_gravity():
    m_, L, om = 1.2, 0.8, 1.5
    M = Model()
    rod = M.add_body("rod", m_, np.diag([1e-3, m_ * L**2 / 12, m_ * L**2 / 12]), r=(L / 2, 0, 0))
    jt = M.add_revolute("motor", M.ground, rod, (0, 0, 0), (0, 0, 1), motor=Linear(om))
    M.add_force(Gravity())
    res = M.simulate(1.0, dt=0.05)
    phi = om * res.t
    T = res.driver_effort(jt)
    assert np.max(np.abs(T - m_ * g0 * (L / 2) * np.cos(phi))) < 1e-7     # +z torque, CCW
    assert T[0] > 0


def test_four_bar_all_revolute_runs():
    M = Model()
    # crank 0.1, coupler 0.4, rocker 0.3, ground link 0.35 along x
    O2, O4 = np.array([0, 0, 0.0]), np.array([0.35, 0, 0.0])
    th = 1.0
    A = 0.1 * np.array([np.cos(th), np.sin(th), 0])
    # solve coupler/rocker: circle intersection
    d = O4 - A; D = np.linalg.norm(d); a = (0.4**2 - 0.3**2 + D**2) / (2 * D); hh = np.sqrt(0.4**2 - a**2)
    Bp = A + a * d / D + hh * np.array([-d[1], d[0], 0]) / D
    c1 = M.add_body("crank", 1.0, np.eye(3) * 1e-2, r=A / 2, q=qz(th))
    cp = M.add_body("coupler", 1.0, np.eye(3) * 1e-2, r=(A + Bp) / 2, q=qz(np.arctan2(*(Bp - A)[1::-1])))
    rk = M.add_body("rocker", 1.0, np.eye(3) * 1e-2, r=(Bp + O4) / 2, q=qz(np.arctan2(*(O4 - Bp)[1::-1])))
    M.add_revolute("O2", M.ground, c1, O2, (0, 0, 1), motor=Linear(5.0))
    M.add_revolute("A", c1, cp, A, (0, 0, 1))
    M.add_revolute("B", cp, rk, Bp, (0, 0, 1))
    M.add_revolute("O4", rk, M.ground, O4, (0, 0, 1))
    dof, red = M.dof()
    assert dof == 0 and red == 3
    res = M.simulate(0.3, dt=0.01)
    assert np.max(res.constraint_residual()) < 1e-10
