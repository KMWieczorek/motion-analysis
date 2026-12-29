import math, time, sys
import numpy as np
import pychrono as c
sys.path.insert(0, __import__('os').path.dirname(__file__))
import joints as J
V = J.V
r_, l_, th0, om = 0.1, 0.3, 0.5, 20.0
x_of = lambda th: r_*math.cos(th) + math.sqrt(l_**2 - (r_*math.sin(th))**2)


def build(solver, stepper, h, redundant=True):
    s = c.ChSystemNSC(); s.SetGravitationalAcceleration(V(0, 0, 0))
    s.SetSolverType(solver); s.SetTimestepperType(stepper)
    if solver in (c.ChSolver.Type_PSOR, c.ChSolver.Type_BARZILAIBORWEIN, c.ChSolver.Type_APGD):
        s.GetSolver().AsIterative().SetMaxIterations(500) if hasattr(s.GetSolver(), 'AsIterative') else None
    x0 = x_of(th0); B = np.array([r_*math.cos(th0), r_*math.sin(th0), 0]); psi0 = math.atan2(-r_*math.sin(th0), x0 - B[0])
    gnd = J.body(s, 1, (1, 1, 1), (0, 0, 0), fixed=True)
    crank = J.body(s, 1.0, (1e-3, 2e-3, 2e-3), tuple(B/2), J.qz(th0))
    rod = J.body(s, 2.0, (1e-3, 5e-3, 5e-3), tuple((B+np.array([x0, 0, 0]))/2), J.qz(psi0))
    pist = J.body(s, 3.0, (1e-3, 1e-3, 1e-3), (x0, 0, 0))
    mot = c.ChLinkMotorRotationSpeed(); mot.Initialize(crank, gnd, c.ChFramed(V(0, 0, 0), c.QUNIT)); mot.SetSpeedFunction(c.ChFunctionConst(om)); s.AddLink(mot)
    j1 = c.ChLinkLockRevolute(); j1.Initialize(crank, rod, c.ChFramed(V(*B), c.QUNIT)); s.AddLink(j1)
    if redundant:
        j2 = c.ChLinkLockRevolute(); j2.Initialize(rod, pist, c.ChFramed(V(x0, 0, 0), c.QUNIT)); s.AddLink(j2)
        j3 = c.ChLinkLockPrismatic(); j3.Initialize(gnd, pist, c.ChFramed(V(x0, 0, 0), c.Q_ROTATE_Z_TO_X)); s.AddLink(j3)
    else:      # fewer constraints: piston as point-in-plane style: use a planar-friendly pair
        j2 = c.ChLinkLockRevolute(); j2.Initialize(rod, pist, c.ChFramed(V(x0, 0, 0), c.QUNIT)); s.AddLink(j2)
        j3 = c.ChLinkLockPointPlane() if hasattr(c, 'ChLinkLockPointPlane') else c.ChLinkLockPrismatic(); j3.Initialize(gnd, pist, c.ChFramed(V(x0, 0, 0), c.Q_ROTATE_Z_TO_X)); s.AddLink(j3)
    return s, pist, mot


def run(name, solver, stepper, h, T=0.4, **kw):
    try:
        s, pist, mot = build(solver, stepper, h, **kw)
        t0 = time.time(); err = 0.0; tq = []
        for k in range(int(round(T/h))):
            s.DoStepDynamics(h)
            th = th0 + om*s.GetChTime(); err = max(err, abs(pist.GetPos().x - x_of(th)))
            if not math.isfinite(err): break
        print(f"{name:55s} h={h:g} max|x err|={err:.3e} m  wall={time.time()-t0:.2f}s torque_end={mot.GetMotorTorque():.4f}", flush=True)
    except Exception as e:
        print(f"{name:55s} EXC {e!r}", flush=True)


S, T = c.ChSolver, c.ChTimestepper
for h in (2e-4, 1e-3):
    run("SPARSE_QR + HHT", S.Type_SPARSE_QR, T.Type_HHT, h)
    run("SPARSE_QR + EULER_IMPLICIT_LINEARIZED", S.Type_SPARSE_QR, T.Type_EULER_IMPLICIT_LINEARIZED, h)
    run("SPARSE_LU + EULER_IMPLICIT_LINEARIZED", S.Type_SPARSE_LU, T.Type_EULER_IMPLICIT_LINEARIZED, h)
    run("PSOR + EULER_IMPLICIT_LINEARIZED", S.Type_PSOR, T.Type_EULER_IMPLICIT_LINEARIZED, h)
    run("BARZILAIBORWEIN + EULER_IMPLICIT_LINEARIZED", S.Type_BARZILAIBORWEIN, T.Type_EULER_IMPLICIT_LINEARIZED, h)
    run("APGD + EULER_IMPLICIT_LINEARIZED", S.Type_APGD, T.Type_EULER_IMPLICIT_LINEARIZED, h)
