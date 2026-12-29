"""Project Chrono reference runs of the same joint problems as tests/test_core.py. Writes chrono_ref/out/joints.json."""
import json, math, os, sys, time
import numpy as np
import pychrono as c

g0 = 9.80665
OUT = os.path.join(os.path.dirname(__file__), "out")
V = lambda x, y, z: c.ChVector3d(x, y, z)
vec = lambda v: np.array([v.x, v.y, v.z])


def new_system(h):
    s = c.ChSystemNSC(); s.SetGravitationalAcceleration(V(0, -g0, 0))
    s.SetSolverType(c.ChSolver.Type_SPARSE_QR)
    s.SetTimestepperType(c.ChTimestepper.Type_HHT)
    ts = c.CastToChTimestepperHHT(s.GetTimestepper()); ts.SetStepControl(False); ts.SetAlpha(-0.0); ts.SetMaxIters(50); ts.SetAbsTolerances(1e-10)
    return s


def body(s, m, I, pos, rot=c.QUNIT, fixed=False):
    b = c.ChBody(); b.SetMass(m); b.SetInertiaXX(V(*I)); b.SetPos(V(*pos)); b.SetRot(rot); b.SetFixed(fixed); s.AddBody(b); return b


def qz(a): return c.QuatFromAngleZ(a)


def world_wrench(link, b2):
    w = link.GetReaction2()
    f, t = vec(w.force), vec(w.torque)
    R = np.array(c.ChMatrix33d(b2.GetRot()).GetMatr()) if False else None
    q = b2.GetRot()
    # reaction is expressed in the link's frame 2; marker 2 frame is fixed in body 2 => rotate with the body
    return f, t, q


def rotate(q, v):
    return vec(q.Rotate(V(*v)))


def slider_crank(h=2e-4, T=0.4, dt=0.01, omega=20.0):
    r_, l_, th0 = 0.1, 0.3, 0.5
    x0 = r_ * math.cos(th0) + math.sqrt(l_**2 - (r_ * math.sin(th0)) ** 2)
    B = np.array([r_ * math.cos(th0), r_ * math.sin(th0), 0]); psi0 = math.atan2(-r_ * math.sin(th0), x0 - B[0])
    s = new_system(h); s.SetGravitationalAcceleration(V(0, 0, 0))
    gnd = body(s, 1, (1, 1, 1), (0, 0, 0), fixed=True)
    crank = body(s, 1.0, (1e-3, 2e-3, 2e-3), tuple(B / 2), qz(th0))
    rod = body(s, 2.0, (1e-3, 5e-3, 5e-3), tuple((B + np.array([x0, 0, 0])) / 2), qz(psi0))
    pist = body(s, 3.0, (1e-3, 1e-3, 1e-3), (x0, 0, 0))
    mot = c.ChLinkMotorRotationSpeed(); mot.Initialize(crank, gnd, c.ChFramed(V(0, 0, 0), c.QUNIT)); mot.SetSpeedFunction(c.ChFunctionConst(omega)); s.AddLink(mot)
    j1 = c.ChLinkLockRevolute(); j1.Initialize(crank, rod, c.ChFramed(V(*B), c.QUNIT)); s.AddLink(j1)
    j2 = c.ChLinkLockRevolute(); j2.Initialize(rod, pist, c.ChFramed(V(x0, 0, 0), c.QUNIT)); s.AddLink(j2)
    j3 = c.ChLinkLockPrismatic(); j3.Initialize(gnd, pist, c.ChFramed(V(x0, 0, 0), c.Q_ROTATE_Z_TO_X)); s.AddLink(j3)
    rows = []; t0 = time.time(); n = int(round(dt / h))
    for k in range(int(round(T / dt)) + 1):
        if k == 0: s.DoStepDynamics(1e-7)
        rows.append(dict(t=s.GetChTime(), x=pist.GetPos().x, y=pist.GetPos().y, z=pist.GetPos().z, vx=pist.GetPosDt().x, ax=pist.GetPosDt2().x,
                         torque=mot.GetMotorTorque(), j3_loc=vec(j3.GetReaction2().force).tolist(), j3_tq=vec(j3.GetReaction2().torque).tolist()))
        for _ in range(n): s.DoStepDynamics(h)
    return dict(rows=rows, wall=time.time() - t0)


def pendulum(h=1e-4, T=2.0, dt=0.05):
    m_, L = 2.0, 1.5
    s = new_system(h)
    gnd = body(s, 1, (1, 1, 1), (0, 0, 0), fixed=True)
    rod = body(s, m_, (1e-3, m_ * L**2 / 12, m_ * L**2 / 12), (L / 2, 0, 0))
    j = c.ChLinkLockRevolute(); j.Initialize(gnd, rod, c.ChFramed(V(0, 0, 0), c.QUNIT)); s.AddLink(j)
    rows = []
    t0 = time.time()
    n = int(round(dt / h))
    for k in range(int(round(T / dt)) + 1):
        if k == 0: s.DoStepDynamics(1e-7)             # reactions exist only after a step
        w = j.GetReaction2()
        f_loc = vec(w.force); q = rod.GetRot()
        R = rod.GetRotMat() if hasattr(rod, "GetRotMat") else None
        f_abs = rotate(q, f_loc)
        rows.append(dict(t=s.GetChTime(), phi=math.atan2(rotate(q, (1, 0, 0))[1], rotate(q, (1, 0, 0))[0]), F_loc=f_loc.tolist(), F_abs=f_abs.tolist(),
                         T_loc=vec(w.torque).tolist(), pos=vec(rod.GetPos()).tolist()))
        for _ in range(n): s.DoStepDynamics(h)
    return dict(rows=rows, wall=time.time() - t0)


if __name__ == "__main__":
    out = {"pendulum": pendulum()}
    try:
        out["slider_crank"] = slider_crank()
    except Exception as e:
        out["slider_crank"] = {"error": repr(e)}
    json.dump(out, open(os.path.join(OUT, "joints.json"), "w"))
    r = out["pendulum"]["rows"]
    print("slider_crank", {k: v for k, v in out["slider_crank"].items() if k != "rows"})
    if "rows" in out["slider_crank"]: print(out["slider_crank"]["rows"][0], out["slider_crank"]["rows"][-1])
    print("pendulum wall", out["pendulum"]["wall"], "phi_end", r[-1]["phi"], "F_abs0", r[0]["F_abs"], "F_loc0", r[0]["F_loc"])
