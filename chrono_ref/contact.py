"""Project Chrono contact / friction checks against closed-form answers."""
import math, time, sys, os
import numpy as np
import pychrono as c
sys.path.insert(0, os.path.dirname(__file__))
import joints as J
V = J.V; g0 = 9.80665
S, T = c.ChSolver, c.ChTimestepper


def system(kind, solver, stepper, h):
    s = c.ChSystemNSC() if kind == "NSC" else c.ChSystemSMC()
    s.SetCollisionSystemType(c.ChCollisionSystem.Type_BULLET)
    s.SetGravitationalAcceleration(V(0, -g0, 0)); s.SetSolverType(solver); s.SetTimestepperType(stepper)
    return s


def mat_nsc(mu, e=0.0):
    m = c.ChContactMaterialNSC(); m.SetFriction(mu); m.SetRestitution(e); return m


def incline(mu, kind="NSC", solver=S.Type_PSOR, stepper=T.Type_EULER_IMPLICIT_LINEARIZED, h=1e-3, T_end=2.0, theta=math.radians(30), iters=300):
    s = system(kind, solver, stepper, h)
    if kind == "NSC":
        try: s.GetSolver().AsIterative().SetMaxIterations(iters)
        except Exception: pass
    mat = mat_nsc(mu) if kind == "NSC" else None
    if kind == "SMC":
        mat = c.ChContactMaterialSMC(); mat.SetFriction(mu); mat.SetYoungModulus(2e7); mat.SetRestitution(0.0)
    q = c.QuatFromAngleZ(theta)
    gnd = c.ChBodyEasyBox(6.0, 0.2, 2.0, 1000, False, True, mat); gnd.SetFixed(True); gnd.SetRot(q); gnd.SetPos(V(0, 0, 0)); s.AddBody(gnd)
    n = np.array([-math.sin(theta), math.cos(theta), 0]); t_down = -np.array([math.cos(theta), math.sin(theta), 0])
    blk = c.ChBodyEasyBox(0.2, 0.1, 0.2, 500, False, True, mat); blk.SetRot(q)
    p0 = n * (0.1 + 0.05 + 1e-4) + np.array([math.cos(theta), math.sin(theta), 0]) * 1.5
    blk.SetPos(V(*p0)); s.AddBody(blk)
    t0 = time.time(); log = []
    for k in range(int(round(T_end / h))):
        s.DoStepDynamics(h)
        if k % int(round(0.01 / h)) == 0:
            v = np.array([blk.GetPosDt().x, blk.GetPosDt().y, blk.GetPosDt().z]); p = np.array([blk.GetPos().x, blk.GetPos().y, blk.GetPos().z])
            log.append((s.GetChTime(), v @ t_down, (p - p0) @ t_down, (p - p0) @ n))
    return np.array(log), time.time() - t0


def ball(e, kind="NSC", solver=S.Type_PSOR, stepper=T.Type_EULER_IMPLICIT_LINEARIZED, h=1e-3, T_end=1.2):
    s = system(kind, solver, stepper, h)
    if kind == "NSC": mat = mat_nsc(0.2, e); s.SetMinBounceSpeed(0.05) if hasattr(s, "SetMinBounceSpeed") else None
    else:
        mat = c.ChContactMaterialSMC(); mat.SetFriction(0.2); mat.SetRestitution(e); mat.SetYoungModulus(1e7)
    gnd = c.ChBodyEasyBox(4, 0.2, 4, 1000, False, True, mat); gnd.SetFixed(True); gnd.SetPos(V(0, -0.1, 0)); s.AddBody(gnd)
    R = 0.05; b = c.ChBodyEasySphere(R, 500, False, True, mat); b.SetPos(V(0, 1.0 + R, 0)); s.AddBody(b)
    hs, ys = [], []; t0 = time.time()
    for k in range(int(round(T_end / h))):
        s.DoStepDynamics(h); ys.append((s.GetChTime(), b.GetPos().y - R, b.GetPosDt().y))
    ys = np.array(ys)
    # first rebound apex: first local max after the first impact (y near 0)
    i_imp = int(np.argmax(ys[:, 1] < 0.002)); seg = ys[i_imp:, 1]
    apex = float(seg[: int(0.6 / h)].max()) if len(seg) else float("nan")
    return apex, ys[i_imp, 0], time.time() - t0


if __name__ == "__main__":
    th = math.radians(30)
    for mu in (0.3, 0.7):
        for h in (1e-3, 2e-4):
            log, w = incline(mu, h=h)
            sel = (log[:, 0] > 0.5) & (log[:, 0] <= 1.5)
            a = np.polyfit(log[sel, 0], log[sel, 1], 1)[0]
            exp = g0 * (math.sin(th) - mu * math.cos(th)) if math.tan(th) > mu else 0.0
            print(f"incline mu={mu} h={h:g}: a={a:.4f} expected={exp:.4f}  slid(2s)={log[-1,2]:.4f} m  normal drift={log[-1,3]*1e3:.3f} mm  wall={w:.1f}s", flush=True)
    for e in (0.8, 0.5):
        for h in (1e-3, 2e-4):
            apex, timp, w = ball(e, h=h)
            print(f"ball NSC e={e} h={h:g}: rebound apex={apex:.4f} m expected e^2*1.0={e*e:.4f}  impact t={timp:.3f} (free fall {math.sqrt(2/g0):.3f})  wall={w:.1f}s", flush=True)
