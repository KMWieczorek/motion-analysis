"""SMC (penalty) contact in Chrono: incline friction and restitution, for comparison with NSC and closed form."""
import math, sys, os
import numpy as np
import pychrono as c
sys.path.insert(0, os.path.dirname(__file__))
import contact as C
S, T = c.ChSolver, c.ChTimestepper
th = math.radians(30); g0 = 9.80665
for mu in (0.3, 0.7):
    for h in (1e-3, 2e-4):
        try:
            log, w = C.incline(mu, kind="SMC", solver=S.Type_SPARSE_QR, stepper=T.Type_EULER_IMPLICIT_LINEARIZED, h=h)
            sel = (log[:, 0] > 0.5) & (log[:, 0] <= 1.5); a = np.polyfit(log[sel, 0], log[sel, 1], 1)[0]
            exp = g0 * (math.sin(th) - mu * math.cos(th)) if math.tan(th) > mu else 0.0
            print(f"SMC incline mu={mu} h={h:g}: a={a:.4f} expected={exp:.4f} slid(2s)={log[-1,2]:.4f} m normal={log[-1,3]*1e3:.3f} mm wall={w:.1f}s", flush=True)
        except Exception as e: print("SMC incline", mu, h, "EXC", repr(e)[:200], flush=True)
for e in (0.8, 0.5):
    for h in (1e-3, 2e-4):
        try:
            apex, ti, w = C.ball(e, kind="SMC", solver=S.Type_SPARSE_QR, stepper=T.Type_EULER_IMPLICIT_LINEARIZED, h=h)
            print(f"SMC ball e={e} h={h:g}: apex={apex:.4f} expected(e^2)={e*e:.4f} wall={w:.1f}s", flush=True)
        except Exception as ex: print("SMC ball", e, h, "EXC", repr(ex)[:200], flush=True)
