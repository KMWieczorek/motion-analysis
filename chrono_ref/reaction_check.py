"""Is the pendulum reaction error Chrono's or this script's? Compare the reported reaction with m(a-g) from Chrono's own motion."""
import sys, os
import numpy as np, pychrono as c
sys.path.insert(0, os.path.dirname(__file__))
import joints as J
from joints import V, vec
m, L, g = 2.0, 1.5, 9.80665
def exact(phi):                       # energy: w^2 = -(3g/L) sin(phi), alpha = -(3g/2L) cos(phi)
    w2 = -3*g/L*np.sin(phi); al = -1.5*g/L*np.cos(phi)
    return m*(L/2*np.array([-al*np.sin(phi)-w2*np.cos(phi), al*np.cos(phi)-w2*np.sin(phi), 0])+[0, g, 0])
for name, st in (("HHT", c.ChTimestepper.Type_HHT), ("EULER_LIN", c.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)):
    for h in (1e-3, 2.5e-4):
        s = J.new_system(h) if name == "HHT" else c.ChSystemNSC()
        if name != "HHT":
            s.SetGravitationalAcceleration(V(0,-g,0)); s.SetSolverType(c.ChSolver.Type_SPARSE_QR); s.SetTimestepperType(st)
        gnd = J.body(s, 1, (1,1,1), (0,0,0), fixed=True)
        rod = J.body(s, m, (1e-3, m*L*L/12, m*L*L/12), (L/2,0,0))
        j = c.ChLinkLockRevolute(); j.Initialize(gnd, rod, c.ChFramed(V(0,0,0), c.QUNIT)); s.AddLink(j)
        e2, e1, em = [], [], []
        for k in range(int(round(2.0/h))):
            s.DoStepDynamics(h)
            q = rod.GetRot(); x = J.rotate(q, (1,0,0)); F = exact(np.arctan2(x[1], x[0]))
            r2 = J.rotate(q, vec(j.GetReaction2().force)); r1 = vec(j.GetReaction1().force)
            a = vec(rod.GetPosDt2())
            e2.append(np.linalg.norm(r2-F)); e1.append(min(np.linalg.norm(r1-F), np.linalg.norm(r1+F))); em.append(np.linalg.norm(m*(a+[0,g,0])-F))
        print(f"{name:10s} h={h:g} max err [N]: Reaction2 {max(e2[5:]):.5f}  Reaction1 {max(e1[5:]):.5f}  m(a-g) {max(em[5:]):.5f}", flush=True)
