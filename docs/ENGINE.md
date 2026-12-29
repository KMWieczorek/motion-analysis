# Dynamics engine: status of the evaluation

## Result so far
`motion/core.py` is an own solver (maximal coordinates, Lagrange multipliers, acceleration-level DAE,
DOP853 between output frames with position and velocity projection after each frame). It passes
`tests/test_core.py` (7 tests against independent references, direction and sign checked):

| Test | Reference | Checked |
|---|---|---|
| Rod pendulum | 1-D ODE integrated at rtol 1e-12 | angle (1e-7), joint reaction force vector (1e-6), moment, sign at release |
| Double pendulum | energy conservation | 1e-6, constraint residual 1e-9 |
| Slider-crank, motor driven | closed-form piston x, x', x'' | 1e-9 / 1e-7 / 1e-5, motion direction |
| Same, with gravity | work-energy: motor power = dKE/dt + dPE/dt | 1e-6 relative, motor torque sign |
| Spring-damper block on rail | closed-form underdamped solution | 1e-7; rail reaction = +m g (up), zero along rail |
| Motor holding a rod against gravity | T = m g (L/2) cos(phi) | 1e-7, sign |
| Planar four-bar from 3D revolute joints | DOF count, redundancy count | dof 0, 3 redundant rows, solves |

Redundant constraints: dependent rows are found by pivoted QR of the constraint Jacobian and dropped,
so their multipliers are zero. This is the behaviour the SolidWorks help describes
(`c_Redundant_Mates_SWMotion`: reaction forces at removed mates are zero).

## Project Chrono comparison (done)
Installed with the user's approval: Miniforge (signed NumFOCUS installer) at `C:\Users\Public\mf3`, conda env `chrono`
with PyChrono 11.0.0.dev (projectchrono channel, Python 3.12). Scripts: `chrono_ref/*.py` (run with the env's python and its
`Library\bin` on PATH). Results on this PC:

| Problem | Chrono | Own solver |
|---|---|---|
| Rod pendulum, revolute, HHT h=1e-4 | angle error 3e-7 rad; joint force error up to 0.71 N (peak force about 49 N) | 1e-7 rad, 1e-6 N |
| Slider-crank, motor driven, 3 redundant rows | HHT + SparseQR **fails** (step size collapse). SparseLU fails (zero diagonal). Euler-implicit-linearized works: piston error 1e-6 m at h=0.2 ms, 2.7e-5 m at h=1 ms (first order); APGD 7e-4 m | 9e-9 m at 10 ms output steps, adaptive |
| Motor torque at t=0.4 s | -7.860 (h=0.2 ms) | -7.836 |
| Block on 30 deg incline, mu 0.3 (NSC contact) | a = 2.3555 m/s2, closed form 2.3555 | no contact yet |
| Same, mu 0.7 (sticks) | slid 0.1 mm in 2 s | no contact yet |
| Ball drop, e = 0.8 and 0.5 (NSC) | rebound apex 0.6405 / 0.2509 m (closed form 0.64 / 0.25) at h=1 ms; at h=0.2 ms e=0.5 gave 0.0636 (wrong, not understood) | no contact yet |

Reading: Chrono is good at rigid contact and friction, weaker than the own solver on reaction forces, redundant
constraints and accuracy of driven mechanisms. SolidWorks Motion itself documents a penalty contact law
(Fn = k g^e + STEP(g,0,0,dmax,cmax) dg/dt, Coulomb friction with transition velocities), not the complementarity model of NSC,
so Chrono NSC would not reproduce SolidWorks results either.

## Decision
Keep the own solver as the engine. Build contact into it following the documented SolidWorks impact and friction laws
(`HIDD_DVE_SIM_3DCONTACT`, `c_friction_overview_motion`), and use the Chrono scripts above as independent checks
(incline, restitution). The engine interface (`motion/engine.py`) stays, so a Chrono engine (subprocess in the conda env)
can be added later if wanted.

MuJoCo (pip) is still untested: its install was blocked and the approval given covered Miniforge only.
