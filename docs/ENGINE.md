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

Redundant constraints: dependent rows are found by a greedy test in joint order and dropped,
so their multipliers are zero. This is the behaviour the SolidWorks help describes
(`c_Redundant_Mates_SWMotion`: reaction forces at removed mates are zero).

## Project Chrono comparison (done)
Installed with the user's approval: Miniforge (signed NumFOCUS installer) at `C:\Users\Public\mf3`, conda env `chrono`
with PyChrono 11.0.0.dev (projectchrono channel, Python 3.12). Scripts: `chrono_ref/*.py` (run with the env's python and its
`Library\bin` on PATH). Results on this PC:

| Problem | Chrono | Own solver |
|---|---|---|
| Rod pendulum, revolute: max joint force error over 2 s (peak force 49 N) | Euler implicit linearized: 0.135 N at h=1 ms, 0.034 N at h=0.25 ms (shrinks in proportion to h). HHT: 0.63 N and 0.31 N | 1e-6 N |
| Slider-crank, motor driven, 3 redundant rows | HHT + SparseQR **fails** (step size collapse). SparseLU fails (zero diagonal). Euler-implicit-linearized works: piston error 1e-6 m at h=0.2 ms, 2.7e-5 m at h=1 ms (first order); APGD 7e-4 m | 9e-9 m at 10 ms output steps, adaptive |
| Motor torque at t=0.4 s | -7.860 (h=0.2 ms) | -7.836 |
| Block on 30 deg incline, mu 0.3 (NSC contact) | a = 2.3555 m/s2, closed form 2.3555 | passes within the 4 % test limit |
| Same, mu 0.7 (sticks, NSC) | slid 0.1 mm in 2 s | under the 3 mm test limit in 1.5 s |
| Incline with SMC contact | mu 0.3: 2.3566 (h=1 ms), 2.3555 (0.2 ms). mu 0.7 creeps 30 mm (1 ms), 8.7 mm (0.2 ms) in 2 s | as above |
| Ball drop, e = 0.8 and 0.5 (NSC) | rebound apex 0.6405 / 0.2509 m (closed form 0.64 / 0.25) at h=1 ms; at h=0.2 ms e=0.5 gave 0.0636 (wrong, not understood) | the documented impact law has no restitution input; undamped rebound 0.29999 m from 0.3 m |
| Ball drop, e = 0.8 and 0.5 (SMC) | 0.721 / 0.332 m at 1 ms, 0.650 / 0.294 m at 0.2 ms | as above |

Reading: Chrono's errors in the table shrink with the time step, so they are settings, not a fault in Chrono. An earlier
version of this file quoted a 0.71 N joint force error as a Chrono weakness; that came from the HHT set-up of the test and is
withdrawn. What remains against Chrono for this program: it needs much smaller steps for the same joint force accuracy, and
two of the solver combinations tried fail on a mechanism with redundant joints.

Contact models: Chrono has two, NSC (contacts as constraints) and SMC (force from interpenetration times a stiffness, a penalty
approach; https://api.projectchrono.org/collisions.html). SolidWorks Motion documents a penalty law too. An earlier version of
this file argued that Chrono could not match SolidWorks because of its contact model; that was wrong, since SMC is the same type.

## Decision
Keep the own solver, because of joint force accuracy and handling of redundant joints. The interface in `motion/engine.py`
stays, so a Chrono engine can still be added.

## Rigid contact, the standard method (`motion/rigid.py`)

Parts never overlap: the gap is held at zero, the contact only pushes, friction is Coulomb (a point really sticks). No stiffness or damping value.
Inputs: restitution, static and dynamic friction, and the speed above which a closing contact counts as an impact (10 mm/s, own choice).
Impacts give an impulse, never a force. Method: Moreau time stepping, steps of 0.25 ms or less, contacts found by overlap of slightly enlarged parts.

| Case (`tests/test_rigid.py`) | Result |
|---|---|
| Ball dropped 0.3 m | impulse m v (1 + e) within 1e-5 N s; rebound 0.0750 m for e = 0.5 (exact 0.0750) |
| Block on 30 deg slope | mu 0.3: slide matches the formula to 1e-8 m; mu 0.7: does not move. Friction force correct in size and direction |
| Ball in hollow CAD bowl | largest overlap 0.0002 mm |
| Geneva drive | wheel within 0.13 deg of the formula (clearance allows more), contact force median within 3 %, single frames up to 12 % |
| Loads file | forces and moments on the Geneva wheel, added up from the file alone, balance within 2 % of the largest load |

Limits: forces are means over one output step; the split between several contact points or redundant joints is not determined for rigid
bodies and is marked in the results; cannot be combined with
bushings or with elastic contact in one study; parts must not overlap at the start. Geneva: about 15 s per simulated second with triangles, 55 to 75 s with precise contact.

### Precise contact (`motion/precise.py`), on by default

Triangles only say where to look; the contact is then solved on the true faces and edges (OpenCascade).
| Check (`tests/test_precise.py`) | Result |
|---|---|
| Smallest gap against the distance function of OpenCascade, 8 shapes (ball, box, cylinder, cone, frustum, torus, rounded box, spline body), 1152 random poses in a single run (the test has about 128 others) | 1151 within 0.001 um; in the other one both ends of the smaller gap lie on the parts, so the library missed it |
| Cylinder of 30 mm rolling down 10 deg, 0.3 s | normal force m g cos within 1e-6, way within 1e-10. With triangles: way 1.7 % off, normal force up to 74 % off, because the polygon rattles |
| Ball in a groove | period within 0.2 % of the formula, stays on the surface within 0.2 um |
| Geneva drive | index step 90.01 deg (triangles: 90.11 deg) |
| Elastic contact: ball on a plate, k g^1.5 = m g | depth 2.183 um as the formula (triangles: 6.56 um) |
| Elastic contact: cylinder of 30 mm rolling down 10 deg | normal force within 1e-5 of m g cos (triangles: 16 % off), way within 0.014 % (2.7 %) |

In elastic contact the depth at a curved face is the true depth of the surfaces, as in the documented law; with triangles it is the mean depth over the overlap, so the same stiffness gives a softer
contact there. Points of one patch share its force line by line, in proportion to their depth (own choice). Two flat faces on each other use the overlap area as before. Calculation time: 2 to 5 times that of triangles.


## Elastic contact, optional (`motion/contact.py`)
Shape overlap comes from an existing library, Manifold (Apache 2.0), which works on closed meshes with hollows. The force law is
the documented SolidWorks one (`HIDD_DVE_SIM_3DCONTACT`, `c_friction_overview_motion`).

| Rejected method | Why |
|---|---|
| Convex pieces (CoACD, 12 pieces) | filled the bottom of a 100 mm bowl by 5.5 mm |
| Nearest surface distance at sample points | wrong and jumping normals next to convex edges, very small time steps |

Chrono's own collision detection was not tested on hollow parts.

| Test | Result |
|---|---|
| Ball drop without damping | returns to 0.29999 m of 0.3 m |
| Block on 30 deg incline | slides (mu 0.3) or sticks (mu 0.7) as calculated |
| Ball into a hollow bowl | reaches the inner bottom within 0.5 mm, never gains energy |
| Geneva drive from STEP | wheel within 0.3 deg of the formula (slot clearance allows 0.4), 90 deg per turn |
| Same, contact force | median within 3 % of inertia x closed-form acceleration; single frames scatter about 5 %, up to 13 % just after the pin enters |

Assumptions, because the SolidWorks help does not document them: penetration is the mean depth over the contact area, and
friction follows smooth steps between the given speeds. Impact peaks depend directly on the stiffness and damping entered.

MuJoCo is untested: its install was blocked and the approval given covered Miniforge only.
