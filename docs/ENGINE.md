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

## Candidates not tested
- **Project Chrono (PyChrono)**: the PyPI package named `pychrono` (version 1.1.0) is a ~10 KB
  `py3-none-any` wheel, so not the C++ library (not opened). The official route is conda
  (`conda install projectchrono::pychrono -c conda-forge`,
  https://api.projectchrono.org/pychrono_installation.html). A search shows win-64 builds of 10.0.0
  for Python 3.12 and 3.13 on anaconda.org, and a 2025 mailing-list note about Windows conda problems.
  This PC has no conda. Installing Miniforge was not done (download and run of an installer; needs the user's approval).
- **MuJoCo (pip)**: install attempt was blocked by the session's permission classifier; not tested.
  Even if installed, it is a soft-constraint engine; exact joint reaction forces and
  redundant-constraint behaviour would have to be checked against the tests above.

## Decision (provisional)
Use the own solver as the engine because reaction forces, redundant-constraint handling and driven
joints are first-class and are verified. Add contact, stiff-solver options (BDF) and performance
work in later stages. Chrono remains a candidate for contact only if the user approves a conda install.
