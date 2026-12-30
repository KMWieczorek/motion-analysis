# Export to Adams

"Export ADAMS" writes a dataset (`.adm`) and a command file (`.acf`) for Adams/Solver. **It has not been tried in Adams**, because Adams is not
available here and the maker's language reference refuses automatic access. Import a small study first and compare it.

## What is checked
`tests/test_adams.py` reads the file back with its own small reader and compares it with the solved motion of every example study: mass, inertia and
initial speeds, every joint and coupling, every motor and every force. This holds if the statements mean what the table says.

## Where the syntax comes from
| Item | Source |
|---|---|
| `UNITS`, `PART` (MASS, CM, three moments of inertia), `MARKER` (PART, QP, REULER with D for degrees), `JOINT` REVOLUTE and FIXED, `ACCGRAV`, `OUTPUT`, `RESULTS`, `END` | example file `rescale_analysis.adm`, github.com/bthornton191/adams_rescale |
| `JOINT` TRANSLATIONAL, `JPRIM`, `MOTION` with JOINT and ROTATION, `SFORCE`, `GFORCE` with JFLOAT and RM, floating markers, AZ, WZ, `adams_view_name`, `INTEGRATOR` and `SIMULATE/DYNAMICS` in the command file | `FAST2ADAMS.f90`, github.com/scottcarr/fast |
| Lines up to column 80, a comma in column one continues a statement | search extract of the Adams Solver User's Guide 2022.4 |
| Meaning of the marker axes of joints and primitives, 3-1-3 angles, sign of a motion (I moves along Z of J), coupler equation | Altair MotionSolve help, which describes the same elements (`xml-format_36`, `_41`, `_43`, `_74`) |
| `PITCH` (travel per turn), `VM`, `WM`, `VX`, `WZ` | search extracts of the Adams Solver User's Guide |
| `SPRINGDAMPER` is avoided; springs are `SFORCE` with DM and VR | |
| **From memory, no source could be read:** `CYLINDRICAL`, `PLANAR`, `UNIVERSAL` spelling as `JOINT` types, that `SCREW` removes one freedom (so a cylindrical joint is written with it), `COUPLER` (JOINTS, TYPE, SCALES), `GEAR` (JOINTS, CV with Z along the tooth motion), `BUSHING` (K, C, KT, CT), `SPLINE` with `CUBSPL`, `STEP`, `SIGN`, `SIMULATE/KINEMATICS` | check these first if Adams reports an error |

## Differences from the study
- Contacts (Adams needs Parasolid files, which this program cannot write), cams, path, angle, distance and curve joints, joint friction, limits, events and
  forces that depend on results are left out. Each one is named in the file and in the window.
- Gears are written without the pressure angle. A flexible joint with a motor, or of a type without a bushing form, is written as rigid.
- Motor and force profiles without a plain formula become splines with four points per output step.
