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
| Arguments and meaning of `FX`, `TX`, `FM`, `TM`, `DZ`, `VZ` (with the marker of the time derivative), `WZ`, `BISTOP` | Altair MotionSolve help, pages of these functions; its page on the Adams dataset language lists them under the same names in Adams |
| `SPRINGDAMPER` is avoided; springs are `SFORCE` with DM and VR | |
| **From memory, no source could be read:** `CYLINDRICAL`, `PLANAR`, `UNIVERSAL` spelling as `JOINT` types, that `SCREW` removes one freedom (so a cylindrical joint is written with it), `COUPLER` (JOINTS, TYPE, SCALES), `GEAR` (JOINTS, CV with Z along the tooth motion), `BUSHING` (K, C, KT, CT), `SPLINE` with `CUBSPL`, `STEP`, `SIGN`, `SIMULATE/KINEMATICS` | check these first if Adams reports an error |

## Differences from the study
- Contacts (Adams needs Parasolid files, which this program cannot write), cams, path, angle, distance and curve joints, events and
  forces that depend on results are left out. Each one is named in the file and in the window.
- Joint friction is written as a force with the formulas of this program (`motion/friction.py`), reading the joint load with FX, TX, FM and TM, instead of the `FRICTION` statement:
  its syntax and formulas could not be read from the maker. So both programs use the same law. Friction in a flexible joint is left out.
- A joint limit is a rigid stop here and a stiff spring with damping (`BISTOP`) in the file: the mechanism would swing on it with a period of 1 ms, and the damping gives the bounce of
  the study (at least 0.02). Both are own choices. The moving mass is that of the start position. The step limit in the command file is then at most 0.1 ms. Limits on a joint with a motor are not written.
- Gears are written without the pressure angle. A flexible joint with a motor, or of a type without a bushing form, is written as rigid.
- Motor and force profiles without a plain formula become splines with four points per output step.
