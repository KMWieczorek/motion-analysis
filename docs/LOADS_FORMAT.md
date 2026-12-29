# Loads file for finite element analysis (`motion-loads`, version 1)

JSON, written by "Export loads (FEA)" (`motion/loads.py`). SI units throughout (m, N, N m, s, kg, rad, N s). Arrays over time have one entry
per value of `time`.

**Axes.** `point`, `force`, `moment`, `acceleration`, `angular_*` and `gravity` of a part are in the coordinates of the STEP file, moving with
the part. The part can therefore be analysed exactly where it is drawn, at any time step. The `_world` versions are in fixed axes.

| Field | Meaning |
|---|---|
| `averaged_over_output_step` | true (rigid contact): forces and accelerations are means over one `output_step` centred on the time. false: values at that instant. The first output time has only the half step after it. Mean moments are made to fit the mean accelerations, so a turning hinge can show a small moment about its own axis here |
| `written_by` | optional: `program`, `commit` and `commit_date` of the program that wrote the file, `modified` (true: program files were changed after that commit, null: not known). Files without it are older than 2026-12-29 |
| `parts[]` | `name`, `fixed`, `density`, `mass`, `centre_of_mass`, `inertia` (about the centre of mass, STEP axes) |
| `parts[].acceleration`, `angular_acceleration`, `angular_velocity` | of the centre of mass and the part |
| `parts[].gravity` | gravity vector in part axes |
| `parts[].loads[]` | one per joint, contact, spring, applied force, gear or coupling: load ON this part. `moment` is about `point`. A motor's torque or force is part of its joint's load |
| `loads[].active` | false: no load at that time (`point` is then 0 and has no meaning) |
| `loads[].not_unique` | true: rigid body mechanics does not fix this load, for example two hinges in line. The values are one possible split |
| `max_unbalanced_force`, `max_unbalanced_moment` | check: largest rest of loads + gravity - inertia over time. Should be small against the loads |
| `parts[].members` | only for a rigid group: the parts it is made of. The group is listed as one part, because the loads between its members are not calculated. `density` is then 0 |
| `impacts[]` | rigid impacts, NOT included in any force. `joint_stop`: name of the joint whose stop was hit; for an angle stop the impulse is 0 and `moment_impulse_on_b_world` holds the impact |

**Using it for a moving part.** Apply the loads at their points, gravity as a body force, and the inertia load at every point x of the part:
`-density * (a + alpha x (x - c) + w x (w x (x - c)))` with c = `centre_of_mass`. The part is then in balance, and supports only have to stop it
from floating away. Fixed parts have no inertia load.

**Impacts.** A rigid impact has an impulse (N s) and no duration, so there is no peak force. Each entry gives time, point, normal, approach speed,
the impulse on `part_b` (the opposite one acts on `part_a`) and the impulses in the joints. Mean force = impulse / duration, if the duration is known
from elsewhere. Contacts closing slower than the set impact speed (default 10 mm/s) count as continuous contact and are inside the forces.

**Contact.** One resultant per part pair, at the load centre. How the pressure is spread over the touching faces is not part of a rigid model.
