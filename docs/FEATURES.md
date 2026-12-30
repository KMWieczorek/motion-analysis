# SolidWorks Motion Analysis: feature list

Source: SOLIDWORKS 2022 Help, "Motion Studies" chapter, starting at
`https://help.solidworks.com/2022/english/SolidWorks/motionstudies/c_Motion_Analysis.htm?id=27.0.0`.
Base URL below: `B = https://help.solidworks.com/2022/english/SolidWorks/motionstudies/`.
The help pages are rendered by JavaScript; 183 pages were read through a browser. The
page text was not saved, so check details against the help site.

Legend for the **Scope** column:
- **R** = rigid body dynamics, in scope for this program.
- **R+** = in scope but needs extra work beyond the core solver (CAD geometry, UI).
- **X** = depends on something outside rigid body dynamics (FE stress, rendering, SolidWorks itself). Listed, not planned for the core.
- **?** = the help pages read do not give enough detail to reproduce the behaviour. Not guessed.

Status column (2026-12-29): **Built**, **Partly** (what is missing is named), **Not built**, or Outside (outside rigid body dynamics, not planned).

## 1. Study types (`c_Introduction_to_Motion_Studies.htm`, `c_deciding_which_motion_study.htm`)
| Item | Scope | Note | Status |
|---|---|---|---|
| Animation (key points, interpolation, camera, visual properties) | X | Presentation only, no physics | Outside |
| Basic Motion (approximate motors, springs, contact, gravity, mass) | R | Subset of Motion Analysis, no need for a separate mode | **Built** (covered by the full solver) |
| Motion Analysis (full solver) | R | Target of this program | **Built** |

## 2. Model definition
| Feature | Scope | Source page | Status |
|---|---|---|---|
| Rigid bodies with mass, inertia from material density and geometry | R+ | `c_Motion_Analysis`, troubleshooting (density and units drive reaction forces) | **Built** (density per part) |
| Six DOF per free body; DOF count and redundancy report ("Degrees of Freedom" dialog) | R | `c_degrees_freedom_motion` | **Built** |
| Rigid groups / rigid subassemblies (components merged into one body, mates inside ignored, mass and inertia combined, fixed if one member fixed) | R | `c_Rigid_Groups` | **Built** (contact counts a group as one part; loads are given for the group as a whole) |
| Fixed (ground) components | R | `c_Rigid_Groups` | **Built** |
| Motion-study-specific mates (independent of assembly mates) | R | `c_motion_study_specific_mates` | **Built** (all joints belong to the study) |
| Motion layout sketches | X | `c_motion_layout_sketches` (sketch-driven set-up in SolidWorks) | Outside |
| Configuration-specific studies | X | `c_config_specific_motion_studies` | Outside |
| Units and document units | R | `c_motion_study_troubleshooting` | **Built** for plots, sensors and CSV (length, force, moment, angle, angular speed); input fields keep mm, N, N·m, deg, rpm |

## 3. Mates / joints (`c_motion_study_mates.htm` and children)
Assembly mates are used as joints. Mate types the pages mention: concentric, coincident, distance, angle, hinge, path, linear/linear coupler, symmetry, mate primitives.
| Feature | Scope | Note | Status |
|---|---|---|---|
| Concentric (removes 2 trans + 2 rot DOF), coincident, distance, angle mates | R | `c_degrees_freedom_motion`, `t_hinge_mates` | **Built**: as joints and primitives, travel and angle limits for slide, cylindrical, hinge and screw joints; distance (between two points) and angle stay as drawn or are changed by a motor; an angle mate must stay between 0 and 180 deg |
| Hinge mate (concentric + coincident, 1 rotational DOF, optional angle limits, reactions reported on the hinge) | R | `t_hinge_mates` | **Built** (hinge with angle limits and bounce, rigid stops) |
| Linear/linear coupler (linear motion coupled to ground or a reference component) | R | `c_motion_components_linear_couplers` | **Built** (motion ratio) |
| Path mate and path-mate motor (displacement, velocity or acceleration along a path) | R+ | `Chunk818636126`, `HIDD_DVE_AEMSIM_MOTORS_NEW` | **Built** (edge picked in the 3D view or points from a file; part B can follow the direction of the path and keep from rolling) |
| Mate primitives: point-to-plane (1 trans), point-to-line (2 trans), perpendicular (1 rot), parallel axis (2 rot), line-to-plane (1 trans + 1 rot) | R | `c_about_mate_primitives` | **Built** |
| Mate location override (joint reaction point) | R | `t_specifying_mate_location` | **Built** (joint point is free) |
| Joint friction (Coulomb, dynamic only, depends on joint geometry and coefficient from materials) | R | `c_friction_overview_motion` | **Built** for all geometries the help lists (spherical, cylindrical, translational, planar, universal) and for hinges; coefficient typed in or from the material table |
| Unsupported in Motion Analysis: width mates, slot mates, coincident mates of coordinate systems; symmetry only with two geometries | note | `c_Mates_Motion_Analysis_Studies` | - |
| Cam, gear, screw, rack-pinion and other "mechanical" mates | ? | Not in the pages read for Motion Analysis. Not claimed. | **Built** here (spur gears, rack, screw, cam by lift profile, ratio) |

Built here (`motion/core.py`, tests in `tests/test_joints.py`): revolute, prismatic, cylindrical, spherical, fixed, universal, screw,
planar, point in plane, point on line, parallel, perpendicular; spur gears (external and internal, tooth force with pressure angle
loads the pivots), rack and pinion, motion ratio, cam by lift profile. Ratio and cam couplings give no side load on bearings. Bevel gears
only as a ratio. Any joint can be a bushing (spring-damper in its locked directions), alone or for all / all redundant joints; the
default stiffness is our own choice.

Built: joint friction (`motion/friction.py`, page `sldworks/HIDD_DVE_MATEANALYSIS`). One dynamic Coulomb coefficient, as in SolidWorks. The help shows the joint dimensions only as pictures and gives no formulas, so the
way joint loads turn into friction is an own choice from statics, written at the top of the file. With rigid contact in the study joints truly stick; otherwise a held joint creeps slower than 0.1 mm/s at the pin or guide surface.
Friction in redundant joints is not reliable, and the program says so. Friction during an impact is left out. Friction is part of the reported joint reaction and of the exported loads, and is also listed separately.

Own choices (pages `HIDD_DVE_SIM_SPRINGS`, `HIDD_DVE_SIM_DAMPERS`, `HIDD_DVE_SIM_FORCE`, `t_hinge_mates`, `c_Rigid_Groups`):
- The help writes the spring force as -K (X - X0)^n. For even n that would push away from the free length on one side; here the force always acts back towards it.
- An action-reaction force acts along the line between its two points (positive pushes apart), so the pair has no moment. The help does not state the direction rule.
- Joint limits are rigid stops with a bounce value. A study with limits uses the solver for rigid contact; bushings and elastic contact are refused there. The load of a stop is part of the joint load. For an angle stop, the impact speed
  is taken at the radius of gyration about the axis. A motor that drives a joint past its limit stops the calculation with a message.
- A free angle is counted from the position drawn.
- Path mate: the curve is a smooth spline through closely spaced points of the edge. Where a drawn path goes from a line into an arc, its curvature changes at once; the spline spreads that change over about one point spacing (1/200 of the length or less). Neighbouring edges are added until a corner of more than 2 degrees. Past the end of an open path the motion goes on straight and a note says when.
- Friction in a universal joint: each pin of the cross carries the joint force, half at each end of the pin length, plus the torque between the shafts as a pair of forces. This split is an own choice, the help gives no formula.
- Angle and distance mates keep the drawn value. A distance mate is between two points.

## 4. Redundant constraints (`c_Redundant_Mates_SWMotion`, `c_Bushings_sw_motion`, `c_redundant_mate_force_results`)
- Solver treats parts as infinitely stiff; extra constraints on one DOF are redundant.
- Solver removes redundant mates automatically; reaction force at the removed mate is then zero. Help states automatic handling "can yield erroneous results".
- Remedies named by the help, in order: rigid groups, hinge mates, mate primitives, bushings, "Replace redundant mates with bushings" option (with adjustable stiffness and damping, slower).
- Bushings: flexible mate = spring-damper with slop. Parameters (`HIDD_DVE_MATEANALYSIS`): stiffness, damping and preload, translational and torsional, the same or different per direction.

Status: automatic handling, the warning, mate primitives and bushings (single joints, all, or all redundant ones) are **built**. Bushings take one value or one per direction, with preload. Rigid groups are **built**.

## 5. Motion elements
| Feature | Scope | Source | Status |
|---|---|---|---|
| Rotary motor, linear motor | R | `HIDD_DVE_AEMSIM_MOTORS_NEW` | **Built** |
| Motor profiles: constant speed, distance (displacement, start, duration), oscillating (amplitude, frequency, phase), segments (piecewise in time or cycle angle), data points, expression, function file (.sldfcn) | R | same | **Built** (own function files; the format of .sldfnc files is not published, so those cannot be read) |
| Servo motor: displacement, velocity, acceleration (event-based) | R | same, `c_servo_motors_event_based_motion_anal` | **Built** through events: change speed, accelerate, move by, stop |
| Motor relative to a chosen component | R | same | **Built** |
| Motors are kinematic drivers, not force-limited; motor strength independent of mass | R | same | **Built** |
| Power consumption of motors | R | results list | **Built** |
| Force and torque: linear force, torque; action-only or action-reaction; point of application, direction, reference part | R | `HIDD_DVE_SIM_FORCE` | **Built** (action only or action-reaction; direction fixed in space, on the part or on another part) |
| Force profiles: constant, step (initial, final, start, end time), harmonic (amplitude, frequency, average, phase), segments, data points, expression, function file | R | same | **Built** (function files as for motors) |
| Gravity: one per study, direction by face/edge/axis, numeric value, default standard gravity | R | `HIDD_DVE_SIM_GRAVITY` | **Built** (any direction, typed or picked from a face) |
| Linear spring: constant, exponent, free length, force between two points, optional damper | R | `HIDD_DVE_SIM_SPRINGS` | **Built** |
| Torsional spring: constant, exponent, free angle, second part optional (ground) | R | same, `t_creating_torsional_springs_dampers` | **Built** (full turns counted) |
| Linear and torsional damper: constant, exponent | R | `HIDD_DVE_SIM_DAMPERS` | **Built**: exponents -4 to -1 and 1 to 4. With a negative exponent the force would be infinite at standstill; below 1 mm/s or 1 deg/s it is held and falls to 0 (own choice, a note says so when it happens) |
| Spring display (coil diameter, coils, wire diameter) | R+ | UI only | **Built**: coils follow the parts during the animation; torsional springs as a flat spiral; starting sizes follow from the length (own choice) |
| Initial velocity (linear and angular) | R | `c_displace_velocity_accel_plots` | **Built** |
| Function Builder; expressions of time, cycle angle and results; supported functions (ABS, SIN, COS, ATAN2, BISTOP, IMPACT, IF, MAX, MIN, MOD, CHEBY, FORCOS, FORSIN, HAVSIN, ...; list read only up to MOD, remainder unread) | R | `c_Supported_Functions_SWMotion`, `r_expressions_functions_forces_motions` | **Built**: all functions of the list, time and cycle angle for motors and forces; results in force and motor expressions: position, angle, travel, speed, distance, acceleration, joint force and moment, motor force and power |
| Interpolation of data profiles: Akima spline, cubic spline, linear | R | `c_interpolation_method_comparison` | **Built** |
| Cycle settings (cycle rate or cycle time) for cycle-angle profiles | R | `HIDD_MOTION_STUDY_PROPERTIES` | **Built** |
| Element reuse across studies | R+ | `c_motion_element_reuse` | **Built**: "Library": motors, springs, forces, gravity and contact laws as files in `~/.motion-analysis/library`; missing parts are reported and chosen again |

Built: motor and force profiles constant, oscillating / harmonic, distance, step, segments, data points, expression; motor values as displacement, velocity or
acceleration; segments and data against time or cycle angle. Segment shapes: `r_segment_type_function_defs` (its "Cycloidal" has the same formula as Quarter-Cosine; a true
cycloid is added as "Cycloid (true)"). Own choices: motion given by speed or acceleration starts at 0; step uses the cubic shape. A motor whose expression uses results follows it like a drive
with a time constant of 1 ms and does not push on what it measures; it starts from the pose drawn and does not work together with rigid contact, joint limits, the cycle angle or events that
change this motor (own choices, the help does not describe the method). 
Own segment shapes ("Own shapes…" below the segment table) are written or read in the syntax of SegmentTypes.txt (`t_defining_custom_segment_types`): assignments and `return` with the
functions of the expressions, five parameters as in the examples of the help (it mentions more parameters and "basic programming commands" without describing them). A shape must meet the
values of the table at both ends. It sees the units of the table, and the study keeps the definitions it uses.

Expressions follow the page of each function in the help. Where a page contradicts itself: CHEBY uses the standard recurrence (the page prints a product instead of a difference),
AINT(-6.5) = -6 as the formula says (the example says 0), and SWEEP fades in from x0 to x0 + dx as the text says (the formula fades in from 0 to dx). Results stand in braces, for example `{hinge.angle}`,
in mm, mm/s, mm/s^2, deg, deg/s, deg/s^2, N, N m and W. Joint loads are those on part B in world axes, the moment about the joint point. An acceleration or a load depends on the force that uses it at
the same moment; the solver finds the values that agree with each other (`motion/loop.py`) and stops with a message if there are none, for example for F = 10 N + m a. Loads that rigid parts do not determine
(redundant joints) give a note. Contact forces and spring forces cannot be used in an expression. With rigid contact or joint limits the solver takes fixed steps, so a very stiff force made with IMPACT or BISTOP needs a comparison run; a note says so.

## 6. Contact (`c_component_contact`, `HIDD_DVE_SIM_3DCONTACT`, `c_curve_curve_*`, `t_grouping_components_contact`)

Built: rigid contact without penetration (standard) and the elastic law of the help (optional); see ENGINE.md.
| Feature | Scope | Note | Status |
|---|---|---|---|
| 3D solid body contact; pairs from a selection set, or two contact groups (pairs = n1 x n2, within-group ignored) | R+ | Needs mesh or analytic geometry collision | **Built** (all listed parts, or two groups) |
| "Use Precise Contact" (analytic surfaces) versus polygon approximation; 3D contact resolution, accuracy settings | R+ | `HIDD_MOTION_STUDY_PROPERTIES` | **Built**, on by default: contact points, normals and depths on the true CAD faces and edges (`motion/precise.py`), for rigid and elastic contact. Two flat faces on each other keep the area method in elastic contact, which is exact there. Collision check and events use triangles (0.02 mm asked for; free-form faces can be further off, 0.05 mm was measured on a test shape) |
| Material-pair based elastic and friction properties (order independent, e.g. rubber-steel) | R | the help does not print the values of its table | **Built**: own table of pairs, can be changed in the window; comes with friction values from named sources, without stiffness or damping values |
| Impact model: Fn = k g^e + STEP(g, 0, 0, dmax, cmax) dg/dt (stiffness, exponent, max damping, penetration) | R | `HIDD_DVE_SIM_3DCONTACT` | **Built** (elastic contact) |
| Restitution coefficient input | R | same (how it maps to the impact parameters is not stated, **?**) | **Built** (rigid contact) |
| Coulomb friction with smooth transition: 4 parameters (static coeff and velocity, dynamic coeff and velocity). Default dry steel on dry steel: dynamic 0.25 at 10.16 mm/s, static 0.30 at 0.1 mm/s | R | `c_friction_overview_motion` | **Built** (elastic contact; rigid contact truly sticks) |
| Curve-to-curve contact, 2D, intermittent (separates and rejoins) or continual (constraint, for cams) | R+ | `c_curve_curve_*` | **Built**: "always touch" is the joint type "curve" (no friction, says when the curves would lift off); intermittent is a contact of two curves, rigid or elastic, with friction and corners |
| Contact force results | R | results list | **Built** |

## 7. Solver and settings (`c_integration_methods_analysis`, `HIDD_MOTION_STUDY_CM_ADV_OPTS`, `HIDD_MOTION_STUDY_PROPERTIES`)
- Equations of motion: coupled differential-algebraic, integrated with stiff methods while constraints are satisfied each step.
- Integrators: GSTIFF (default, variable order and step), WSTIFF (coefficients depend on step size, better with discontinuities), SI2_GSTIFF (stabilized index-2, better velocity and acceleration error control, slower).
- Advanced options: integrator type, maximum iterations (default 25), initial / minimum / maximum step size, Jacobian re-evaluation frequency.
- Study properties: frames per second, animate during simulation, replace redundant mates with bushings and their parameters, 3D contact resolution, precise contact, accuracy, cycle settings, plot defaults, show all messages, use as defaults.
- Status: own solver, so the three integrators and their options are **not offered**; "Accuracy" sets the error limits (normal, 10x or 100x tighter; rigid contact: steps 2x or 4x shorter). Duration, output step, bushing replacement with its parameters, animate during the run, contact resolution (distance of the triangles from curved faces), accuracy, cycle time (in each profile) and "use as defaults" are **built**; plot defaults are **built** (in the plot properties).
- Solver internals are not documented beyond the above. The integrator names (GSTIFF, WSTIFF, SI2_GSTIFF) are those of the ADAMS solver family; the help does not say the solver is ADAMS.

## 8. Results and plots (`c_motion_study_plots`, `r_cats_subcats_motion_results`, `HIDD_DVE_COSMOS_RESULTS`)
| Category | Quantities | Status |
|---|---|---|
| Displacement/Velocity/Acceleration | Trace path of a vertex; centre of mass position; linear displacement, velocity, acceleration between 2 points on separate parts; angular displacement, velocity, acceleration from 3 points | **Built** |
| Forces | Motor force, motor torque, reaction force, reaction moment, friction force, friction moment, contact force | **Built** (joint friction: see section 3) |
| Momentum/Energy/Power | Translational and angular momentum; translational, angular and total kinetic energy; potential energy delta; power consumption | **Built** |
| Other | Euler angles; yaw/pitch/roll; Rodrigues parameters; Bryant angles; projection angles; reflected load mass; reflected load inertia | **Built** |

Plot options: X, Y, Z components or magnitude; optional reference part and alternate coordinate system; plot versus time or frame; several results on one plot; vector arrows in the 3D view (reaction force, reaction moment, linear displacement, velocity, acceleration); CSV export; plot properties (axes, chart, curves, fonts, gridlines, layout, moving marker, number scale). Magnitude of a vector is positive only; magnitude of a scalar can be signed.
Sensors from results (max, min, average, RMS, value at time) with alert conditions (greater, less, between, ...).

Built: all result types in the table; several curves on one plot, CSV export, moving marker, zoom, reference part. Position, velocity and
acceleration can be seen from another part: that observer turns with the part, and the axes are the part's axes, which equal the world axes at the start. Angles start at zero in the
start pose. Own choices where the help gives no formula: Rodrigues parameters = axis x tan(angle / 2); projection angle = angle of the part's next axis seen along the chosen axis;
the third point of a 3-point angle is its corner; radial velocity is along the line from the reference point. Plot properties: titles, ranges, text size, grid, legend, curve thickness,
number format, dark or light background, time mark; colour and line style of single curves with the button above the plot. Font choice; every curve can be put on a second vertical axis on the right, with its own title and range.
CAD edges are drawn on every part and move with it ("Show edges" hides them); seams of round surfaces are left out.
Sensors watch one curve: largest, smallest, average, root mean square, last value or value at a time (average and root mean square are over time, trapezoid rule between output steps),
with an alert above, below, between or not between limits. Arrows: reaction force and moment, contact force, displacement, velocity, acceleration, angular velocity; each kind has its own scale.
Plots against time, frame number or another curve. Own coordinate systems, fixed or moving with a part, give the components of positions, velocities, accelerations, momentum and forces;
only the directions turn: a velocity in moving axes is still the velocity seen from the ground, unless "Seen from part" is set. Curves, sensors and coordinate systems are saved with the study.

## 9. Other analyses

Built: collision check over time (`motion/interference.py`): chosen parts, step range, first overlap only, volume and mean depth, marked in the 3D view. Looks at the
output steps only. Overlaps thinner than 0.05 mm are ignored by default, because curved faces are triangles within 0.02 mm.

Built: events (`motion/events.py`, pages `c_task_triggers`, `r_event_based_motion_view`, `r_feature_change_action_profiles`). Triggers: time, start or end of another event,
joint angle or travel, distance between two points, part crossing a line, two parts overlapping; with delay, optionally repeating. Actions: motor on, off, change speed, move
by, stop; force on, off, change; joint off, on; stop the study. Own choices, because the help does not say: 'off' lets a motor's joint move freely, 'stop' holds it; what is
first switched 'on' is off before that; joints can be locked again only where their parts fit within 0.1 mm / 0.0001 rad. Conditions are looked at ten times per output step, then the
moment is narrowed down (with rigid contact: exact to one internal step, 0.25 ms or less). Shorter crossings can be missed. "Accelerate" goes from the present acceleration of the motor
to the value within the duration, by the chosen profile, and stays there (the help gives no formula for the acceleration servo). "Event chart" shows the task table with start and end times of the last run and a
time chart, and exports the table as CSV.


Built: reflected load (inertia or mass at the motor), plot category "Motor sizing". Own definition, because the help gives no formula: effort per unit of motor
acceleration, which equals 2 x kinetic energy / speed^2 for a mechanism with one motor. SolidWorks also includes gravity, friction and applied forces; here these are
left out (see the motor torque plot for them), so the numbers can differ from SolidWorks. Contacts and flexible joints are not included either.


Built: "Export loads (FEA)" writes all loads of every part over time, format in LOADS_FORMAT.md. Reading it is the task of the FEA app.

| Feature | Scope | Source | Status |
|---|---|---|---|
| Interference detection over time between selected components | R+ | `t_detecting_interference_motion` | **Built** |
| Event-based motion: tasks with triggers (interference sensor, proximity, dimension, previous task start/finish, time) and actions (start/stop/change motor, force, torque, servo; stop motion; suppress mate) | R | `c_event_based_motion_*`, `c_task_*` (needs SolidWorks Simulation Professional) | **Built** |
| Reflected load mass and inertia (motor sizing) | R | `c_reflected_load_*` | **Built** (own definition, see above) |
| Export to ADAMS (.adm plus geometry) | R+ | `t_exportingtoadams_motion` | **Partly**: `.adm` and `.acf` with parts, joints, motors, gears, springs, forces, joint friction and limits (as stiff stops); contacts, cams, paths and events are left out and named; no geometry files; not tried in Adams itself (see ADAMS.md) |
| Load transfer to finite element stress analysis (stress, deformation, factor of safety; export of loads at a time to SOLIDWORKS Simulation) | X | `c_stress_analysis_motion`. Here: could export loads to the existing FEA app; flexible bodies are not rigid body dynamics | Loads export **built** (LOADS_FORMAT.md); stress is the FEA app's task |
| Animation output (AVI, motion blur, camera, solar, exploded views, rotate model) | X | `c_Animation*`, `HIDD_SAVEANIMATION` | Outside; playback in the window only |
| Motion along a path via path mate | R+ | see section 3 | **Built** |

## 10. What the pages do not tell us (do not guess)
- Exact numerical algorithm for constraint stabilisation, redundancy removal and the contact detection.
- Tolerances and default values other than those quoted above.
- Joint friction formulas, material tables for contact, how restitution maps to impact parameters.
- Availability of cams, gears, screws as mates in Motion Analysis.
