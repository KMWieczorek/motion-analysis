# motion-analysis
Rigid body motion analysis for CAD assemblies, modelled on SolidWorks Motion Analysis (Windows, personal use).
Feature list with sources and scope: `docs/FEATURES.md`. Engine evaluation: `docs/ENGINE.md`.

    python -m venv .venv ; .venv\Scripts\pip install -r requirements.txt
    .venv\Scripts\python -m motion samples\slider_crank.step

Start menu entry: `powershell -ExecutionPolicy Bypass -File launcher\install_shortcut.ps1`. It starts a separate copy of `main` in `run\`, brought up to date at each start.

Workflow: Open STEP -> Add joint / motor (pick a hole or face in the 3D view for point and axis) -> optional spring, force, contact, gravity ->
Degrees of freedom -> Solve -> slider / Play, Show arrows (kinds under Arrow types), Plots, Add sensor, Coordinate system, Event chart, Settings, Export CSV, Export loads (FEA) (format: `docs/LOADS_FORMAT.md`).

Tests: `python tests/run_all.py` (solver against analytic answers, shared out over several processes; `pytest tests` runs the same tests one after another) and `python tests/gui_flow.py`, `python tests/gui_contact.py`, `python tests/gui_joints.py`, `python tests/gui_profiles.py`, `python tests/gui_events.py`, `python tests/gui_results.py`, `python tests/gui_friction.py`, `python tests/gui_elements.py`, `python tests/gui_path.py`, `python tests/gui_functions.py`, `python tests/gui_sensors.py`, `python tests/gui_settings.py`, `python tests/gui_curves.py`, `python tests/gui_library.py`, `python tests/gui_mates.py`, `python tests/gui_adams.py`; `bash tests/run_gui.sh gui_flow gui_events` runs several in turn, waits for other tests and logs exit codes (real mouse and key events in a visible window; screenshots in `_shots/`).
The solver sits behind `motion.engine.Engine`, so another engine can replace it.

Crashes and errors are written to `motion.log` in this folder.

## Speed
The joint equations are compiled with Numba (`motion/fast.py`). The first solve after an install or an update takes about 20 s longer, because the code is compiled then and kept.
Geneva drive, 0.5 s of motion, before and after: joints only 2.2 / 1.0 s, bushings 23.8 / 1.0 s, rigid contact 8.0 / 6.3 s, elastic contact 13.7 / 8.6 s. The rest of the contact time is the
solid intersection (Manifold). Elastic contact forces in this example change by up to 4 % at single moments when the solver tolerance changes by 2 %; rigid contact does not have this scatter.
