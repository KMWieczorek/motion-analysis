# motion-analysis
Rigid body motion analysis for CAD assemblies, modelled on SolidWorks Motion Analysis (Windows, personal use).
Feature list with sources and scope: `docs/FEATURES.md`. Engine evaluation: `docs/ENGINE.md`.

    python -m venv .venv ; .venv\Scripts\pip install -r requirements.txt
    .venv\Scripts\python -m motion samples\slider_crank.step

Workflow: Open STEP -> Add joint / motor (pick a hole or face in the 3D view for point and axis) -> optional spring, force, contact, gravity ->
Degrees of freedom -> Solve -> slider / Play, Reaction vectors, Plots, Export CSV, Export loads (FEA) (format: `docs/LOADS_FORMAT.md`).

Tests: `pytest tests` (solver against analytic answers) and `python tests/gui_flow.py`, `python tests/gui_contact.py`, `python tests/gui_joints.py`, `python tests/gui_profiles.py`, `python tests/gui_events.py` (real mouse and key events in a visible window; screenshots in `_shots/`).
The solver sits behind `motion.engine.Engine`, so another engine can replace it.

Crashes and errors are written to `motion.log` in this folder.
