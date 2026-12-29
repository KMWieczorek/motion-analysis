"""GUI test with real mouse and key events: joint friction. Run as a script."""
import math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, fails
from gui_joints import ok


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene
    def pin(d):
        d.name.setText("pin"); choose(d.kind, "revolute"); choose(d.b, "crank"); [type_into(s, v) for s, v in zip(d.axis.s, ("0", "0", "1"))]
        click(d.fric, QPoint(12, 8)); w = d.fric.w; check(d.fric.isChecked() and w["radius"].isVisible() and w["thrust_radius"].isVisible() and not w["width"].isVisible(), "friction switched on by mouse; a hinge asks for radius, length and axial face")
        choose(d.kind, "prismatic"); check(w["width"].isVisible() and not w["radius"].isVisible(), "a slide asks for guide length and width"); choose(d.kind, "universal"); check(w["radius"].isVisible() and w["length"].isVisible(), "a universal joint asks for pin radius and length"); choose(d.kind, "parallel"); check(not d.fric.isVisible(), "no friction offered for a parallel joint"); choose(d.kind, "revolute")
        click(d.mbox, QPoint(12, 8)); type_into(d.p_speed, "60"); type_into(d.fric.mu, "0.2"); type_into(w["radius"], "0"); ok(d); check(d.isVisible() and "radius" in d.err.text(), f"radius 0 refused in the dialog: {d.err.text()}")
        type_into(w["radius"], "8"); type_into(w["length"], "30"); type_into(w["thrust_radius"], "10"); pump(50); d.grab().save(os.path.join(G.SHOTS, "f_dialog.png")); ok(d)
    run_dialog(pin, lambda: tool(win, "act_add_joint")); f = sc.joints[0].friction; check(f and np.allclose([f["mu"], f["radius"], f["length"], f["thrust_radius"]], [0.2, 0.008, 0.03, 0.01]), f"stored in SI units {f}")
    from motion.dialogs import JointDialog
    check(JointDialog(win, win._names(), sc.joints[0]).result().friction == f and "friction 0.2" in win.tree.topLevelItem(1).child(0).text(0), "reopens with the same values, shown in the tree")
    from motion.scene import ForceDef
    sc.forces.append(ForceDef("gravity", "gravity", {"g": [0, 0, -9.80665]})); sc.part("rod").fixed = sc.part("piston").fixed = True
    type_into(win.t_end, "0.5"); type_into(win.dt, "0.01"); tool(win, "act_solve"); check(wait(lambda: win.project.result is not None or win.errors, 60) and not win.errors, f"solved {win.errors}"); r = win.project.result
    choose(win.cat, "Forces"); choose(win.item, "Joint friction moment"); check(win.target.currentText() == "pin", "friction joint offered as target"); choose(win.comp, "Z"); click(win.findChild(W.QPushButton, "plot_add"))
    m = sc.part("crank").mass; c = np.array(sc.part("crank").com) - sc.joints[0].point; w = 2 * math.pi; Fr = m * w * w * np.hypot(c[0], c[1]); W_ = m * 9.80665
    # hinge load: axial W, radial centripetal force at height c_z, tilting moment of the weight
    M = np.cross([c[0], c[1], c[2]], [m * -w * w * c[0], m * -w * w * c[1], W_]); I = np.array(sc.part("crank").inertia); wv = np.array([0, 0, w]); M = M + np.cross(wv, I @ wv); F = -m * w * w * c[:2]
    e = np.array([-M[1], M[0]]) / 0.03; T = 0.2 * (0.008 * (np.linalg.norm(F / 2 + e) + np.linalg.norm(F / 2 - e)) + 0.01 * W_); y = win.curves[-1][2]
    check(np.allclose(y[2:-2], -T, rtol=1e-4), f"plotted friction moment {y[5]:.6f} = -{T:.6f} N m, against the rotation"); check(np.allclose(r.motor_effort["pin"][2:-2], T, rtol=1e-4), "motor supplies it")
    shot(win, "f_plot"); check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception as ex:
        import traceback; traceback.print_exc(); fails.append(repr(ex))
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True); os._exit(1 if fails else 0)
