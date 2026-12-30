"""GUI test with real mouse and key events: contact between two curves (Geneva drive, outlines picked in the 3D view) and curves that always touch (cam and follower).
Run as a script: python tests/gui_curves.py"""
import math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, SHOTS, fails, click_face
from motion.scene import GROUND, ForceDef, JointDef, MotorDef

def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])
def points(path, P): np.savetxt(path, np.asarray(P) * 1e3, delimiter=",", fmt="%.9f"); return path


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "geneva.step")); pump(300); sc = win.project.scene; d = .05 * math.sqrt(2); node = lambda t: win.tree.findItems(t, Qt.MatchContains | Qt.MatchRecursive)
    sc.joints = [JointDef("h", "revolute", GROUND, "crank", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": 2 * math.pi})), JointDef("w", "revolute", GROUND, "wheel", [d, 0, 0], [0, 0, 1])]; win._refresh_tree(); win.plotter.view_xy(); win.plotter.reset_camera(); pump(200)

    def solve(t, dt):
        win.project.result = None; type_into(win.t_end, t); type_into(win.dt, dt); tool(win, "act_solve"); check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); return win.project.result
    def contact(c):
        check(not c.cu[0].isVisible(), "solid contact is the standard"); choose(c.what, "Two curves in a plane"); check(c.cu[0].isVisible() and not c.sa.isVisible() and not c.two.isVisible(), "curves asked for instead of parts"); ok(c); check(c.isVisible() and "two curves" in c.err.text(), "missing curves refused in the dialog")
        for k, part, pred in ((0, "crank", lambda f: f.kind == "plane" and np.allclose(f.point, [-.05, 0, .008], atol=1e-5)), (1, "wheel", lambda f: f.kind == "plane" and abs(f.point[2] - .008) < 1e-5)):
            click(c.findChild(W.QPushButton, f"ccurve{k + 1}_outline")); check(not c.isVisible(), "dialog hid for picking"); check(click_face(win, part, pred), f"clicked a flat face of {part}"); pump(200); check(c.isVisible() and c.cu[k].part.currentText() == part, f"part taken from the click: {part}")
        check("31.416 mm, closed" in c.cu[0].info.text() and "16 pieces" in c.cu[1].info.text(), f"outlines: {c.cu[0].info.text()} / {c.cu[1].info.text()}"); click(c.fric, QPoint(8, c.fric.height() // 2)); check(not c.fric.isChecked(), "no friction"); shot(c, "c_contact"); ok(c)
    run_dialog(contact, lambda: tool(win, "act_add_contact")); check(len(win.paths) == 17, "both curves drawn in the 3D view")
    r = solve("0.7", "0.005"); a = np.degrees(r.joint_motion["w"]); check(abs(a[-1] + 90) < .4 and abs(a[60]) < 1e-6, f"one turn of the crank turns the wheel by a quarter: {a[-1]:.3f} deg"); win.set_frame(100); pump(100)
    check(np.allclose(win.paths["Contact1 (2.1)"].user_matrix, win.actors["wheel"].user_matrix) and abs(win.actors["wheel"].user_matrix[0, 1]) > .3, "curve moves with its part"); shot(win, "c_geneva")
    def again(c): check(c.what.currentIndex() == 1 and c.cu[1].data and "16 pieces" in c.cu[1].info.text() and c.cu[1].part.currentText() == "wheel", "editing shows the curves"); c.cu[1].part.setCurrentText("crank"); ok(c); check("different parts" in c.err.text(), "one part only refused"); click([b for b in c.findChildren(W.QPushButton) if b.text().replace("&", "") == "Cancel"][0])
    run_dialog(again, lambda: win.edit_item(node("Contact1")[0]))

    # cam: eccentric circle on the crank, flat line on the wheel, both from files; the wheel slides instead of turning
    sc.forces = [ForceDef("Gravity", "gravity", {"g": [0, -9.80665, 0]})]; m = sc.part("wheel").com; sc.joints[1] = JointDef("w", "prismatic", GROUND, "wheel", m, [0, 1, 0]); win._refresh_tree(); R, e = .05, .01; t = np.linspace(0, 2 * math.pi, 121)
    f1 = points(os.path.join(SHOTS, "cam.csv"), np.array([e + R * np.cos(t), R * np.sin(t), 0 * t]).T); f2 = points(os.path.join(SHOTS, "flat.csv"), [[-.1, R, .02], [.1, R, .02]]); f3 = points(os.path.join(SHOTS, "wrong.csv"), [[-.1, R, .02], [.1, R, .05]])
    def cam(j):
        j.name.setText("cam"); choose(j.kind, "curve"); choose(j.a, "crank"); choose(j.b, "wheel"); check(j.c1.isVisible() and j.c2.isVisible() and not j.point.isVisible() and not j.mbox.isEnabled(), "a curve for each part, no point, no motor"); ok(j); check("choose a curve on each part" in j.err.text(), "missing curves refused")
        for c, f in ((1, f1), (2, f3)): W.QFileDialog.getOpenFileName = staticmethod(lambda *a, f=f, **k: (f, "")); click(j.findChild(W.QPushButton, f"curve{c}_file"))
        ok(j); check(j.isVisible() and "parallel" in j.err.text(), f"curves in different directions refused: {j.err.text()}"); W.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (f2, "")); click(j.findChild(W.QPushButton, "curve2_file")); check("closed" in j.c1.info.text() and "open" in j.c2.info.text(), "closed and open recognised"); shot(j, "c_joint"); ok(j)
    run_dialog(cam, lambda: tool(win, "act_add_joint")); check(bool(node("cam: curve crank - wheel")) and len(win.paths) == 2, "in the tree and drawn"); r = solve("1", "0.01"); y = r.r[:, r.body("wheel"), 1] - m[1]; a = 2 * math.pi * r.t
    check(np.allclose(y, e * np.sin(a), atol=1e-6), "follower lift = e sin(a)"); k = r.joint_names.index("cam"); F = sc.part("wheel").mass * (9.80665 - e * 4 * math.pi**2 * np.sin(a)); check(np.allclose(r.joint_force[:, k, 1], F, rtol=1e-4), f"cam force carries weight and inertia: {F.min():.3f} to {F.max():.3f} N")
    choose(win.cat, "Forces"); choose(win.item, "Reaction force"); choose(win.target, "cam"); choose(win.comp, "Y"); click(win.findChild(W.QPushButton, "plot_add")); check(np.allclose(win.curves[-1][2], F, rtol=1e-4), "and can be plotted")
    def edit(j): check(j.kind.currentText() == "curve" and j.c1.data["closed"] and len(j.c2.data["pieces"][0]) == 2, "editing shows both curves"); ok(j)
    run_dialog(edit, lambda: win.edit_item(node("cam: curve")[0])); check(sc.joints[2].path["closed"] and sc.joints[2].path2 is not None, "unchanged after editing"); shot(win, "c_cam"); check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
