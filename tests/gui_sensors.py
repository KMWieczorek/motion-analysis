"""GUI test with real mouse and key events: own coordinate systems, plots against another result, sensors with alerts, arrows of every kind.
Run as a script: python tests/gui_sensors.py"""
import math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, SHOTS, fails, click_face
from motion.scene import GROUND, ForceDef, JointDef, MotorDef

KIN = "Displacement / Velocity / Acceleration"
def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])
def pick(box, text): n = box.findText(text); check(n >= 0, f"'{text}' offered"); box.setCurrentIndex(n); box.activated.emit(n); pump(50)


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene; w = 2 * math.pi
    sc.joints = [JointDef("h", "revolute", GROUND, "crank", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": w}))]; sc.part("rod").fixed = sc.part("piston").fixed = True; sc.forces = [ForceDef("Gravity", "gravity", {"g": [0, -9.80665, 0]})]; win._refresh_tree()
    hid = [a.text() for a in win.menu_actions if not any(b.isVisible() for b in a.associatedObjects() if isinstance(b, W.QToolButton)) and not any(t.widgetForAction(a) and t.widgetForAction(a).isVisible() for t in win.findChildren(W.QToolBar))]; check(not hid, f"every toolbar button is visible {hid}")
    add = win.findChild(W.QPushButton, "plot_add"); node = lambda t: win.tree.findItems(t, Qt.MatchContains | Qt.MatchRecursive)

    def solve(t="1", dt="0.01"):
        win.project.result = None; type_into(win.t_end, t); type_into(win.dt, dt); tool(win, "act_solve")
        check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); return win.project.result
    def show(cat, item, target, comp=None):
        choose(win.cat, cat); choose(win.item, item); choose(win.target, target)
        if comp: choose(win.comp, comp)

    choose(win.cat, KIN); choose(win.item, "Linear acceleration"); check(not win.axes.isVisible(), "no choice of axes while there are no own ones")
    def axes(d):
        d.name.setText("arm"); click(d.findChild(W.QPushButton, "csys_pick")); check(not d.isVisible(), "dialog hid for picking"); check(click_face(win, "crank", lambda f: f.kind == "cylinder" and np.linalg.norm(f.point[:2]) < 1e-4), "clicked the crank's hole"); pump(200)
        check(d.isVisible() and d.part.currentText() == "crank" and np.allclose(d.origin.get()[:2], 0, atol=1e-6) and np.allclose(np.abs(d.z.get()), [0, 0, 1]), "origin, Z and part taken from the face"); [type_into(s, v) for s, v in zip(d.z.s, "001")]
        [type_into(s, v) for s, v in zip(d.x.s, "002")]; ok(d); check(d.isVisible() and "along Z" in d.err.text(), "X along Z refused inside the dialog"); [type_into(s, repr(v)) for s, v in zip(d.x.s, (round(math.cos(.5), 6), round(math.sin(.5), 6), 0.))]; shot(d, "s_axes"); ok(d)
    run_dialog(axes, lambda: tool(win, "act_add_csys")); check(len(sc.csys) == 1 and node("arm: on crank"), "coordinate system in the tree")
    r = solve(); i = r.body("crank"); c = np.array(sc.part("crank").com); R = np.hypot(*c[:2]); show(KIN, "Linear acceleration", "crank", "X"); check(win.axes.isVisible(), "choice of axes appears"); choose(win.axes, "arm"); click(add)
    check(np.allclose(win.curves[-1][2], -1e3 * w * w * R, rtol=1e-4) and "in arm" in win.curves[-1][0], f"X along the turning crank: -w^2 r = {win.curves[-1][2][0]:.2f} mm/s^2"); choose(win.axes, win.axes.itemText(0))
    win.clear_curves(); show(KIN, "Position of point", "crank", "X"); click(add); choose(win.comp, "Y"); click(add); check(len(sc.curves) == 2, "curves are kept with the study")
    pick(win.against, "Frame number"); l = [x for x in win.ax.lines if len(x.get_xdata()) == len(r.t)]; check(len(l) == 2 and l[0].get_xdata()[-1] == len(r.t) - 1 and win.ax.get_xlabel() == "Frame number", "plotted against the frame number")
    pick(win.against, win.curves[0][0]); l = [x for x in win.ax.lines if len(x.get_xdata()) == len(r.t)]; check(len(l) == 1 and np.allclose(np.hypot(l[0].get_xdata(), l[0].get_ydata()), 1e3 * R), "Y against X is a circle"); win.set_frame(30); d = win._dots[0][0]
    check(np.allclose([d.get_xdata()[0], d.get_ydata()[0]], r.r[30, i, :2] * 1e3), "marker runs along the curve"); shot(win, "s_xy"); pick(win.against, "Time (s)")

    def sens(d):
        check(d.curve.count() == 2, "both curves offered"); d.name.setText("reach"); pick(d.curve, win.curves[0][0]); pick(d.what, "value at a time"); check(d.at.isVisible() and not d.low.isVisible(), "time asked for"); pick(d.what, "largest"); pick(d.alert, "not between"); check(d.low.isVisible() and d.high.isVisible(), "two limits asked for")
        type_into(d.low, "5"); type_into(d.high, "2"); ok(d); check(d.isVisible() and "above the upper" in d.err.text(), "swapped limits refused"); type_into(d.high, "10"); check("ALERT" in d.now.text(), f"value of the last run shown: {d.now.text()}"); shot(d, "s_sensor"); ok(d)
    run_dialog(sens, lambda: tool(win, "act_add_sensor")); it = node("reach"); check(it and "ALERT" in it[0].text(0) and "ALERT: not between" in win.analysis.text(), f"alert in tree and analysis: {it and it[0].text(0)}")
    r = solve("0.5"); check(len(win.curves) == 2 and win.curves[0][1][-1] == .5 and f"{1e3 * r.r[:, i, 0].max():.6g}" in node("reach")[0].text(0), "curves and sensor follow the new run")
    def edit(d): check(d.high.value() == 10 and d.alert.currentText() == "not between", "editing shows the sensor"); type_into(d.high, "500"); ok(d)
    run_dialog(edit, lambda: win.edit_item(node("reach")[0])); check("ALERT" not in node("reach")[0].text(0), "alert gone with a wider limit"); check("alert" not in win.statusBar().currentMessage(), "alert gone from the status bar"); check(win.plot_scroll.horizontalScrollBar().maximum() == 0, "plot panel needs no sideways scrolling"); shot(win, "s_window")

    def arrows(d):
        check(d.w["reaction force"].isChecked(), "reaction forces chosen at the start"); [click(x, QPoint(8, x.height() // 2)) for n, x in d.w.items() if n != "reaction force"]; check(all(x.isChecked() for x in d.w.values()), "all kinds ticked"); type_into(d.size, "30"); shot(d, "s_arrows"); ok(d)
    run_dialog(arrows, lambda: tool(win, "act_arrows")); win.set_frame(20); A = win.plotter.actors; check(win.a_vec.isChecked() and all(f"rvec_{k}_crank" in A for k in ("displacement", "velocity", "acceleration", "angular velocity")) and "rvec_h" in A and "rvec_reaction moment_h" in A, "arrows of every kind drawn")
    size = .3 * np.linalg.norm(np.ptp(np.concatenate([g.verts for g in win.project.geoms]), axis=0))
    def ends(n): p = A[n].mapper.dataset.points; q = r.r[20, i]; k = np.argmax(np.linalg.norm(p - q, axis=1)); return p[k] - q
    v = r.v[20, i]; check(np.allclose(ends("rvec_velocity_crank"), v / np.linalg.norm(v) * size, atol=1e-5), "velocity arrow: direction and length"); a = r.a[20, i]; check(ends("rvec_acceleration_crank") @ a > 0, "acceleration arrow points to the axis"); win.plotter.view_xy(); win.plotter.reset_camera(); shot(win, "s_view")
    tool(win, "act_vectors"); check(not [n for n in win.plotter.actors if str(n).startswith("rvec_")], "all arrows hidden"); win.delete_item(("csys", "arm")); win.delete_item(("sensor", "reach")); check(not node("reach") and not node("arm: on"), "deleted")
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
