"""GUI test with real mouse and key events: distance mate with a motor, motor that follows a result, plot properties. Run as a script: python tests/gui_mates.py"""
import json, math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, SHOTS, fails
from motion.scene import GROUND, ForceDef, JointDef, MotorDef, Scene, load_defaults
DEF = os.path.join(SHOTS, "mates_defaults.json"); os.environ["MOTION_SETTINGS"] = DEF; os.path.exists(DEF) and os.remove(DEF)

def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])
def tick(b): click(b, QPoint(8, b.height() // 2))


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500); win.open_step(path=os.path.join(ROOT, "samples", "geneva.step")); pump(300); sc = win.project.scene; m = np.round(np.array(sc.part("wheel").com) * 1e3, 4)
    sc.joints = [JointDef("turn", "revolute", GROUND, "crank", [0, 0, 0], [0, 0, 1], MotorDef("oscillating", dict(amplitude=.5, freq_hz=1.0))), JointDef("slide", "prismatic", GROUND, "wheel", (m / 1e3).tolist(), [0, 1, 0])]; sc.forces = [ForceDef("g", "gravity", {"g": [0, -9.80665, 0]})]; win._refresh_tree()
    node = lambda t: win.tree.findItems(t, Qt.MatchContains | Qt.MatchRecursive)[0]
    def solve(): win.project.result = None; n = len(win.errors); type_into(win.t_end, "1"); type_into(win.dt, "0.01"); tool(win, "act_solve"); check(wait(lambda: win.project.result is not None or len(win.errors) > n, 90) and len(win.errors) == n, f"solved {win.errors[n:]}"); return win.project.result
    def dist(d):
        d.name.setText("rope"); choose(d.kind, "distance"); choose(d.b, "wheel"); [type_into(s, repr(float(v))) for w, P in ((d.point, m + [0, 100, 0]), (d.point2, m)) for s, v in zip(w.s, P)]; check(d.mbox.isEnabled(), "distance mate takes a motor"); click(d.mbox, QPoint(20, 10)); check(d.mbox.isChecked(), "motor switched on"); choose(d.mkind, "oscillating")
        check(d.p_amp.suffix().strip() == "mm", "motor values in mm"); type_into(d.p_amp, "20"); type_into(d.p_freq, "1"); shot(d, "m_distance"); ok(d)
    run_dialog(dist, lambda: tool(win, "act_add_joint")); r = solve(); i = r.body("wheel"); y = (r.r[:, i, 1] - r.r[0, i, 1]) * 1e3; check(np.allclose(y, -20 * np.sin(2 * math.pi * r.t), atol=1e-5), f"part hangs lower as the distance grows: {y[25]:.4f} mm")
    choose(win.cat, "Forces"); choose(win.item, "Motor force / torque") if win.item.findText("Motor force / torque") >= 0 else None; names = [win.item.itemText(k) for k in range(win.item.count())]; check(any("otor" in n for n in names), f"motor results offered {names}")
    def follow(d):
        choose(d.mkind, "expression"); choose(d.quant, "displacement"); d.prof.expr.clear(); click(d.prof.expr); d.prof.expr.insert("0.001*"); k = d.prof.res.findText("turn.angle"); check(k > 0 and d.prof.res.isVisible(), "results offered for the motor"); d.prof.res.setCurrentIndex(k); d.prof.res.activated.emit(k)
        check(d.prof.expr.text() == "0.001*{turn.angle}" and "time constant" in d.unit_lbl.text(), f"expression {d.prof.expr.text()}"); shot(d, "m_follow"); ok(d)
    run_dialog(follow, lambda: win.edit_item(node("rope: distance"))); r = solve(); y = (r.r[:, i, 1] - r.r[0, i, 1]) * 1e3; want = -math.degrees(.5) * np.sin(2 * math.pi * (r.t - .002)); check(np.allclose(y[5:], want[5:], atol=.02), f"mate follows the angle of the crank, 1 mm per degree: {y[25]:.3f} mm")

    # plot properties
    choose(win.cat, "Displacement / Velocity / Acceleration") if win.cat.findText("Displacement / Velocity / Acceleration") >= 0 else None; choose(win.target, "wheel"); choose(win.comp, "Y"); click(win.findChild(W.QPushButton, "plot_add")); check(len(win.curves) == 1, "curve added"); b = win.findChild(W.QPushButton, "plot_properties"); win.plot_scroll.ensureWidgetVisible(b); pump(100)
    P = lambda d, n: d.findChild(W.QWidget, "pp_" + n)
    def props(d):
        check(not P(d, "decimals").isVisible() and not P(d, "xlim0").isEnabled(), "only what applies is shown"); type_line(P(d, "title"), "Wheel height"); type_line(P(d, "ylabel"), "Height in mm"); tick(P(d, "xlim")); type_into(P(d, "xlim0"), "0.8"); type_into(P(d, "xlim1"), "0.2"); ok(d); check(d.isVisible() and "above" in d.err.text(), "wrong range refused")
        type_into(P(d, "xlim0"), "0.2"); type_into(P(d, "xlim1"), "0.8"); type_into(P(d, "size"), "12"); type_into(P(d, "width"), "3"); choose(P(d, "legend"), "lower left"); choose(P(d, "numbers"), "decimals"); type_into(P(d, "decimals"), "1"); choose(P(d, "theme"), "light"); tick(P(d, "grid")); tick(P(d, "marker")); tick(P(d, "default")); shot(d, "m_props"); ok(d)
    def type_line(w, t): click(w); from_ = w; from_.selectAll(); from PySide6.QtTest import QTest; QTest.keyClicks(w, t)
    run_dialog(props, lambda: click(b)); ax = win.ax; win.canvas.draw(); L = ax.lines[0]
    check(ax.get_title() == "Wheel height" and ax.get_ylabel() == "Height in mm" and ax.get_xlabel() == "Time (s)" and np.allclose(ax.get_xlim(), (.2, .8)), "titles and range"); check(L.get_linewidth() == 3 and ax.get_legend() is not None and ax.xaxis.label.get_fontsize() == 12 and not ax.xaxis.get_gridlines()[0].get_visible(), "thickness, text size, no grid")
    check([t.get_text() for t in ax.get_xticklabels()][1].count(".") == 1 and len([t.get_text() for t in ax.get_xticklabels()][1].split(".")[1]) == 1, f"numbers with one decimal {[t.get_text() for t in ax.get_xticklabels()]}"); check(win.fig.get_facecolor()[0] == 1.0 and not win._cursor.get_visible(), "light background, no time mark"); shot(win, "m_plot")
    win.set_frame(50); solve(); check(win.ax.get_title() == "Wheel height" and np.allclose(win.ax.get_xlim(), (.2, .8)), "kept after solving again"); check(Scene.from_json(sc.to_json()).settings["plot"]["title"] == "Wheel height", "kept in the study file")
    q = load_defaults()["plot"]; check(q["theme"] == "light" and q["width"] == 3 and "title" not in q and "xlim" not in q, "defaults without title and range")
    run_dialog(lambda d: (choose(P(d, "theme"), "dark"), choose(P(d, "legend"), "none"), tick(P(d, "xlim")), ok(d)), lambda: click(b)); check(win.ax.get_legend() is None and win.ax.get_xlim()[1] > .9, "legend off, range automatic again")
    # second vertical axis and font
    check(win.ax2 is None, "one vertical axis so far"); from PySide6.QtTest import QTest
    choose(win.item, "Position of point"); choose(win.target, "wheel"); choose(win.comp, "X"); c = win.findChild(W.QCheckBox, "plot_right"); win.plot_scroll.ensureWidgetVisible(c); pump(100); tick(c); a = win.findChild(W.QPushButton, "plot_add"); win.plot_scroll.ensureWidgetVisible(a); pump(100); click(a)
    data = lambda ax: [l for l in ax.lines if len(l.get_xdata()) > 2]; check(win.ax2 is not None and len(data(win.ax)) == 1 and len(data(win.ax2)) == 1 and np.allclose(data(win.ax2)[0].get_ydata(), win.curves[1][2]) and data(win.ax)[0].get_color() != data(win.ax2)[0].get_color(), "second curve on the right-hand axis in another colour")
    def right(d):
        l = P(d, "curves"); check([l.item(k).checkState() == Qt.Checked for k in range(l.count())] == [False, True], "list shows which curve is on the right"); type_line(P(d, "ylabel2"), "Sideways in mm"); choose(P(d, "font"), "Arial"); choose(P(d, "legend"), "upper right"); tick(P(d, "ylim2")); type_into(P(d, "ylim20"), "-500"); type_into(P(d, "ylim21"), "700"); shot(d, "m_right"); ok(d)
    win.plot_scroll.ensureWidgetVisible(b); pump(100); run_dialog(right, lambda: click(b)); win.canvas.draw(); T = [t.get_text() for t in win.ax2.get_legend().get_texts()]
    check(win.ax2.get_ylabel() == "Sideways in mm" and np.allclose(win.ax2.get_ylim(), (-500, 700)) and len(T) == 2 and T[1].endswith("[right]") and win.ax2.yaxis.get_ticks_position() == "right", f"title, range and legend of the right-hand axis {T}")
    check(all(t.get_fontfamily() == ["Arial"] for t in (win.ax.xaxis.label, win.ax.yaxis.label, win.ax.title, win.ax.get_xticklabels()[0], win.ax2.get_yticklabels()[0], win.ax2.get_legend().get_texts()[0])), "font used everywhere"); shot(win, "m_two_axes"); check([s["right"] for s in Scene.from_json(sc.to_json()).curves] == [False, True], "kept in the study file")
    def back(d): l = P(d, "curves"); r = l.visualItemRect(l.item(1)); QTest.mouseClick(l.viewport(), Qt.LeftButton, pos=QPoint(r.left() + 10, r.center().y())); ok(d)
    run_dialog(back, lambda: click(b)); check(win.ax2 is None and len(data(win.ax)) == 2, "back to one axis"); check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
