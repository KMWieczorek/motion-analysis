"""GUI test with real mouse and key events: acceleration servo, event chart and table export, study settings, units, motion shown while solving.
Run as a script: python tests/gui_settings.py"""
import csv, json, math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, SHOTS, fails
from motion.scene import GROUND, ForceDef, JointDef, MotorDef, SensorDef

DEF = os.path.join(SHOTS, "test_defaults.json"); os.environ["MOTION_SETTINGS"] = DEF
if os.path.exists(DEF): os.remove(DEF)
def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500); step = os.path.join(ROOT, "samples", "slider_crank.step")
    win.open_step(path=step); pump(300); sc = win.project.scene
    sc.joints = [JointDef("h", "revolute", GROUND, "crank", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": 1.0})), JointDef("s", "prismatic", GROUND, "piston", [0, 0, 0], [1, 0, 0], MotorDef("constant", {"speed": .01}))]; sc.part("rod").fixed = True; sc.forces = [ForceDef("Gravity", "gravity", {"g": [0, -9.80665, 0]})]; win._refresh_tree()
    hid = [a.text() for a in win.menu_actions if not any(t.widgetForAction(a) and t.widgetForAction(a).isVisible() for t in win.findChildren(W.QToolBar))]; check(not hid, f"every toolbar button is visible {hid}")
    big = win.size()
    for x in (1200, 1000): win.resize(x, 800); pump(250); hid = [a.text() for a in win.menu_actions if not any(t.widgetForAction(a) and t.widgetForAction(a).isVisible() for t in win.bars)]; check(win.width() == x and not hid, f"every toolbar button is visible in a window {x} wide {hid}")
    win.resize(big); pump(250)

    def servo(d):
        d.name.setText("spin up"); d.descr.setText("servo, rotary"); type_into(d.at, "0.2"); choose(d.ac, "Motor"); choose(d.tg, "h"); choose(d.op, "accelerate to"); check(d.v.suffix() == " deg/s²" and d.dur.isVisible() and "acceleration goes" in d.note.text(), "acceleration in deg/s², with a duration and a hint")
        type_into(d.v, "360"); type_into(d.dur, "0.1"); choose(d.shape, "Linear"); shot(d, "e_servo"); ok(d)
    run_dialog(servo, lambda: tool(win, "act_add_event"))
    def lin(d):
        d.name.setText("brake"); choose(d.tr, "Another event"); choose(d.when, "ends"); type_into(d.delay, "0.1"); choose(d.ac, "Motor"); choose(d.tg, "s"); choose(d.op, "accelerate to"); check(d.v.suffix() == " mm/s²", "slide: mm/s²"); type_into(d.v, "-20"); type_into(d.dur, "0"); ok(d)
    run_dialog(lin, lambda: tool(win, "act_add_event")); a = sc.events; check(math.isclose(a[0].action["value"], 2 * math.pi) and math.isclose(a[1].action["value"], -.02) and a[0].note == "servo, rotary", "values stored in SI units")
    run_dialog(lambda d: (d.name.setText("never"), choose(d.tr, "Joint reaches an angle or travel"), choose(d.joint, "h"), type_into(d.val, "9000"), choose(d.ac, "Stop the study"), ok(d)), lambda: tool(win, "act_add_event"))
    tool(win, "act_event_chart"); c = win.chart; check(c.isVisible() and c.table.rowCount() == 3 and not c.bars and "Solve" in c.msg.text(), "chart opens before a run, without times")

    moved = []; show = win._show_poses; win._show_poses = lambda P: (moved.append(P["crank"][0, 1]), show(P))[1]
    def solve(t, dt):
        win.project.result = None; type_into(win.t_end, t); type_into(win.dt, dt); tool(win, "act_solve"); check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); pump(100); return win.project.result
    r = solve("1", "0.01"); al = r.alpha[:, r.body("crank"), 2]; ax = r.a[:, r.body("piston"), 0]; check(np.allclose(al[[10, 25, 60]], [0, math.pi, 2 * math.pi], atol=1e-6) and np.allclose(ax[[30, 60]], [0, -.02], atol=1e-8), "servo accelerations in the result")
    T = lambda i, k: c.table.item(i, [c.table.horizontalHeaderItem(j).text() for j in range(c.table.columnCount())].index(k)).text()
    check(T(0, "Start (s)") == "0.2000" and T(0, "End (s)") == "0.3000" and T(1, "Start (s)") == "0.4000" and T(1, "Condition") == "Task end" and T(0, "Value") == "360 deg/s²" and T(2, "Start (s)") == "" and T(2, "Condition") == ">= 9000 deg", "table follows the run"); check("never" in c.msg.text() and len(c.bars) == 2 and np.allclose(c.bars[0][1:], (.2, .3)), "chart bars and the event that did not happen"); c.raise_(); shot(c, "e_chart")
    def rename(d): d.name.setText("ramp"); ok(d)
    def dbl(): p = c.table.visualItemRect(c.table.item(0, 0)).center(); QTest.mouseClick(c.table.viewport(), Qt.LeftButton, Qt.NoModifier, p); QTest.mouseDClick(c.table.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    run_dialog(rename, dbl); check(T(0, "Name") == "ramp" and T(1, "Trigger") == "ramp", "edited by double-click, the other event follows")
    solve("1", "0.01"); p = os.path.join(SHOTS, "events.csv"); W.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (p, "")); click(c.findChild(W.QPushButton, "event_export")); rows = list(csv.DictReader(open(p, encoding="utf-8-sig"))); check(len(rows) == 3 and rows[0]["Name"] == "ramp" and float(rows[0]["Start (s)"]) == .2 and rows[0]["Description"] == "servo, rotary" and rows[2]["Start (s)"] == "", f"table exported {rows[0]}")
    click(c.findChild(W.QPushButton, "event_close")); check(not c.isVisible(), "chart closed")

    add = win.findChild(W.QPushButton, "plot_add"); choose(win.cat, "Displacement / Velocity / Acceleration"); choose(win.item, "Position of point"); choose(win.target, "piston"); choose(win.comp, "X"); click(add); y = win.curves[0][2].copy(); choose(win.item, "Angular velocity"); choose(win.target, "crank"); choose(win.comp, "Z"); click(add); w = win.curves[1][2].copy()
    sc.sensors = [SensorDef("s", sc.curves[0], "largest", 0, "above", 25.4, 0)]; win._sensors_changed()
    def sett(d):
        check(d.acc.currentText() == "normal" and d.live.isChecked(), "settings start with the normal values"); choose(d.acc, "high"); type_into(d.mesh, "0.05"); check(d.precise.isChecked(), "precise contact is on at first"); click(d.precise, QPoint(8, d.precise.height() // 2)); check(not d.precise.isChecked(), "precise contact switched off by mouse"); choose(d.u["length"], "in"); choose(d.u["angular speed"], "rpm"); click(d.keep, QPoint(8, d.keep.height() // 2)); check(d.keep.isChecked(), "kept as defaults"); shot(d, "e_settings"); ok(d)
    run_dialog(sett, lambda: tool(win, "act_settings")); check(np.allclose(win.curves[0][2] * 25.4, y) and win.curves[0][0].endswith("(in)") and np.allclose(win.curves[1][2] * math.pi / 30, w) and win.curves[1][0].endswith("(rpm)"), "plots in inch and rpm")
    check(math.isclose(sc.sensors[0].low, 1.0), f"sensor limit converted: {sc.sensors[0].low} in"); check(sc.settings["accuracy"] == "high" and sc.settings["mesh_tol"] == .05 and sc.settings["precise"] is False and json.load(open(DEF, encoding="utf-8"))["accuracy"] == "high", "settings stored, defaults written"); shot(win, "e_units")

    moved.clear(); solve("3", "0.001"); check(len(moved) > 2 and len(set(np.round(moved, 6))) > 2, f"parts moved on screen while solving ({len(moved)} pictures)"); check(np.allclose(win.actors["crank"].user_matrix, np.eye(4)), "back at the start pose afterwards")
    run_dialog(lambda d: (click(d.live, QPoint(8, d.live.height() // 2)), ok(d)), lambda: tool(win, "act_settings")); moved.clear(); solve("1", "0.005"); check(not moved, "no pictures when switched off")
    win.open_step(path=step); pump(300); check(win.project.scene.settings["units"]["length"] == "in" and win.project.scene.settings["accuracy"] == "high", "a new study starts with the saved defaults"); os.remove(DEF); check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
