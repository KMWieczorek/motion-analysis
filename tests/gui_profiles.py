"""GUI test with real mouse and key events: motor and force profiles, reflected load. Run as a script."""
import os, sys, tempfile
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, fails
from gui_joints import ok


TMP = tempfile.mkdtemp(); os.environ["MOTION_SEGMENTS"] = os.path.join(TMP, "SegmentTypes.txt")          # never the user's own file


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene
    for n in ("rod",): sc.part(n).fixed = True
    cell = lambda s, i, j: s.t.cellWidget(i, j)
    def motor(d):
        d.name.setText("spin"); choose(d.kind, "revolute"); choose(d.b, "crank"); click(d.mbox, QPoint(12, 8))
        check([d.mkind.itemText(i) for i in range(d.mkind.count())] == ["constant", "oscillating", "distance", "segments", "data", "expression"], "all motor profiles offered")
        choose(d.mkind, "segments"); choose(d.quant, "velocity"); s = d.prof.seg; check(s.isVisible() and not d.prof.cycle.isVisible() and "deg/s" in d.unit_lbl.text(), "segment table shown with its unit")
        type_into(cell(s, 0, 0), "0.2"); type_into(cell(s, 0, 1), "360"); click(s.add); type_into(cell(s, 1, 0), "0.1"); ok(d)
        check(d.isVisible() and "later" in d.err.text(), "segment ending before it starts refused inside the dialog")
        type_into(cell(s, 1, 0), "0.4"); check(d.err.text() == "", "message clears after the correction"); type_into(cell(s, 1, 1), "360"); choose(cell(s, 1, 2), "Linear"); d.grab().save(os.path.join(G.SHOTS, "p_motor.png")); ok(d)
    run_dialog(motor, lambda: tool(win, "act_add_joint"))
    check(sc.joints[0].motor.kind == "segments" and abs(sc.joints[0].motor.params["rows"][0][1] - 2 * np.pi) < 1e-9, "speed stored in rad/s")
    def slide(d): d.name.setText("slide"); choose(d.kind, "prismatic"); choose(d.b, "piston"); [type_into(s, v) for s, v in zip(d.axis.s, ("1", "0", "0"))]; ok(d)
    run_dialog(slide, lambda: tool(win, "act_add_joint"))
    def force(d):
        choose(d.part, "piston"); check(d.mag.isVisible() and not d.v["final"].isVisible(), "constant force first")
        for k in ("harmonic", "segments", "data", "expression"): choose(d.prof, k); pump(40); d.grab().save(os.path.join(G.SHOTS, f"p_f_{k}.png"))
        choose(d.prof, "step"); type_into(d.v["final"], "8"); type_into(d.v["start"], "0.1"); type_into(d.v["end"], "0.3"); d.grab().save(os.path.join(G.SHOTS, "p_f_step.png")); ok(d)
    run_dialog(force, lambda: tool(win, "act_add_force"))
    type_into(win.t_end, "0.5"); type_into(win.dt, "0.01"); tool(win, "act_solve")
    check(wait(lambda: win.project.result is not None or win.errors, 60) and not win.errors, f"solved {win.errors}"); r = win.project.result
    check(np.allclose(np.degrees(r.w[-1, r.body("crank"), 2]), 360, atol=1e-6) and np.isclose(r.joint_motion["spin"][-1], np.radians(36 + 108), atol=1e-8), "motor follows the speed segments")
    check(np.isclose(r.v[-1, r.body("piston"), 0] * sc.part("piston").mass, 8 * 0.2 / 2 + 8 * 0.2, rtol=1e-6), "step force gives the right momentum")
    choose(win.cat, "Motor sizing"); check(win.item.currentText().startswith("Reflected") and win.target.currentText() == "spin", "reflected load can be plotted"); click(win.findChild(W.QPushButton, "plot_add"))
    c = sc.part("crank"); J = c.inertia[2][2] + c.mass * (c.com[0]**2 + c.com[1]**2); check(np.allclose(win.curves[0][2], J), f"reflected inertia equals the crank's, {J:.4g} kg m2"); shot(win, "p_plot")
    f = sc.forces[0]; k0 = dict(f.params["magnitude"])                                       # open again: nothing may change
    j0 = sc.joints[0].motor
    from motion.dialogs import ForceDialog, JointDialog
    check(ForceDialog(win, ["piston"], f).result().params["magnitude"] == k0, "force dialog reopens with the same values")
    j = JointDialog(win, [p.name for p in sc.parts], sc.joints[0]).result().motor; check(j.kind == j0.kind and np.allclose([x[:2] for x in j.params["rows"]], [x[:2] for x in j0.params["rows"]]), "joint dialog reopens with the same values")
    f = os.path.join(TMP, "theirs.txt"); open(f, "w").write('\'my file\nSegmentType("Slow end", x, x1, y1, x2, y2)\n  z = (x-x1)/(x2-x1);\n  return y1+(y2-y1)*sin(90D*z);\nendSegmentType\n')
    def shapes(e):
        click(e.findChild(W.QPushButton, "segtypes_example")); check("Usable: My rise" in e.err.text(), "example inserted and usable"); e.add(f); check("My rise, Slow end" in e.err.text(), "SegmentTypes.txt added")
        t = e.text.toPlainText(); e.text.setPlainText(t.replace("*sin(90D*z);", "*sin(90D*zz);")); ok(e); check(e.isVisible() and "line 11: unknown name 'zz'" in e.err.text(), e.err.text()); e.text.setPlainText(t); e.grab().save(os.path.join(G.SHOTS, "p_shapes.png")); ok(e)
    def again(d):
        s = d.prof.seg; run_dialog(shapes, lambda: click(s.own)); check(cell(s, 0, 2).currentText() == "Cubic" and cell(s, 1, 2).currentText() == "Linear", "chosen shapes stay")
        choose(d.quant, "displacement"); type_into(cell(s, 0, 1), "90"); choose(cell(s, 0, 2), "My rise (User)"); type_into(cell(s, 1, 1), "120"); choose(cell(s, 1, 2), "Slow end (User)"); d.grab().save(os.path.join(G.SHOTS, "p_own.png")); ok(d)
    run_dialog(again, lambda: win.edit_item(win.tree.findItems("spin", Qt.MatchContains | Qt.MatchRecursive)[0])); p = sc.joints[0].motor.params; check(set(p["types"]) == {"My rise", "Slow end"}, "study keeps the definitions")
    os.remove(os.environ["MOTION_SEGMENTS"]); win.project.result = None; tool(win, "act_solve"); check(wait(lambda: win.project.result is not None or win.errors, 60) and not win.errors, f"solved without the file {win.errors}"); r = win.project.result; a = np.degrees(r.joint_motion["spin"])
    check(np.allclose([a[5], a[10], a[20], a[30], a[-1]], [90 * (.25 - 1 / 2 / np.pi), 45, 90, 90 + 30 * np.sin(np.pi / 4), 120], atol=1e-6), "motor follows the own shapes")
    j = JointDialog(win, [p.name for p in sc.parts], sc.joints[0]).result().motor; check(j.params["rows"][0][2] == "My rise (User)" and j.params["types"] == p["types"], "editing keeps the shapes without the file")
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception as ex:
        import traceback; traceback.print_exc(); fails.append(repr(ex))
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True); os._exit(1 if fails else 0)
