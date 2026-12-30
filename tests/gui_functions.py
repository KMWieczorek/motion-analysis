"""GUI test with real mouse and key events: expressions with results, function files, points from a file, table of material pairs.
Run as a script: python tests/gui_functions.py"""
import math, os, sys, tempfile
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(); os.environ["MOTION_MATERIALS"] = os.path.join(TMP, "materials.json")          # never the user's own table
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, SHOTS, fails


def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])
def pick(box, text): n = box.findText(text); check(n >= 0, f"'{text}' offered"); box.setCurrentIndex(n); box.activated.emit(n); pump(30)
def typed(line, text): line.setFocus(); line.selectAll(); QTest.keyClicks(line, text); pump(30)


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene

    def solve(t="0.2", dt="0.01"):
        win.project.result = None; type_into(win.t_end, t); type_into(win.dt, dt); tool(win, "act_solve")
        check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); return win.project.result

    f = os.path.join(TMP, "a.motionfn"); csv = os.path.join(TMP, "p.csv"); open(csv, "w").write("time;speed\n0;0\n0,1;50\n0,2;50\n")
    def slide(d):
        d.name.setText("s"); choose(d.kind, "prismatic"); choose(d.b, "piston"); [type_into(s, v) for s, v in zip(d.axis.s, "100")]; click(d.fric, QPoint(12, 8)); check(d.fric.mat.isVisible(), "material pair in the joint friction")
        pick(d.fric.mat.box, "Aluminium - Steel (dry)"); check(d.fric.mu.value() == .47, "dynamic coefficient of the pair filled in"); type_into(d.fric.mu, "0.2"); check(d.fric.mat.names() is None, "own value shown as such"); click(d.fric, QPoint(12, 8)); check(not d.fric.isChecked(), "friction off again")
        click(d.mbox, QPoint(12, 8)); choose(d.mkind, "data"); choose(d.quant, "velocity"); d.prof.load_points(csv); choose(d.prof.method, "linear"); check(d.prof.data.toPlainText().splitlines() == ["0, 0", "0.1, 50", "0.2, 50"], "points read from a file with decimal commas")
        d.prof.save_function(f); check(os.path.exists(f), "function saved"); choose(d.mkind, "expression"); d.prof.open_function("x.sldfnc"); check("not published" in d.err.text(), "SolidWorks file refused with the reason"); d.prof.open_function(f)
        check(d.mkind.currentText() == "data" and d.quant.currentText() == "velocity" and "0.1, 50" in d.prof.data.toPlainText(), "function opened again"); shot(d, "f_motor"); ok(d)
    run_dialog(slide, lambda: tool(win, "act_add_joint")); r = solve(); i = r.body("piston"); check(abs(r.v[-1, i, 0] - .05) < 1e-8 and abs(r.r[-1, i, 0] - r.r[0, i, 0] - .0075) < 1e-8, "piston follows the points: 50 mm/s, 7.5 mm"); sc.joint("s").motor = None

    def force(d):
        d.part.setCurrentText("piston"); check(not d.rows.res.isVisible(), "no result list for a constant force"); choose(d.prof, "expression"); check(d.rows.res.isVisible() and d.rows.fun.isVisible(), "lists of functions and results shown")
        typed(d.rows.expr, "-foo(t)"); ok(d); check(d.isVisible() and "unknown function 'foo'" in d.err.text(), "unknown function refused inside the dialog"); typed(d.rows.expr, "-0.5*"); pick(d.rows.fun, "ABS"); QTest.keyClicks(d.rows.expr, "1)*("); pick(d.rows.res, "s.travel"); QTest.keyClicks(d.rows.expr, "-10)")
        check(d.rows.expr.text() == "-0.5*ABS(1)*({s.travel}-10)", d.rows.expr.text()); choose(d.rows.against, "Cycle angle (deg)"); check(not d.rows.res.isVisible() and d.rows.cycle.isVisible(), "cycle angle: time of a cycle shown, results hidden"); choose(d.rows.against, "Time (s)"); shot(d, "f_force"); ok(d)
    run_dialog(force, lambda: tool(win, "act_add_force")); r = solve("0.3", "0.005"); w = math.sqrt(500 / sc.part("piston").mass); x = r.r[:, i, 0] - r.r[0, i, 0]; check(np.allclose(x, .01 * (1 - np.cos(w * r.t)), atol=1e-7), "force from the travel swings the piston about 10 mm as a spring")
    def again(d): check(d.rows.expr.text() == "-0.5*ABS(1)*({s.travel}-10)" and d.rows.res.count() > 5, "editing shows the expression"); d.reject()
    run_dialog(again, lambda: win.edit_item(win.tree.findItems("Force1", Qt.MatchContains | Qt.MatchRecursive)[0]))
    def acc(d):
        have = [d.rows.res.itemText(n) for n in range(d.rows.res.count())]; check(all(x in have for x in ("s.acceleration", "s.force", "s.my", "piston.ax", "piston.alz")) and "s.motor" not in have, "accelerations and joint loads offered, motor force only with a motor")
        typed(d.rows.expr, "2-0.0005*"); pick(d.rows.res, "s.acceleration"); check(d.rows.expr.text() == "2-0.0005*{s.acceleration}", d.rows.expr.text()); shot(d, "f_acceleration"); ok(d)
    run_dialog(acc, lambda: win.edit_item(win.tree.findItems("Force1", Qt.MatchContains | Qt.MatchRecursive)[0])); r = solve(); check(np.allclose(r.a[:, i, 0], 2 / (sc.part("piston").mass + .5), rtol=1e-6), "force against the acceleration acts like 0.5 kg more mass")

    def contact(d):
        [click(d.checks[n], QPoint(8, 8)) for n in ("piston", "ground_rail")]; check(d.mat.isVisible(), "material pair in the contact dialog")
        def table(m):
            n = m.t.rowCount(); check(n == 7 and "SolidWorks" in m.t.item(0, 9).text(), "table with sources shown"); click(m.findChild(W.QPushButton, "material_add")); check(m.t.rowCount() == n + 1, "row added")
            for c, v in ((0, "Rubber"), (1, "Steel (dry)"), (2, "0.8"), (3, "0.9"), (4, "0.6")): m.t.item(n, c).setText(v)
            ok(m); check(m.isVisible() and "dynamic" in m.err.text(), f"wrong row refused: {m.err.text()}"); m.t.item(n, 3).setText("0,7"); shot(m, "f_table"); ok(m)
        run_dialog(table, lambda: click(d.mat.edit)); pick(d.mat.box, "Rubber - Steel (dry)"); check((d.mus.value(), d.mud.value(), d.rest.value()) == (.8, .7, .6), "values of the new pair filled in"); shot(d, "f_contact"); ok(d)
    run_dialog(contact, lambda: tool(win, "act_add_contact")); c = [q for q in sc.forces if q.kind == "contact"][0]; check(c.params["materials"] == ["Rubber", "Steel (dry)"] and c.params["mu_d"] == .7, "contact keeps the pair")
    def redo(d): check(d.mat.names() == ["Rubber", "Steel (dry)"], "editing shows the pair"); type_into(d.mud, "0.5"); check(d.mat.names() is None, "changed value: own values"); d.reject()
    run_dialog(redo, lambda: win.edit_item(win.tree.findItems(c.name, Qt.MatchContains | Qt.MatchRecursive)[0]))
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
