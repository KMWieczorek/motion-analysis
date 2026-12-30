"""GUI test with real mouse events: export to Adams. Run as a script: python tests/gui_adams.py"""
import os, sys
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint
from PySide6.QtGui import QAction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gui_flow import MainWindow, app, check, tool, type_into, pump, shot, ROOT, SHOTS, fails
from motion.scene import GROUND, ForceDef, JointDef, MotorDef


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500); a = win.findChild(QAction, "act_adams"); check(not a.isEnabled(), "no export without a model")
    win.open_step(path=os.path.join(ROOT, "samples", "geneva.step")); pump(300); sc = win.project.scene; sc.joints = [JointDef("h", "revolute", GROUND, "crank", [0, 0, 0], [0, 0, 1], MotorDef("constant", {"speed": 3.0})), JointDef("w", "revolute", GROUND, "wheel", [.0707, 0, 0], [0, 0, 1])]
    sc.forces = [ForceDef("g", "gravity", {"g": [0, 0, -9.80665]}), ForceDef("Touch", "contact", dict(model="rigid", parts=["crank", "wheel"]))]; win._refresh_tree(); type_into(win.t_end, "0.7"); type_into(win.dt, "0.005")
    f = os.path.join(SHOTS, "study.adm"); [os.path.exists(x) and os.remove(x) for x in (f, f[:-3] + "acf")]; W.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ("", "")); tool(win, "act_adams"); check(not os.path.exists(f), "cancel writes nothing")
    W.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (f, "")); tool(win, "act_adams"); t = open(f).read(); c = open(f[:-3] + "acf").read(); check(t.endswith("END\n") and t.count("\nJOINT/") == 2 and "FUNCTION = 3*TIME" in t and "KGRAV = -9.80665" in t, "dataset written"); check("END = 0.7, DTOUT = 0.005" in c, "duration and step of the window in the command file")
    check("Touch" in win.analysis.text() and "LEFT OUT" in win.analysis.text() and "not checked with Adams" in win.analysis.text(), "window says what was left out"); w = next(b.widgetForAction(a) for b in win.findChildren(W.QToolBar) if a in b.actions()); check(w.isVisible() and w.mapTo(win, QPoint(w.width(), 0)).x() <= win.width(), "button is inside the window")
    shot(win, "a_adams"); check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
