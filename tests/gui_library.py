"""GUI test with real mouse and key events: springs drawn in the 3D view and the library of motors, springs and forces.
Run as a script: python tests/gui_library.py"""
import math, os, shutil, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, SHOTS, fails
LIB = os.path.join(SHOTS, "library_test"); os.environ["MOTION_LIBRARY"] = LIB; shutil.rmtree(LIB, ignore_errors=True)
from motion.scene import GROUND, ForceDef, JointDef, MotorDef

def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500); node = lambda t: win.tree.findItems(t, Qt.MatchContains | Qt.MatchRecursive)[0]
    def open_(name, moving): win.open_step(path=os.path.join(ROOT, "samples", name)); pump(300); sc = win.project.scene; b = sc.part(moving); sc.joints = [JointDef("slide", "prismatic", GROUND, moving, b.com, [1, 0, 0]), JointDef("other", "revolute", GROUND, next(p.name for p in sc.parts if not p.fixed and p.name != moving), [0, 0, 0], [0, 0, 1])]; win._refresh_tree(); return sc, b
    def solve(t="0.2"): win.project.result = None; type_into(win.t_end, t); type_into(win.dt, "0.01"); tool(win, "act_solve"); check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); return win.project.result
    sc, b = open_("geneva.step", "wheel"); B = np.array(b.com) * 1e3; A = B + [-80, 0, 30]; B = np.round(B + [0, 0, 30], 3); A = np.round(A, 3)
    def spring(d):
        choose(d.a, GROUND); choose(d.b, "wheel"); [type_into(s, repr(float(v))) for v3, P in ((d.pa, A), (d.pb, B)) for s, v in zip(v3.s, P)]; check(d.draw.isChecked() and abs(d.dd.value() - .2 * np.linalg.norm(B - A)) < 1e-2, f"coil size follows from the length: {d.dd.value():.3f} mm")
        type_into(d.k, "2"); click(d.auto, QPoint(8, d.auto.height() // 2)); type_into(d.l0, "60"); type_into(d.dd, "14"); type_into(d.dw, "20"); ok(d); check(d.isVisible() and "thinner" in d.err.text(), "wire thicker than the coil refused"); type_into(d.dw, "2"); type_into(d.dn, "6"); shot(d, "l_spring"); ok(d)
    run_dialog(spring, lambda: tool(win, "act_add_spring")); M = lambda: win.plotter.renderer.actors["spring_Spring1"].mapper.dataset; check(sc.forces[0].params["display"] == dict(coil_d=.014, coils=6.0, wire_d=.002), f"sizes stored {sc.forces[0].params['display']}")
    R = lambda: np.sqrt(((np.asarray(M().points) * 1e3 - A)[:, 1:]**2).sum(1)).max(); X = lambda: np.asarray(M().points)[:, 0] * 1e3; check(abs(R() - 8) < .1 and X().max() < B[0] + 1.1 and X().min() > A[0] - 1.1, f"coil drawn between the points, outside radius 8 mm: {R():.3f}")
    r = solve(); i = r.body("wheel"); win.set_frame(12); d = (r.r[12, i, 0] - r.r[0, i, 0]) * 1e3; check(d < -1 and abs(X().max() - B[0] - d) < 1.2, f"end of the coil moves with the part by {d:.2f} mm, towards the shorter free length"); win.plotter.view_isometric(); win.plotter.reset_camera(); shot(win, "l_coil"); win.set_frame(0)

    # save by the menu of the tree, with real clicks on the menu
    def add(item, name, again=False):
        it = node(item); win.tree.scrollToItem(it); pump(100); done = []
        def menu():
            q = app.activePopupWidget()
            if q is None: QTimer.singleShot(50, menu); return
            a = [x for x in q.actions() if x.text().startswith("Add to library")][0]; check(a.isVisible(), "menu offers the library"); QTimer.singleShot(300, named); QTest.mouseClick(q, Qt.LeftButton, Qt.NoModifier, q.actionGeometry(a).center())
        def named():
            q = app.activeModalWidget(); e = q.findChild(W.QLineEdit); e.selectAll(); QTest.keyClicks(e, name); QTimer.singleShot(300, asked) if again else done.append(1); ok(q)
        def asked(): q = app.activeModalWidget(); check(q is not None and "already" in q.labelText(), "existing name is asked about"); done.append(1); ok(q)
        QTimer.singleShot(50, menu); win.tree.customContextMenuRequested.emit(win.tree.visualItemRect(it).center()); check(bool(done) and os.path.exists(os.path.join(LIB, name + ".json")), f"'{name}' saved")
    add("Spring1", "Return spring"); add("Spring1", "Return spring", True); sc.joints[0].motor = MotorDef("oscillating", dict(amplitude=.01, freq_hz=5.0, phase=0.0, offset=0.0)); win._refresh_tree(); add("slide: prismatic", "Shaker 5 Hz")

    # another model
    sc, b = open_("slider_crank.step", "piston"); check(not win.springs, "no spring left from the other model")
    def pick(name, then=None):
        def f(d):
            it = d.list.findItems(name, Qt.MatchExactly)[0]; QTest.mouseClick(d.list.viewport(), Qt.LeftButton, Qt.NoModifier, d.list.visualItemRect(it).center()); pump(100)
            if then: then(d)
        return f
    def second(want, drive):
        def go():
            d = app.activeModalWidget()
            if d is None or d.objectName() != want: QTimer.singleShot(50, go); return
            drive(d)
        return go
    def use(drive, want, extra=None):
        def f(d):
            if extra: extra(d)
            QTimer.singleShot(200, second(want, drive)); click(d.use)
        return f
    def joint(d): check([d.joint.itemText(k) for k in range(d.joint.count())] == ["slide"] and d.joint.isVisible(), "motor for sliding joints offers only those"); shot(d, "l_library")
    def jd(d): check(d.mbox.isChecked() and abs(d.p_amp.value() - 10) < 1e-6 and abs(d.p_freq.value() - 5) < 1e-6, "motor values shown for editing"); type_into(d.p_amp, "4"); ok(d)
    run_dialog(pick("Shaker 5 Hz", use(jd, "JointDialog", joint)), lambda: tool(win, "act_library")); check(sc.joints[0].motor is not None and abs(sc.joints[0].motor.params["amplitude"] - .004) < 1e-9, "motor on the joint of the other study")
    def sd(d): check("no part 'wheel'" in d.err.text() and abs(d.k.value() - 2) < 1e-9 and abs(d.dd.value() - 14) < 1e-6, f"spring values kept, missing part reported: {d.err.text()}"); choose(d.b, b.name); [type_into(s, repr(round(float(v) * 1e3, 3))) for s, v in zip(d.pb.s, b.com)]; ok(d)
    run_dialog(pick("Return spring", use(sd, "SpringDialog")), lambda: tool(win, "act_library")); check([f.name for f in sc.forces] == ["Return spring"] and sc.forces[0].params["b"] == b.name and "Return spring" in win.springs, "spring added and drawn"); r = solve(); i = r.body(b.name)
    check(np.allclose(r.r[:, i, 0] - r.r[0, i, 0], .004 * np.sin(10 * math.pi * r.t), atol=1e-7), "study with both elements solves, motion as set")
    def delete(d): click(d.rm); check(os.path.exists(os.path.join(LIB, "Shaker 5 Hz.json")) and "Really" in d.rm.text(), "delete asks first"); click(d.rm); check(d.list.topLevelItemCount() == 1, "deleted"); click([x for x in d.findChildren(W.QPushButton) if x.text() == "Close"][0])
    run_dialog(pick("Shaker 5 Hz", delete), lambda: tool(win, "act_library"))
    from PySide6.QtGui import QAction
    for a in ("act_library", "act_loads", "act_solve"):
        x = win.findChild(QAction, a); w = next(t.widgetForAction(x) for t in win.findChildren(W.QToolBar) if x in t.actions()); check(w.isVisible() and w.mapTo(win, QPoint(w.width(), 0)).x() <= win.width(), f"button {a} is inside the window")
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
