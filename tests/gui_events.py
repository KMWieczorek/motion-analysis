"""GUI test with real mouse and key events: events and the collision check over time. Run as a script."""
import os, sys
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
    def early(d): ok(d); check(d.isVisible() and "motor" in d.err.text(), "event without a motor refused inside the dialog"); click([b for b in d.findChildren(W.QPushButton) if "Cancel" in b.text()][0])
    run_dialog(early, lambda: tool(win, "act_add_event"))
    def slide(d): d.name.setText("slide"); choose(d.kind, "prismatic"); choose(d.b, "piston"); [type_into(s, v) for s, v in zip(d.axis.s, ("-1", "0", "0"))]; click(d.mbox, QPoint(12, 8)); type_into(d.p_speed, "100"); ok(d)
    run_dialog(slide, lambda: tool(win, "act_add_joint"))
    def stop(d):
        d.name.setText("limit"); choose(d.tr, "Joint reaches an angle or travel"); check(d.val.isVisible() and not d.at.isVisible() and d.val.suffix() == " mm", "joint trigger shows travel in mm"); type_into(d.val, "30")
        choose(d.op, "stop and hold"); type_into(d.dur, "0.1"); d.grab().save(os.path.join(G.SHOTS, "e_joint.png")); ok(d)
    run_dialog(stop, lambda: tool(win, "act_add_event"))
    def back(d):
        for t in list(d.TR.values()): choose(d.tr, t); pump(30); d.grab().save(os.path.join(G.SHOTS, f"e_{d.k()}.png"))
        d.name.setText("back"); choose(d.tr, "Another event"); choose(d.when, "ends"); type_into(d.delay, "0.05"); choose(d.op, "move by"); check(d.v.suffix() == " mm", "move given in mm"); type_into(d.v, "-10"); type_into(d.dur, "0.2"); ok(d)
    run_dialog(back, lambda: tool(win, "act_add_event"))
    check([e.name for e in sc.events] == ["limit", "back"] and abs(sc.events[0].trigger["value"] - 0.03) < 1e-12 and sc.events[1].action["value"] == -0.01, "events stored in SI units")
    check(bool(win.tree.findItems("Events (2)", __import__("PySide6").QtCore.Qt.MatchStartsWith)), "events in the tree")
    from motion.dialogs import EventDialog
    check(all(EventDialog(win, sc, e).result() == e for e in sc.events), "events reopen with the same values")
    for n in ("crank", "rod"): sc.part(n).fixed = True
    type_into(win.t_end, "0.8"); type_into(win.dt, "0.01"); tool(win, "act_solve")
    check(wait(lambda: win.project.result is not None or win.errors, 60) and not win.errors, f"solved {win.errors}"); r = win.project.result; x = -(r.r[:, r.body("piston"), 0] - r.r[0, r.body("piston"), 0])
    check(np.isclose(x[42], 0.035, atol=1e-7) and np.isclose(x[-1], 0.025, atol=1e-7), f"piston stops at 35 mm and goes back to 25 mm {x[42]:.5f} {x[-1]:.5f}")
    check("limit" in win.analysis.text() and "t = 0.3000 s" in win.analysis.text(), "event times listed in the Analysis panel")
    tool(win, "act_collisions"); pump(300); d = win.coll; check(d.isVisible() and not win.a_solve.isEnabled(), "collision check opens beside the 3D view")
    click(d.go); check("two parts" in d.msg.text(), "fewer than two parts refused in the dialog")
    for n in ("crank", "piston"): click(d.checks[n], QPoint(10, d.checks[n].height() // 2)); check(d.checks[n].isChecked(), f"{n} ticked by mouse")
    click(d.go); check(wait(lambda: d.go.isEnabled(), 60) and "no overlap" in d.msg.text(), f"crank and piston never touch: {d.msg.text()}")
    click(d.checks["crank"], QPoint(10, d.checks["crank"].height() // 2)); click(d.checks["rod"], QPoint(10, d.checks["rod"].height() // 2)); click(d.go); check(wait(lambda: d.go.isEnabled(), 60) and len(d.hits) > 0, f"overlap of piston and rod found: {d.msg.text()}")
    k = len(d.hits) - 1; it = d.table.item(k, 0); d.table.scrollToItem(it); pump(50); G.QtTest.QTest.mouseClick(d.table.viewport(), G.Qt.LeftButton, pos=d.table.visualItemRect(it).center()); pump(100)
    im = win.plotter.screenshot(return_img=True).astype(int); red = int((im[:, :, 0] - im[:, :, 1] > 90).sum())
    check(red > 500, f"overlap really visible in red ({red} pixels)"); check(win.frame == d.hits[k]["frame"] and "overlap" in win.plotter.actors, "choosing a line shows that moment with the overlap in red"); d.grab().save(os.path.join(G.SHOTS, "e_coll.png")); d.move(win.x() + 1000, win.y() + 120); shot(win, "e_overlap")
    d.close(); pump(200); check("overlap" not in win.plotter.actors and win.a_solve.isEnabled(), "closing the check restores the view")
    win.delete_item(("event", "limit")); check(not sc.events, "deleting an event removes the event that waits for it")
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception as ex:
        import traceback; traceback.print_exc(); fails.append(repr(ex))
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True); os._exit(1 if fails else 0)
