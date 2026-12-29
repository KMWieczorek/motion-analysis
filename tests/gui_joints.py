"""GUI test with real mouse and key events: new joint types, gears and bushings on the slider-crank sample.
Run as a script: python tests/gui_joints.py"""
import math, os, sys
import numpy as np
from PySide6 import QtWidgets as W, QtCore
from PySide6.QtCore import QPoint
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, fails


def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene

    def joint(name, kind, a, b, pt, axis, rpm=None, extra=None):
        def drv(d):
            d.name.setText(name); choose(d.kind, kind); choose(d.a, a); choose(d.b, b); check(d.kind.currentText() == kind, f"{kind} offered")
            for s, v in zip(d.point.s + d.axis.s, list(pt) + list(axis)): type_into(s, repr(float(v)))
            if rpm: click(d.mbox, QPoint(12, 8)); type_into(d.p_speed, str(rpm))
            if extra: extra(d)
            d.grab().save(os.path.join(G.SHOTS, f"j_{kind}.png")); ok(d)
        run_dialog(drv, lambda: tool(win, "act_add_joint"))

    def solve(t="0.2", dt="0.01"):
        win.project.result = None; type_into(win.t_end, t); type_into(win.dt, dt); tool(win, "act_solve")
        check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); return win.project.result

    # crank and rod as a gear pair, piston on a screw
    joint("j1", "revolute", "ground", "crank", (0, 0, 0), (0, 0, 1), rpm=60)
    joint("j2", "revolute", "ground", "rod", (200, 0, 0), (0, 0, 1))
    def lead(d): check(d.lead.isVisible() and not d.axis2.isVisible(), "lead shown for screw only"); type_into(d.lead, "20")
    joint("j3", "screw", "ground", "piston", (300, 0, 0), (1, 0, 0), rpm=120, extra=lead)

    def gears(d):
        check([d.kind.itemText(i) for i in range(d.kind.count())] == list(d.LABEL.values()), "gears, rack, ratio and cam offered")
        for k in ("Cam and follower", "Rack and pinion", "Motion ratio"): choose(d.kind, k); pump(50); d.grab().save(os.path.join(G.SHOTS, f"k_{k[:3]}.png"))
        choose(d.kind, "Rack and pinion"); ok(d); check(d.isVisible() and d.err.text() != "", "missing slide joint refused inside the dialog")
        choose(d.kind, "Gears"); choose(d.ja, "j1"); choose(d.jb, "j2"); type_into(d.z1, "20"); type_into(d.z2, "40"); d.grab().save(os.path.join(G.SHOTS, "k_gear.png")); ok(d)
    run_dialog(gears, lambda: tool(win, "act_add_coupling"))
    check(len(sc.couplings) == 1 and win.tree.findItems("Gears", QtCore.Qt.MatchStartsWith), "gear pair stored and in the tree")
    r = solve(); w = 2 * math.pi
    check(np.allclose(r.w[:, r.body("rod"), 2], -w / 2, atol=1e-6), "gear 2 turns the other way at half speed")
    x = r.r[:, r.body("piston"), 0]; check(np.allclose(x - x[0], 0.020 * 2 * r.t, atol=1e-8), "screw advances 20 mm per turn")
    choose(win.cat, "Displacement / Velocity / Acceleration"); choose(win.item, "Joint angle / travel"); choose(win.target, "j2"); click(win.findChild(W.QPushButton, "plot_add"))
    choose(win.cat, "Forces"); choose(win.item, "Gear, rack or coupling load"); check(win.target.currentText() == "Coupling1", "gear load can be plotted"); click(win.findChild(W.QPushButton, "plot_add"))
    check(len(win.curves) == 2 and np.allclose(win.curves[0][2], -180 * r.t, atol=1e-5), "joint angle plotted in degrees")
    tool(win, "act_vectors"); shot(win, "j_gears")
    win.delete_item(("joint", "j2")); check(not sc.couplings, "deleting a joint removes its gear pair")

    # crank on two hinges in line: redundant, then with bushings chosen in the Study panel
    win.delete_item(("joint", "j1")); win.delete_item(("joint", "j3"))
    for n in ("rod", "piston"): sc.part(n).fixed = True
    joint("h1", "revolute", "ground", "crank", (0, 0, 40), (0, 0, 1)); joint("h2", "revolute", "ground", "crank", (0, 0, -40), (0, 0, 1))
    def grav(d): choose(d.dir, "-Z"); ok(d)
    run_dialog(grav, lambda: tool(win, "act_gravity"))
    r = solve("0.1"); W_ = sc.part("crank").mass * 9.80665; F = lambda r: r.joint_force[-1, :, 2]
    check(r.redundant == 5 and abs(F(r)[1]) < 1e-9, f"rigid: second hinge shows no axial load {F(r).round(3)}")
    choose(win.flex, "Bushings on all joints"); check(win.flex.currentText() == "Bushings on all joints", "bushing option in the Study panel")
    def bush(d): d.grab().save(os.path.join(G.SHOTS, "k_bush.png")); ok(d)
    run_dialog(bush, lambda: click(win.findChild(W.QPushButton, "flex_edit")))
    r = solve("0.1"); check(r.redundant == 0 and np.allclose(F(r), W_ / 2, rtol=0.01), f"bushings: hinges share the weight {F(r).round(3)} N of {W_:.3f} N")
    shot(win, "j_bush"); check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception as ex:
        import traceback; traceback.print_exc(); fails.append(repr(ex))
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True); os._exit(1 if fails else 0)
