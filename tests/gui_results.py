"""GUI test with real mouse and key events: result types and their extra input rows. Run as a script."""
import math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, fails
from gui_joints import ok
KIN = "Displacement / Velocity / Acceleration"


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene
    def pin(d): d.name.setText("pin"); choose(d.kind, "revolute"); choose(d.b, "crank"); [type_into(s, v) for s, v in zip(d.axis.s, ("0", "0", "1"))]; click(d.mbox, G.QtCore.QPoint(12, 8) if hasattr(G, "QtCore") else __import__("PySide6").QtCore.QPoint(12, 8)); type_into(d.p_speed, "30"); ok(d)
    run_dialog(pin, lambda: tool(win, "act_add_joint")); sc.part("rod").fixed = sc.part("piston").fixed = True
    type_into(win.t_end, "0.8"); type_into(win.dt, "0.01"); tool(win, "act_solve")
    check(wait(lambda: win.project.result is not None or win.errors, 60) and not win.errors, f"solved {win.errors}"); r = win.project.result; add = win.findChild(W.QPushButton, "plot_add"); turn = 180 * r.t
    e = win.edges; b = win.a_edges; bw = next(t.widgetForAction(b) for t in win.findChildren(W.QToolBar) if b in t.actions()); win.set_frame(len(r.t) // 3); same = all(np.allclose(e[n].user_matrix, win.actors[n].user_matrix) for n in e)
    check(len(e) == len(win.actors) and same and any(not np.allclose(a.user_matrix, np.eye(4)) for a in e.values()), "CAD edges of every part move with it"); check(all(a.GetVisibility() for a in e.values()) and b.isChecked(), "edges shown from the start"); shot(win, "r_edges")
    click(bw); check(not any(a.GetVisibility() for a in e.values()), "button hides the edges"); click(bw); check(all(a.GetVisibility() for a in e.values()), "and shows them again"); win.set_frame(0)
    def curve(cat, item, target, comp=None):
        choose(win.cat, cat); choose(win.item, item); choose(win.target, target)
        if comp: choose(win.comp, comp)
    curve("Orientation", "Projection angles", "crank", "About Z axis"); check([win.comp.itemText(i) for i in range(3)] == ["About X axis", "About Y axis", "About Z axis"], "components follow the result type")
    check(win.ref.isVisible() and not win.pt2.isVisible() and not win.corner.isVisible(), "only the rows this result needs are shown"); click(add); check(np.allclose(win.curves[-1][2], turn), "crank turns +180 deg/s about Z")
    choose(win.ref, "crank"); choose(win.target, "rod"); click(add); check(np.allclose(win.curves[-1][2], -turn), "rod seen from the crank turns the other way")
    for n in ("Euler angles", "Yaw / pitch / roll", "Bryant angles", "Rodrigues parameters"): choose(win.item, n); choose(win.target, "crank"); choose(win.ref, "ground"); click(add); check(n in win.curves[-1][0], f"{n} plotted: {win.curves[-1][0]}")
    shot(win, "r_orient"); click(win.findChild(W.QPushButton, "plot_clear"))
    curve(KIN, "Angle from 3 points", "crank"); check(win.pt2.isVisible() and win.corner.isVisible() and win.pt3.isVisible() and not win.comp.isEnabled(), "angle asks for a second point and a corner")
    click(win.use_com, __import__("PySide6").QtCore.QPoint(8, win.use_com.height() // 2)); p0 = np.array(sc.joints[0].point) * 1e3
    for v3, d in ((win.pt, (10, 0, 0)), (win.pt2, (20, 0, 0)), (win.pt3, (0, 0, 0))):
        for s, x in zip(v3.s, p0 + d): type_into(s, f"{x:.4f}")
    click(add); check(np.allclose(win.curves[-1][2], turn, atol=1e-3), "angle from three points equals the crank angle")
    curve(KIN, "Position of point", "rod", "Magnitude"); check(not win.pt2.isVisible(), "no second point while seen from ground"); choose(win.ref, "crank"); check(win.ref_com.isVisible() and not win.pt2.isVisible(), "second point: centre of mass by default")
    click(add); check("seen from crank" in win.curves[-1][0], "distance to another part plotted")
    curve(KIN, "Linear acceleration", "crank", "Normal"); choose(win.ref, "ground"); click(add); rad = np.linalg.norm((np.array(win.pt.get()) - p0)[:2]); check(np.allclose(win.curves[-1][2], rad * math.pi ** 2, rtol=1e-6), "normal acceleration = r w^2")
    curve("Momentum / Energy / Power", "Total kinetic energy", "(all parts)"); check(not win.ref.isVisible(), "energy has no reference part"); click(add); check(np.allclose(win.curves[-1][2], r.ke), "total kinetic energy")
    choose(win.item, "Angular kinetic energy"); choose(win.target, "crank"); click(add); check(np.allclose(win.curves[-1][2], 0.5 * sc.part("crank").inertia[2][2] * math.pi ** 2), "kinetic energy of one part")
    shot(win, "r_plots"); check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception as ex:
        import traceback; traceback.print_exc(); fails.append(repr(ex))
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True); os._exit(1 if fails else 0)
