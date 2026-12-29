"""GUI test with real mouse and key events: path mate with motor on a picked edge and from a file, bushing per direction, angle and distance mates,
friction in a universal joint. Run as a script: python tests/gui_path.py"""
import math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint, Qt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, SHOTS, fails, to_widget


def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])
def tick(d, name): b = d.findChild(W.QCheckBox, name); click(b, QPoint(8, b.height() // 2)); check(b.isChecked(), f"{name} ticked with the mouse")


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene
    for n in ("ground_rail", "crank", "piston"): sc.part(n).fixed = True

    def joint(name, kind, a, b, pt, axis=None, extra=None):
        def drv(d):
            d.name.setText(name); choose(d.kind, kind); choose(d.a, a); choose(d.b, b); check(d.kind.currentText() == kind, f"{kind} offered")
            for s, v in zip(d.point.s + (d.axis.s if axis else []), list(pt) + list(axis or [])): type_into(s, repr(float(v)))
            if extra: extra(d)
            shot(d, f"p_{name}"); ok(d)
            if d.isVisible(): check(False, f"{name} refused: {d.err.text()}"); d.reject()
        run_dialog(drv, lambda: tool(win, "act_add_joint"))

    def solve(t="0.2", dt="0.01"):
        win.project.result = None; type_into(win.t_end, t); type_into(win.dt, dt); tool(win, "act_solve")
        check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); return win.project.result

    # rim of the piston's pin (radius 4 mm, z = 15 mm) picked with the mouse
    X = 100 * math.cos(.5) + math.sqrt(300**2 - (100 * math.sin(.5))**2)
    def pick(d):
        ok(d); check(d.isVisible() and "pick an edge" in d.err.text(), "a path joint without a path is refused inside the dialog")
        cam = win.plotter.camera; cam.SetFocalPoint(X / 1e3, 0, .015); cam.SetPosition(X / 1e3, 0, .075); cam.SetViewUp(0, 1, 0); win.plotter.renderer.ResetCameraClippingRange(); win.plotter.render(); pump(250)
        click(d.path_pick); check(not d.isVisible(), "dialog hid for picking"); q = to_widget(win, (X / 1e3 - .0024, -.0024, .015)); click(win.plotter.interactor, QPoint(round(q.x()), round(q.y()))); pump(200)
        check(d.isVisible() and d.path is not None, "edge picked, dialog came back"); P = np.array(d.path["points"]) - [X / 1e3, 0, 0]
        check(np.allclose(np.hypot(P[:, 0], P[:, 1]), .004, atol=1e-8) and np.allclose(P[:, 2], .015) and d.closed.isChecked(), "the whole rim was taken, closed"); check(d.a.currentText() == "piston" and "25.1" in d.path_l.text(), f"part A set and length shown: {d.path_l.text()}")
        tick(d, "path_follow"); check(d.roll.isVisible() and not d.up.isVisible(), "roll option appears"); tick(d, "path_roll"); check(d.up.isVisible(), "up direction appears")
        click(d.mbox, QPoint(12, 8)); check(d.mbox.isChecked() and "mm" in d.p_speed.suffix(), f"motor speed in {d.p_speed.suffix()}"); type_into(d.p_speed, "20")
        type_into(d.point.s[0], repr(X + 5)); ok(d); check(d.isVisible() and "1 mm away" in d.err.text(), f"point off the path refused: {d.err.text()}"); type_into(d.point.s[0], repr(X + 4))
    joint("track", "path", "crank", "rod", (X + 4, 0, 15), extra=pick); j = sc.joint("track")
    check(j.motor.params["speed"] == .02 and win.tree.findItems("track", Qt.MatchContains | Qt.MatchRecursive), "stored and in the tree"); check("track" in win.paths and win.paths["track"].GetVisibility(), "path drawn in the 3D view")
    r = solve("0.5"); i = r.body("rod"); w = r.w[:, i]; dirn = np.sign(w[-1, 2]); check(np.allclose(np.abs(w[:, 2]), 5, atol=1e-3), f"rod turns with the path at v / R = 5 rad/s ({w[-1, 2]:.4f})")
    a = 5 * r.t * dirn; C = np.array([X / 1e3, 0, 0]); c0 = r.r[0, i] - C; e = C + np.array([np.cos(a) * c0[0] - np.sin(a) * c0[1], np.sin(a) * c0[0] + np.cos(a) * c0[1], 0 * a + c0[2]]).T; check(np.allclose(r.r[:, i], e, atol=1e-6), "centre of mass on its circle")
    F = sc.part("rod").mass * 25 * np.hypot(*c0[:2]); check(np.allclose(np.linalg.norm(r.joint_force[:, 0], axis=1), F, rtol=1e-3), f"path force = m w^2 r = {F:.4f} N")
    choose(win.cat, "Displacement / Velocity / Acceleration"); choose(win.item, "Joint angle / travel"); choose(win.target, "track"); click(win.findChild(W.QPushButton, "plot_add")); check(len(win.curves) == 1 and np.allclose(win.curves[0][2], 20 * r.t, atol=1e-5), "travel along the path plotted in mm")
    win.plotter.view_xy(); win.plotter.reset_camera(); win.set_frame(30); shot(win, "p_result")
    def again(d): check(d.path is not None and d.follow.isChecked() and d.roll.isChecked() and d.closed.isChecked() and abs(d.p_speed.value() - 20) < 1e-9, "editing shows the stored path"); ok(d)
    run_dialog(again, lambda: win.edit_item(win.tree.findItems("track", Qt.MatchContains | Qt.MatchRecursive)[0])); check(sc.joint("track").path == j.path, "unchanged after OK"); win.delete_item(("joint", "track")); check("track" not in win.paths, "path line removed with the joint")

    # straight path from a file
    f = os.path.join(SHOTS, "path.csv"); open(f, "w").write("x,y,z\n" + "\n".join(f"{x},0,0" for x in range(0, 301, 50))); com = np.round(np.array(sc.part("rod").com) * 1e3, 4) + 0.0; open(f, "w").write("x,y,z\n" + "\n".join(f"{com[0] + x},{com[1]},{com[2]}" for x in range(0, 301, 50)))
    def bad(d): d.load_path(os.path.join(ROOT, "README.md")); check("not usable" in d.err.text(), "unusable file reported in the dialog"); d.load_path(f); check("300.000 mm" in d.path_l.text(), d.path_l.text()); click(d.mbox, QPoint(12, 8)); type_into(d.p_speed, "100")
    joint("rail", "path", "ground", "rod", com, extra=bad); r = solve(); i = r.body("rod"); check(np.allclose(r.v[:, i], [.1, 0, 0], atol=1e-6), "rod moves at 100 mm/s along the points"); win.delete_item(("joint", "rail"))

    # fixed joint as a bushing with a value per direction and preload
    def bush(d):
        click(d.bush, QPoint(12, 8)); check(d.bush.isChecked() and d.bush.each.isVisible(), "bushing box opens"); check(not d.bush.w["ft"][0].isVisible(), "preload hidden while all directions are equal"); click(d.bush.each, QPoint(8, d.bush.each.height() // 2))
        check(d.bush.w["ft"][0].isVisible() and "Values along" in d.bush.dirs.text(), f"three values and preload shown: {d.bush.dirs.text()}")
        for k, v in dict(kt=(10, 20, 40), ct=(.2, .2, .2), ft=(0, 0, 8)).items():
            for w_, x in zip(d.bush.w[k][1], v): type_into(w_, str(x))
    def grav(d): choose(d.dir, "-Z"); ok(d)
    joint("soft", "fixed", "ground", "rod", com, extra=bush); run_dialog(grav, lambda: tool(win, "act_gravity")); b = sc.joint("soft").bushing; check(b["kt"] == [1e4, 2e4, 4e4] and b["ft"] == [0, 0, 8], "values stored in SI units")
    r = solve("0.5"); i = r.body("rod"); m = sc.part("rod").mass; d = r.r[-1, i] - com / 1e3; check(np.allclose(d, [0, 0, (8 - m * 9.80665) / 4e4], atol=2e-7), f"rests at (preload - weight) / k = {d[2] * 1e6:.3f} um"); win.delete_item(("joint", "soft"))

    # distance, angle, universal joint with friction
    def dist(d): check(d.point2.isVisible() and not d.axis2.isVisible(), "second point shown"); [type_into(s, repr(float(v))) for s, v in zip(d.point2.s, com)]
    joint("rope", "distance", "ground", "rod", com + [100, 0, 0], extra=dist); r = solve(); i = r.body("rod"); check(np.allclose(np.linalg.norm(r.r[:, i] - (com / 1e3 + [.1, 0, 0]), axis=1), .1, atol=1e-6) and r.r[-1, i, 2] < r.r[0, i, 2] - .01, "distance held while the rod swings down"); win.delete_item(("joint", "rope"))
    def ang(d): check(d.axis2.isVisible(), "second axis shown"); [type_into(s, v) for s, v in zip(d.axis2.s, "101")]
    joint("tilt", "angle", "ground", "rod", com, (0, 0, 1), ang); r = solve(); check(r.dof == 5, f"angle mate removes one freedom ({r.dof} left)"); win.delete_item(("joint", "tilt"))
    def uni(d):
        [type_into(s, v) for s, v in zip(d.axis2.s, "001")]; click(d.fric, QPoint(12, 8)); check(d.fric.isChecked(), "friction offered for a universal joint")
    joint("cross", "universal", "ground", "rod", com, (0, 0, 1), uni); f = sc.joint("cross").friction; check(f and f["mu"] > 0 and f["radius"] > 0 and f["length"] > 0, f"friction stored {f}")
    r = solve(); check(np.abs(r.w[:, r.body("rod")]).max() < 1e-5, f"hung at its centre of mass it stays at rest {np.abs(r.w[:, r.body("rod")]).max():.2e} rad/s"); shot(win, "p_end")
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); fails.append("exception")
    print("FAILED: " + "; ".join(fails) if fails else "ALL PASSED", flush=True); os._exit(1 if fails else 0)
