"""GUI test with real mouse and key events: Geneva drive from STEP, contact added through the dialog, solved, checked and
plotted. Run as a script: python tests/gui_contact.py"""
import json, math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, fails

A, D = 50.0, 50.0 * math.sqrt(2)


def ok(d): click([b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0])


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "geneva.step")); pump(400)
    win.plotter.view_xy(); win.plotter.reset_camera(); win.plotter.render()

    def joint(name, b, x, rpm=None):
        def drv(d):
            d.name.setText(name); choose(d.kind, "revolute"); choose(d.a, "ground_base"); choose(d.b, b)
            type_into(d.point.s[0], f"{x:.6f}")
            if rpm: click(d.mbox, QPoint(12, 8)); check(d.mbox.isChecked(), "motor box ticked by mouse"); type_into(d.p_speed, str(rpm))
            ok(d)
        run_dialog(drv, lambda: tool(win, "act_add_joint"))
    joint("crank pivot", "crank", 0.0, 60); joint("wheel pivot", "wheel", D)

    def contact(d):
        ok(d); check(d.isVisible() and "two parts" in d.err.text(), "contact dialog refuses fewer than two parts, inside the dialog")
        for n in ("crank", "wheel"):
            c = d.checks[n]; click(c, QPoint(8, c.height() // 2)); check(c.isChecked(), f"{n} ticked by mouse")
        check(d.err.text() == "", "message clears after ticking parts")
        check(d.model.currentText().startswith("Rigid") and d.rest.isVisible() and not d.k.isVisible(), "rigid contact is the standard choice")
        choose(d.model, "Elastic (stiffness and damping)"); check(d.k.isVisible() and not d.rest.isVisible(), "elastic contact shows stiffness"); choose(d.model, "Rigid (no penetration)")
        type_into(d.mus, "0.1"); type_into(d.mud, "0.08"); shot(win, "c1_dialog"); d.grab().save(os.path.join(G.SHOTS, "c1_dialog.png")); ok(d)
    run_dialog(contact, lambda: tool(win, "act_add_contact"))
    f = [x for x in win.project.scene.forces if x.kind == "contact"]
    check(len(f) == 1 and f[0].params["parts"] == ["crank", "wheel"], "contact stored for crank and wheel")
    check(f[0].params["model"] == "rigid" and abs(f[0].params["v_impact"] - 0.01) < 1e-12, "rigid model stored in SI units")
    type_into(win.t_end, "0.7"); type_into(win.dt, "0.005")
    tool(win, "act_solve")
    check(wait(lambda: win.project.result is not None or win.errors, 100), "solve finished")
    if win.errors: check(False, f"errors: {win.errors}"); return
    check(win.project.scene.settings["precise"] and not any("triangles" in n for n in win.project.result.notes), f"solved on the true surfaces {win.project.result.notes}")
    res = win.project.result; q = res.q[:, res.body("wheel")]
    wh = np.unwrap(2 * np.arctan2(q[:, 3], q[:, 0]), period=2 * math.pi); al = 2 * math.pi * res.t - math.pi
    ideal = -math.pi / 4 - np.arctan2(A * np.sin(al), D - A * np.cos(al)); e = np.abs(al) < math.radians(42)
    check(np.max(np.abs(wh - ideal)[e]) < 0.0073, f"wheel follows the closed form, max {math.degrees(np.max(np.abs(wh - ideal)[e])):.2f} deg")
    check(abs(wh[-1] + math.pi / 2) < 0.004, f"wheel indexed {math.degrees(wh[-1]):.2f} deg")
    k = int(np.argmin(np.abs(res.t - 0.45))); win.set_frame(k); shot(win, "c2_engaged")
    choose(win.cat, "Forces"); choose(win.item, "Contact force"); choose(win.target, "wheel | crank"); choose(win.comp, "Magnitude")
    check(win.target.currentText() == "wheel | crank", "contact pair listed")
    click(win.findChild(W.QPushButton, "plot_add"))
    F = res.contact_force["crank | wheel"]
    check(len(win.curves) == 1 and np.allclose(win.curves[0][2], np.linalg.norm(F, axis=1)), "contact force plotted")
    win.set_frame(k); shot(win, "c3_plot")
    check("Impacts:" in win.analysis.text() and len(res.impacts) > 0, "impacts listed in the Analysis panel")
    out = os.path.join(G.SHOTS, "loads.json"); win.export_loads(path=out); d = json.load(open(out))
    check(win.a_loads.isEnabled() and d["format"] == "motion-loads" and len(d["time"]) == len(res.t), "loads file written")
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception as ex:
        import traceback; traceback.print_exc(); fails.append(repr(ex))
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True); os._exit(1 if fails else 0)
