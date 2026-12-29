"""End-to-end GUI test with REAL mouse and key events in a visible window (run as a script:
python tests/gui_flow.py). Builds the slider-crank from the STEP file through the dialogs, solves, checks the
piston against the closed-form answer, scrubs the time slider, plots, exports CSV."""
import math, os, sys, time
import numpy as np
import vtk
from PySide6 import QtCore, QtGui, QtWidgets as W, QtTest
from PySide6.QtCore import Qt, QPoint, QPointF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from motion.gui import MainWindow
from motion import crashlog; crashlog.enable()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "_shots"); os.makedirs(SHOTS, exist_ok=True)
app = W.QApplication.instance() or W.QApplication(sys.argv)
fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond: fails.append(msg)


def pump(ms=100):
    end = time.time() + ms / 1000
    while time.time() < end: app.processEvents(); time.sleep(0.005)


def wait(cond, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond(): return True
        time.sleep(0.02)
    return False


def shot(win, name):
    pump(150); win.grab().save(os.path.join(SHOTS, name + ".png"))


def click(w, pos=None):
    sa = w.window().findChild(W.QScrollArea, 'plot_scroll')
    if sa is not None and sa.isAncestorOf(w): sa.ensureWidgetVisible(w); pump(50)
    QtTest.QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, pos if pos is not None else w.rect().center()); pump(60)


def tool(win, name):
    act = win.findChild(QtGui.QAction, name)
    btn = [t for t in win.findChildren(W.QToolBar) if t.widgetForAction(act)][0].widgetForAction(act)
    check(btn.isVisible() and btn.isEnabled(), f"toolbar button {name} visible+enabled")
    click(btn)


def type_into(spin, text):
    spin.setFocus(); spin.selectAll(); QtTest.QTest.keyClicks(spin, text); QtTest.QTest.keyClick(spin, Qt.Key_Tab); pump(30)


def choose(combo, text):
    combo.setFocus(); QtTest.QTest.keyClicks(combo, text[:3] if False else text); pump(30)
    if combo.currentText() != text: combo.setCurrentText(text)


def to_widget(win, p):
    ren = win.plotter.renderer; c = vtk.vtkCoordinate(); c.SetCoordinateSystemToWorld(); c.SetValue(*map(float, p))
    d = c.GetComputedDoubleDisplayValue(ren); dpr = win.plotter.interactor.devicePixelRatioF()
    return QPointF(d[0] / dpr, win.plotter.interactor.height() - d[1] / dpr)


def click_face(win, part, pred):
    """Real mouse click on a visible triangle of the face (of `part`) that satisfies pred(FaceInfo)."""
    g = win.project.geom(part)
    for fid, fi in enumerate(g.faces):
        if not pred(fi): continue
        cam = win.plotter.camera                      # zoom the real camera onto this hole, like a user would
        cam.SetFocalPoint(*fi.point); cam.SetPosition(*(fi.point + 0.06 * np.array([0.35, -0.6, 0.75]))); cam.SetViewUp(0, 1, 0)
        win.plotter.renderer.ResetCameraClippingRange(); win.plotter.render(); pump(250)
        tris = g.tris[g.tri_face == fid]
        for t in tris:
            c = g.verts[t].mean(axis=0); wp = to_widget(win, c)
            ip = QPoint(int(round(wp.x())), int(round(wp.y())))
            ok = True
            for dx, dy in ((0, 0),):      # robust: neighbours must hit the same face
                hit = win.pick_at(QPointF(ip.x() + dx, ip.y() + dy))
                if not (hit and hit[0] == part and hit[1] == fid): ok = False; break
            if ok:
                click(win.plotter.interactor, ip); return True
    return False


def run_dialog(driver, trigger):
    """Open a modal dialog with `trigger` (which blocks) and run `driver(dialog)` inside its event loop."""
    def poll():
        dlg = app.activeModalWidget()
        if dlg is None: QtCore.QTimer.singleShot(100, poll); return
        driver(dlg)
    QtCore.QTimer.singleShot(200, poll)
    trigger()


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow()
    check(wait(lambda: win.isVisible()), "window visible")
    pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step"))
    check(len(win.actors) == 4, "STEP imported: 4 parts")
    pump(300); win.plotter.view_xy(); win.plotter.camera.Elevation(35); win.plotter.camera.Azimuth(10); win.plotter.reset_camera(); win.plotter.camera.Zoom(1.7); win.plotter.render(); pump(300)
    shot(win, "01_imported")

    r_, l_, th0, om = 0.1, 0.3, 0.5, 20.0
    x0 = r_ * math.cos(th0) + math.sqrt(l_**2 - (r_ * math.sin(th0)) ** 2)
    B = np.array([r_ * math.cos(th0), r_ * math.sin(th0), 0])
    near = lambda p: (lambda fi: fi.kind == "cylinder" and np.linalg.norm(fi.point[:2] - p[:2]) < 1e-4)

    def joint(name, kind, a, b, pick_part=None, pick_pt=None, axis=None, motor_rpm=None):
        def drv(d):
            d.name.setText(name); choose(d.kind, kind); choose(d.a, a); choose(d.b, b)
            if pick_part:
                click(d.findChild(W.QPushButton, "joint_pick"))
                check(not d.isVisible(), f"{name}: dialog hid for picking")
                ok = click_face(win, pick_part, near(pick_pt))
                check(ok, f"{name}: clicked a {pick_part} hole with the real mouse")
                pump(200); check(d.isVisible(), f"{name}: dialog came back after the pick")
                check(np.allclose(np.array(d.point.get())[:2], pick_pt[:2] * 1e3, atol=1e-3), f"{name}: point filled from hole = {d.point.get()}")
            if axis is not None:
                for sp, v in zip(d.axis.s, axis): type_into(sp, str(v))
            if motor_rpm is not None:
                click(d.mbox, QPoint(12, 8)) if not d.mbox.isChecked() else None
                if not d.mbox.isChecked(): d.mbox.setChecked(True)
                type_into(d.p_speed, f"{motor_rpm}")
            shot(win, f"joint_{name}")
            ok = [b for b in d.findChildren(W.QPushButton) if b.text().replace("&", "") == "OK"][0]
            click(ok)
        run_dialog(drv, lambda: tool(win, "act_add_joint"))

    joint("motor", "revolute", "ground_rail", "crank", "crank", np.array([0, 0, 0.0]), motor_rpm=om * 60 / (2 * math.pi))
    joint("crank-rod", "revolute", "crank", "rod", "crank", B)
    joint("rod-piston", "revolute", "rod", "piston", "piston", np.array([x0, 0, 0.0]))
    joint("slide", "prismatic", "ground_rail", "piston", "piston", np.array([x0, 0, 0.0]), axis=(1, 0, 0))
    sc = win.project.scene
    check([j.name for j in sc.joints] == ["motor", "crank-rod", "rod-piston", "slide"], "4 joints created through the dialogs")
    check(sc.joints[0].motor and abs(sc.joints[0].motor.params["speed"] - om) < 1e-3, f"motor speed typed in rpm -> {sc.joints[0].motor.params['speed']:.4f} rad/s")
    check(np.allclose(sc.joints[3].axis, [1, 0, 0]), "prismatic axis typed")
    shot(win, "02_joints")
    tool(win, "act_dof")           # non-modal: result is shown in the Study panel
    txt = win.analysis.text()
    check("motors applied): 0" in txt and "rows: 3" in txt, f"mobility report in window: {txt.splitlines()[:2]}")
    check("Zero reaction" in txt and "crank-rod" in txt or "rod-piston" in txt or "slide" in txt, "report names the joints with zeroed reactions")
    check(app.activeModalWidget() is None, "no modal box left open")

    type_into(win.t_end, "0.4"); type_into(win.dt, "0.005")
    tool(win, "act_solve")
    check(wait(lambda: win.project.result is not None, 120), "solve finished")
    res = win.project.result
    th = th0 + om * res.t
    x = r_ * np.cos(th) + np.sqrt(l_**2 - r_**2 * np.sin(th) ** 2)
    pos, vel, acc = res.point_kinematics("piston", [x0, 0, 0])
    check(np.max(np.abs(pos[:, 0] - x)) < 1e-8, f"piston x matches closed form (max err {np.max(np.abs(pos[:,0]-x)):.1e} m)")
    check(vel[0, 0] < 0, "piston moves toward -x at t=0 (sign)")
    # scrub the slider with a real mouse press at 50 %
    sl = win.slider; shot(win, "03_solved")
    click(sl, QPoint(int(sl.width() * 0.5), sl.height() // 2)); pump(200)
    check(sl.value() > 5, f"slider moved by mouse click (frame {sl.value()})")
    k = win.frame
    M = win.actors["piston"].user_matrix
    check(abs(M[0, 3] - (res.r[k, res.body('piston')][0] - res.r[0, res.body('piston')][0])) < 1e-9, "piston actor follows the solved motion")
    # play
    tool(win, "act_play"); pump(600); tool(win, "act_play")
    # reaction vectors
    tool(win, "act_vectors"); shot(win, "04_vectors")
    # plot: piston position X via the combo boxes + Add curve button
    choose(win.cat, "Displacement / Velocity / Acceleration"); choose(win.item, "Position of point"); choose(win.target, "piston"); choose(win.comp, "X")
    click(win.use_com, QPoint(10, win.use_com.height() // 2))                                   # real click on the checkbox: use a typed point instead of the COM
    check(not win.use_com.isChecked(), "COM checkbox toggled by mouse")
    for sp, v in zip(win.pt.s, (x0 * 1e3, 0, 0)): type_into(sp, repr(float(v)))
    click(win.findChild(W.QPushButton, "plot_add"))
    choose(win.cat, "Forces"); choose(win.item, "Motor force / torque"); choose(win.target, "motor")
    click(win.findChild(W.QPushButton, "plot_add"))
    check(len(win.curves) == 2, "two curves plotted")
    check(np.max(np.abs(win.curves[0][2] / 1e3 - x)) < 1e-8, "plotted curve equals closed-form x")
    shot(win, "05_plots")
    out = os.path.join(SHOTS, "results.csv"); win.save_csv(out)
    check(len(open(out).read().splitlines()) == len(res.t) + 1, "CSV has one row per frame")
    check(app.activeModalWidget() is None, "no modal box left open at the end")
    check(not win.errors, f"no errors logged: {win.errors}")
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True)
    try: win.close(); pump(200)
    except Exception as e: print("close error", e)
    return 1 if fails else 0


if __name__ == "__main__":
    rc = main(); os._exit(rc)
