"""GUI test with real mouse and key events: torsional spring, action-reaction force, gravity direction, limits, rigid group, contact groups, loads file."""
import json, math, os, sys
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPoint
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_flow as G
from gui_flow import MainWindow, app, check, click, choose, type_into, tool, run_dialog, wait, pump, shot, ROOT, fails
from gui_joints import ok
from motion.dialogs import ContactDialog, ForceDialog, GravityDialog, JointDialog, SpringDialog

SQ = QPoint(10, 10)
def tick(c): click(c, QPoint(8, c.height() // 2))
def vec(v, xyz): [type_into(s, repr(round(float(x), 6) + 0.0)) for s, x in zip(v.s, xyz)]
def snap(d, n): pump(50); d.grab().save(os.path.join(G.SHOTS, n + ".png"))


def main():
    win = MainWindow(); win.quiet = True; win.show(); win.raise_(); win.activateWindow(); pump(500)
    win.open_step(path=os.path.join(ROOT, "samples", "slider_crank.step")); pump(300); sc = win.project.scene
    def solve(t, dt):
        win.project.result = None; type_into(win.t_end, t); type_into(win.dt, dt); tool(win, "act_solve")
        check(wait(lambda: win.project.result is not None or win.errors, 90) and not win.errors, f"solved {win.errors}"); return win.project.result
    def plot(cat, item, target=None, comp=None):
        choose(win.cat, cat); choose(win.item, item)
        if target: choose(win.target, target)
        if comp: choose(win.comp, comp)
        click(win.findChild(W.QPushButton, "plot_add")); return win.curves[-1][2]
    tree = lambda: [win.tree.topLevelItem(k).child(c).text(0) for k in range(win.tree.topLevelItemCount()) for c in range(win.tree.topLevelItem(k).childCount())]

    # hinge with stops
    def pin(d):
        d.name.setText("pin"); choose(d.kind, "revolute"); choose(d.b, "crank"); vec(d.axis, (0, 0, 1)); w = d.lim.w
        check(not w["turn", 0][0].isVisible(), "limits folded away until ticked"); tick_box = QPoint(12, 8); click(d.lim, tick_box); check(d.lim.isChecked() and w["turn", 0][0].isVisible() and not w["slide", 0][0].isVisible(), "a hinge offers angle limits")
        choose(d.kind, "cylindrical"); check(w["turn", 0][0].isVisible() and w["slide", 0][0].isVisible(), "cylindrical offers angle and travel"); choose(d.kind, "spherical"); check(not d.lim.isVisible(), "no limits for a ball joint"); choose(d.kind, "revolute")
        tick(w["turn", 0][1]); tick(w["turn", 1][1]); type_into(w["turn", 0][2], "10"); type_into(w["turn", 1][2], "40"); ok(d); check(d.isVisible() and "between the limits" in d.err.text(), f"start outside the limits refused: {d.err.text()}")
        type_into(w["turn", 0][2], "-5"); type_into(w["turn", 1][2], "40"); snap(d, "e_limits"); ok(d)
    run_dialog(pin, lambda: tool(win, "act_add_joint")); L = sc.joints[0].limits; check(L and np.allclose(L["turn"], np.radians([-5, 40])) and "[limits]" in " ".join(tree()), f"limits stored in rad and shown in the tree {L}")
    check(JointDialog(win, win._names(), sc.joints[0]).result().limits == L or np.allclose(JointDialog(win, win._names(), sc.joints[0]).result().limits["turn"], L["turn"]), "limits kept on reopening")

    # torsional spring
    def tors(d):
        choose(d.type, "Torsional"); check(d.ax.isVisible() and d.th.isVisible() and not d.pb.isVisible() and not d.l0.isVisible(), "torsional: axis and free angle, no second point")
        d.name.setText("coil"); choose(d.b, "crank"); vec(d.ax, (0, 0, 1)); choose(d.ke, "-1"); type_into(d.k, "0.05"); ok(d); check(d.isVisible() and "infinite" in d.err.text(), f"exponent -1 refused when relaxed as drawn: {d.err.text()}")
        choose(d.ke, "2"); check("deg^2" in d.k.suffix(), f"unit follows the exponent:{d.k.suffix()}"); choose(d.ke, "1"); type_into(d.th, "90"); choose(d.ce, "-2"); check("(deg/s)^-2" in d.c.suffix(), f"negative damper exponent offered:{d.c.suffix()}"); choose(d.ce, "1"); snap(d, "e_torsion"); ok(d)
    run_dialog(tors, lambda: tool(win, "act_add_spring")); p = sc.forces[-1].params; check(sc.forces[-1].kind == "torsion" and abs(p["k"] - 0.05 * 180 / math.pi) < 1e-9 and abs(p["free_angle"] - math.pi / 2) < 1e-6, "spring in SI units")
    q = SpringDialog(win, win._names(), sc.forces[-1]).result().params; check(all(np.allclose(q[k], p[k]) if not isinstance(p[k], (str, dict)) else q[k] == p[k] for k in p), "spring kept on reopening")

    # gravity in any direction
    def grav(d): choose(d.dir, "Other"); vec(d.vec, (0, 0, 0)); ok(d); check(d.isVisible() and d.err.text() != "", "zero direction refused"); vec(d.vec, (0, 3, -4)); snap(d, "e_gravity"); ok(d)
    run_dialog(grav, lambda: tool(win, "act_gravity")); g = next(f for f in sc.forces if f.kind == "gravity"); check(np.allclose(g.params["g"], 9.80665 * np.array([0, .6, -.8])), f"gravity {g.params['g']}")
    check(np.allclose(GravityDialog(win, g).result().params["g"], g.params["g"]), "gravity direction kept on reopening")

    # crank turns with the spring to its 40 deg stop and rests there
    sc.part("rod").fixed = sc.part("piston").fixed = True; r = solve("1.0", "0.01"); y = plot("Displacement / Velocity / Acceleration", "Joint angle / travel", "pin"); check(abs(y[-1] - 40) < 1e-3 and y.max() < 40.001, f"plotted angle ends at the stop: {y[-1]:.4f} deg")
    c = sc.part("crank"); com = np.array(c.com) - sc.joints[0].point; a = math.radians(40); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    T = 0.05 * 50 + np.cross(R @ com, c.mass * np.array(g.params["g"]))[2]; s = plot("Forces", "Joint stop force / torque", "pin", "Angle"); check(abs(s[-1] + T) < 1e-4 * T, f"stop torque {s[-1]:.5f} = -{T:.5f} N m"); check("stop of 'pin'" in win.analysis.text(), "impact on the stop listed"); shot(win, "e_stop")

    # action-reaction force between crank and rod, both free; no outside force
    sc.joints.clear(); sc.forces.clear(); sc.part("rod").fixed = False; win._refresh_tree(); ca, cb = (np.array(sc.part(n).com) * 1e3 for n in ("rod", "crank"))
    def force(d):
        d.name.setText("push"); choose(d.part, "rod"); check(d.dir.isVisible() and not d.rp.isVisible(), "action only: direction shown"); choose(d.re, "rod"); vec(d.point, ca); ok(d); check(d.isVisible() and "another part" in d.err.text(), "reaction on the same part refused")
        choose(d.re, "crank"); check(d.rp.isVisible() and not d.dir.isVisible(), "action-reaction: second point instead of a direction"); vec(d.rp, cb); type_into(d.mag, "2"); snap(d, "e_reaction"); ok(d)
    run_dialog(force, lambda: tool(win, "act_add_force")); check("push (action-reaction)" in tree(), "shown in the tree"); check(ForceDialog(win, win._names(), sc.forces[0]).result().params["reaction"] == "crank", "reaction kept on reopening")
    r = solve("0.1", "0.01"); i, j = r.body("rod"), r.body("crank"); u = (ca - cb) / np.linalg.norm(ca - cb); check(np.allclose(sc.part("rod").mass * r.a[0, i], 2 * u, atol=1e-5) and np.allclose(sc.part("crank").mass * r.a[0, j], -2 * u, atol=1e-5), "equal and opposite accelerating forces, pushing apart")
    def frame(d): check([d.frame.itemText(k) for k in range(3)] == ["world", "this part", "part " + sc.parts[0].name], "direction can follow another part"); choose(d.frame, "part crank"); choose(d.re, "none (action only)"); ok(d)
    run_dialog(frame, lambda: win.edit_item(next(win.tree.topLevelItem(k).child(c) for k in range(win.tree.topLevelItemCount()) for c in range(win.tree.topLevelItem(k).childCount()) if win.tree.topLevelItem(k).child(c).text(0).startswith("push")))); p = sc.forces[0].params
    check(p["frame"] == "part" and p["frame_part"] == "crank" and "reaction" not in p, "changed to action only, following the crank")

    # rigid group
    def group(d): ok(d); check(d.isVisible() and "two parts" in d.err.text(), "empty group refused"); tick(d.checks["rod"]); tick(d.checks["crank"]); snap(d, "e_group"); ok(d)
    run_dialog(group, lambda: tool(win, "act_add_group")); check(sc.groups and set(sc.groups[0].members) == {"rod", "crank"} and any(x.startswith("Group1:") for x in tree()), "group made and shown")
    r = solve("0.1", "0.01"); i, j = r.body("rod"), r.body("crank"); d0 = np.linalg.norm(r.r[:, i] - r.r[:, j], axis=1); check(np.ptp(d0) < 1e-9 and np.abs(r.r[-1, i] - r.r[0, i]).max() > 1e-5, "members move together"); win.set_frame(5)
    f = os.path.join(G.SHOTS, "e_loads.json"); win.export_loads(path=f); w = json.load(open(f)); check(w["version"] == 1 and len(w["written_by"]["commit"]) == 40 and any(p.get("members") == sc.groups[0].members for p in w["parts"]), f"loads file names the program version {w['written_by']}")

    # contact between two groups
    def cont(d):
        tick(d.checks["crank"]); check(not d.sb.isVisible(), "second list hidden"); tick(d.two); check(d.sb.isVisible(), "second list shown"); ok(d); check(d.isVisible() and d.err.text() != "", "empty second group refused"); tick(d.checks2["rod"]); tick(d.checks2["piston"]); snap(d, "e_contact"); ok(d)
    run_dialog(cont, lambda: tool(win, "act_add_contact")); p = sc.forces[-1].params; check(p.get("group_a") == ["crank"] and set(p.get("group_b", [])) == {"rod", "piston"}, "contact groups stored"); check(ContactDialog(win, win._names(), sc.forces[-1]).result().params == p, "contact groups kept on reopening")
    check(app.activeModalWidget() is None and not win.errors, f"no error boxes or logged errors {win.errors}")


if __name__ == "__main__":
    try: main()
    except Exception as ex:
        import traceback; traceback.print_exc(); fails.append(repr(ex))
    print("FAILED:" if fails else "ALL PASSED", fails, flush=True); os._exit(1 if fails else 0)
