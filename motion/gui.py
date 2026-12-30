"""Main window: 3D view with face picking, model tree, joints/motors/springs/forces, solve, animation, plots."""
from __future__ import annotations

import copy
import csv
import math
import sys
import time
import traceback

import numpy as np
import pyvista as pv
import vtk
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets as W
from pyvistaqt import QtInteractor
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import coil, crashlog, library, plotstyle
from .core import quat_to_mat
from .dialogs import EventChart, LibraryDialog, PlotDialog, SettingsDialog, ArrowDialog, CsysDialog, SensorDialog, JointDialog, CouplingDialog, BushingDialog, SpringDialog, ForceDialog, ContactDialog, GravityDialog, GroupDialog, PartDialog, EventDialog, CollisionDialog
from .engine import NativeEngine, Engine
from .adams import export_adams
from .loads import export_loads
from .project import Project
from .step_import import edge_path, outline
from .quantities import ALL, CATALOG, COMPONENTS, KINEMATIC, components, evaluate, uses_reference, curve, in_units, raw_curve, sensor
from .expressions import offered
from .scene import GROUND, LINEAR, ForceDef, MotorDef, MOTOR_JOINTS, load_defaults, save_defaults

DARK = """
QWidget { background:#2b2d31; color:#e6e6e6; font-size:10pt; }
QToolBar { background:#232528; border:0; spacing:4px; padding:3px; }
QToolButton { padding:5px 9px; border-radius:4px; }
QToolButton:hover { background:#3a3d44; } QToolButton:pressed { background:#0b72e0; }
QPushButton { background:#3a3d44; border:1px solid #4a4d55; padding:4px 10px; border-radius:4px; }
QPushButton:hover { background:#454952; }
QLineEdit, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTreeWidget, QListWidget { background:#1f2023; border:1px solid #44474f; border-radius:3px; }
QTreeWidget::item:selected, QListWidget::item:selected { background:#0b72e0; }
QDockWidget::title { background:#232528; padding:4px; }
QGroupBox { border:1px solid #44474f; margin-top:8px; } QGroupBox::title { subcontrol-origin:margin; left:8px; }
QStatusBar { background:#232528; }
"""
FLEX = ("off", "redundant", "all")
PALETTE = [(0.45, 0.62, 0.85), (0.9, 0.62, 0.3), (0.45, 0.75, 0.5), (0.8, 0.5, 0.7), (0.85, 0.8, 0.4), (0.5, 0.75, 0.8)]


class Worker(QtCore.QThread):
    progress = QtCore.Signal(float, float)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    moved = QtCore.Signal(object)                # {part: 4x4 matrix} while calculating

    def __init__(self, engine: Engine, scene, t_end, dt):
        super().__init__(); self.setStackSize(64 << 20); self.engine, self.scene, self.t_end, self.dt = engine, scene, t_end, dt; self.cancel = False

    def run(self):
        try:
            def cb(t, te):
                self.progress.emit(t, te); return self.cancel
            last = [0.0]
            def live(poses):
                if time.monotonic() - last[0] > 0.05: last[0] = time.monotonic(); self.moved.emit(poses())
            self.done.emit(self.engine.run(self.scene, self.t_end, self.dt, cb, live if self.scene.settings.get("live") else None))
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(W.QMainWindow):
    def __init__(self, engine: Engine | None = None):
        super().__init__()
        self.setWindowTitle("Motion Analysis"); self.resize(1500, 900); self.setStyleSheet(DARK)
        self.engine = engine or NativeEngine()
        self.project: Project | None = None
        self.actors: dict[str, object] = {}; self.edges: dict[str, object] = {}
        self.pick_cb = None
        self._press = None
        self.frame = 0; self.worker = None; self.curves = []
        self.sel_actor = None
        self.errors = []; self.quiet = False
        self._build_ui()
        self.plotter.interactor.installEventFilter(self)
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self._tick)
        self._update_actions()

    # ------------------------------------------------------------------ UI
    def _place(self, n, M):
        """Part n and its CAD edges."""
        self.actors[n].user_matrix = M
        if n in self.edges: self.edges[n].user_matrix = M

    def _fade(self, n, x):
        self.actors[n].prop.opacity = x
        if n in self.edges: self.edges[n].prop.opacity = x

    def show_edges(self, on):
        for a in self.edges.values(): a.SetVisibility(bool(on))
        self.plotter.render()

    def _act(self, tb, text, slot, name, tip=""):
        a = QtGui.QAction(text, self); a.setObjectName(name); a.setToolTip(tip or text); a.triggered.connect(slot)
        tb.addAction(a); self.menu_actions.append(a); return a

    def _wrap(self):
        """New toolbar row where the next group of buttons no longer fits, so that no button hides behind '...'."""
        x = 0
        for t in self.bars:
            w = t.sizeHint().width(); new = x > 0 and (t is self.second or x + w > self.width()); x = w if new else x + w
            if new != self.toolBarBreak(t): self.insertToolBarBreak(t) if new else self.removeToolBarBreak(t)

    def resizeEvent(self, e):
        super().resizeEvent(e); self._wrap()

    def _build_ui(self):
        self.menu_actions = []
        self.bars = []                                    # groups of buttons; _wrap() puts them in as many rows as the window needs
        def bar(name): t = W.QToolBar(name); t.setObjectName(f"toolbar{len(self.bars) + 1}"); t.setMovable(False); t.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly); self.addToolBar(t); self.bars.append(t); return t
        tb = bar("File")
        self.a_open = self._act(tb, "Open STEP", self.open_step, "act_open_step", "Import a STEP assembly")
        self.a_load = self._act(tb, "Open study", self.open_project, "act_open_project")
        self.a_save = self._act(tb, "Save study", self.save_project, "act_save_project")
        tb = bar("Joints and springs")
        self.a_joint = self._act(tb, "Add joint / motor", self.add_joint, "act_add_joint", "Mate between two parts, optionally driven by a motor")
        self.a_coup = self._act(tb, "Add gear / cam", self.add_coupling, "act_add_coupling", "Gears, rack and pinion, motion ratio or cam between two joints")
        self.a_spring = self._act(tb, "Add spring / damper", self.add_spring, "act_add_spring")
        tb = bar("Loads, contact, events")
        self.a_force = self._act(tb, "Add force / torque", self.add_force, "act_add_force")
        self.a_contact = self._act(tb, "Add contact", self.add_contact, "act_add_contact", "Let parts push on each other, with friction")
        self.a_group = self._act(tb, "Rigid group", self.add_group, "act_add_group", "Let several parts move as one")
        self.a_event = self._act(tb, "Add event", self.add_event, "act_add_event", "Switch a motor, force or joint when something happens")
        self.a_grav = self._act(tb, "Gravity", self.set_gravity, "act_gravity")
        tb = bar("Solve")
        self.a_dof = self._act(tb, "Degrees of freedom", self.show_dof, "act_dof")
        self.a_solve = self._act(tb, "Solve", self.solve, "act_solve", "Run the motion analysis")
        tb = self.second = bar("Results")
        self.a_play = self._act(tb, "Play", self.toggle_play, "act_play")
        self.a_vec = self._act(tb, "Show arrows", self.toggle_vectors, "act_vectors", "Show or hide the arrows chosen under Arrow types"); self.a_vec.setCheckable(True)
        self.a_arrows = self._act(tb, "Arrow types", self.choose_arrows, "act_arrows", "Forces, moments, velocities and more")
        self.a_edges = self._act(tb, "Show edges", self.show_edges, "act_edges", "Show or hide the CAD edges of the parts"); self.a_edges.setCheckable(True); self.a_edges.setChecked(True)
        self.a_sensor = self._act(tb, "Add sensor", self.add_sensor, "act_add_sensor", "Largest value, average and more of a plotted curve, with an alert")
        self.a_plot = self._act(tb, "Plots", lambda: self.plot_dock.setVisible(True), "act_plots")
        tb = bar("Tools")
        self.a_csys = self._act(tb, "Coordinate system", self.add_csys, "act_add_csys", "Own axes for the components in plots")
        self.a_chart = self._act(tb, "Event chart", self.event_chart, "act_event_chart", "Table and time chart of all events")
        self.a_lib = self._act(tb, "Library", self.open_library, "act_library", "Motors, springs and forces saved for other studies")
        self.a_set = self._act(tb, "Settings", self.edit_settings, "act_settings", "Accuracy, units and defaults of the study")
        tb = bar("Check and export")
        self.a_coll = self._act(tb, "Collision check", self.check_collisions, "act_collisions", "Find overlaps between parts over the solved motion")
        self.a_csv = self._act(tb, "Export CSV", self.export_csv, "act_csv")
        self.a_loads = self._act(tb, "Export loads (FEA)", self.export_loads, "act_loads", "Forces, moments, points and inertia loads of every part over time")
        self.a_adams = self._act(tb, "Export ADAMS", self.export_adams, "act_adams", "Dataset (.adm) and command file (.acf) for Adams/Solver")

        self.plotter = QtInteractor(self); self.plotter.set_background("#1b1c1f")
        self.plotter.add_axes()
        cen = W.QWidget(); lay = W.QVBoxLayout(cen); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.plotter.interactor, 1)
        bar = W.QHBoxLayout(); bar.setContentsMargins(6, 2, 6, 4)
        self.slider = W.QSlider(QtCore.Qt.Horizontal); self.slider.setObjectName("time_slider"); self.slider.valueChanged.connect(self.set_frame)
        self.time_lbl = W.QLabel("t = 0.000 s"); self.time_lbl.setObjectName("time_label"); self.time_lbl.setMinimumWidth(110)
        self.speed = W.QComboBox(); self.speed.setObjectName("play_speed"); self.speed.addItems(["1x", "0.5x", "0.25x", "2x"])
        bar.addWidget(W.QLabel("Time")); bar.addWidget(self.slider, 1); bar.addWidget(self.time_lbl); bar.addWidget(self.speed)
        lay.addLayout(bar)
        self.setCentralWidget(cen)

        # model tree
        self.tree = W.QTreeWidget(); self.tree.setObjectName("model_tree"); self.tree.setHeaderLabels(["Model"]); self.tree.itemDoubleClicked.connect(self.edit_item)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu); self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.itemSelectionChanged.connect(self._tree_sel)
        d = W.QDockWidget("Model", self); d.setWidget(self.tree); self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, d); self.model_dock = d
        # study settings
        sw = W.QWidget(); f = W.QFormLayout(sw)
        self.t_end = W.QDoubleSpinBox(); self.t_end.setRange(1e-4, 1e4); self.t_end.setDecimals(4); self.t_end.setValue(2.0); self.t_end.setSuffix(" s"); self.t_end.setObjectName("t_end")
        self.dt = W.QDoubleSpinBox(); self.dt.setRange(1e-5, 10); self.dt.setDecimals(5); self.dt.setValue(0.01); self.dt.setSuffix(" s"); self.dt.setObjectName("dt")
        self.info = W.QLabel("No model"); self.info.setWordWrap(True); self.info.setObjectName("info_label")
        self.analysis = W.QLabel("Press 'Degrees of freedom' or Solve for the mobility report."); self.analysis.setWordWrap(True)
        self.analysis.setObjectName("analysis_label"); self.analysis.setTextFormat(QtCore.Qt.PlainText)
        self.flex = W.QComboBox(); self.flex.setObjectName("flex_mode"); self.flex.addItems(["Rigid", "Bushings if redundant", "Bushings on all joints"])
        self.flex.setToolTip("Rigid: a redundant joint shows zero reaction. Bushings make joints slightly flexible, so redundant joints share the load.")
        fb = W.QPushButton("Bushing stiffness…"); fb.setObjectName("flex_edit"); fb.clicked.connect(self.edit_flex)
        f.addRow("Duration", self.t_end); f.addRow("Output step", self.dt); f.addRow("Joints", self.flex); f.addRow(fb); f.addRow(self.info)
        d2 = W.QDockWidget("Study", self); d2.setWidget(sw); self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, d2); self.study_dock = d2
        sa = W.QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(self.analysis); self.analysis.setAlignment(QtCore.Qt.AlignTop); self.analysis.setMargin(6)
        d3 = W.QDockWidget("Analysis", self); d3.setWidget(sa); self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, d3); self.analysis_dock = d3

        # plots dock
        pw = W.QWidget(); pl = W.QHBoxLayout(pw)
        ctl = W.QFormLayout()
        self.cat = W.QComboBox(); self.cat.setObjectName("plot_cat"); self.cat.addItems(list(CATALOG))
        self.item = W.QComboBox(); self.item.setObjectName("plot_item")
        self.target = W.QComboBox(); self.target.setObjectName("plot_target")
        self.comp = W.QComboBox(); self.comp.setObjectName("plot_comp"); self.comp.addItems(COMPONENTS); self.comp.setCurrentText("Magnitude")
        self.pframe = W.QComboBox(); self.pframe.addItems(["world", "joint"]); self.pframe.setObjectName("plot_frame")
        self.cat.currentTextChanged.connect(self._fill_items); self.item.currentTextChanged.connect(self._fill_targets)
        self.use_com = W.QCheckBox("Use centre of mass"); self.use_com.setChecked(True); self.use_com.setObjectName("plot_use_com")
        from .dialogs import Vec3
        self.pt = Vec3(name="plot_pt", suffix=" mm", stacked=True); self.pt.setEnabled(False)
        self.use_com.toggled.connect(lambda c: self.pt.setEnabled(not c))
        self.ref = W.QComboBox(); self.ref.setObjectName("plot_ref"); self.ref_com = W.QCheckBox("Second point: centre of mass"); self.ref_com.setChecked(True); self.ref_com.setObjectName("plot_ref_com")
        self.pt2 = Vec3(name="plot_pt2", suffix=" mm", stacked=True); self.corner = W.QComboBox(); self.corner.setObjectName("plot_corner"); self.pt3 = Vec3(name="plot_pt3", suffix=" mm", stacked=True)
        self.ref_com.toggled.connect(self._plot_rows); self.ref.currentTextChanged.connect(self._plot_rows)
        def pickb(n, a): b = W.QPushButton("Pick on a face…"); b.setObjectName(n); b.clicked.connect(lambda: self._pick_plot_point(*a)); return b
        self.pick2 = pickb("plot_pick2", (self.pt2, self.ref)); self.pick3 = pickb("plot_pick3", (self.pt3, self.corner))
        pickpt = W.QPushButton("Pick point on a face…"); pickpt.setObjectName("plot_pick_point"); pickpt.clicked.connect(lambda: self._pick_plot_point())
        add = W.QPushButton("Add curve"); add.setObjectName("plot_add"); add.clicked.connect(self.add_curve)
        clr = W.QPushButton("Clear plot"); clr.setObjectName("plot_clear"); clr.clicked.connect(self.clear_curves)
        trace = W.QPushButton("Trace path in 3D"); trace.setObjectName("plot_trace"); trace.clicked.connect(self.trace_path)
        for lab, w in (("Category", self.cat), ("Result", self.item), ("Part / joint / pair", self.target), ("Component", self.comp), ("Reaction frame", self.pframe)):
            ctl.addRow(lab, w)
        self.axes = W.QComboBox(); self.axes.setObjectName("plot_axes"); ctl.addRow("Components in", self.axes); self.against = W.QComboBox(); self.against.setObjectName("plot_x"); self.against.addItems(["Time (s)", "Frame number"]); ctl.addRow("Plot against", self.against)
        for c in (self.axes, self.against, self.cat, self.item, self.target, self.ref, self.corner): c.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon); c.setMinimumContentsLength(12)      # long curve names must not widen the panel
        self.against.activated.connect(lambda _: self._replot())
        ctl.addRow(self.use_com); ctl.addRow("Point (world, t=0)", self.pt); ctl.addRow(pickpt)
        self.plot_ctl = ctl
        for lab, w in (("Seen from part", self.ref), ("", self.ref_com), ("Second point", self.pt2), ("", self.pick2), ("Corner on part", self.corner), ("Corner point", self.pt3), ("", self.pick3)): ctl.addRow(lab, w)
        self.pprop = W.QPushButton("Plot properties…"); self.pprop.setObjectName("plot_properties"); self.pprop.clicked.connect(self.plot_properties); self.pprop.setEnabled(False)
        self.on_right = W.QCheckBox("On the right-hand axis"); self.on_right.setObjectName("plot_right"); ctl.addRow(self.on_right); ctl.addRow(add); ctl.addRow(self.pprop); ctl.addRow(clr); ctl.addRow(trace)
        cw = W.QWidget(); cw.setLayout(ctl)
        self.plot_scroll = W.QScrollArea(); self.plot_scroll.setWidget(cw); self.plot_scroll.setWidgetResizable(True); self.plot_scroll.setMaximumWidth(330); self.plot_scroll.setObjectName("plot_scroll")
        pl.addWidget(self.plot_scroll)
        self.fig = Figure(figsize=(6, 3), facecolor="#2b2d31"); self.ax = self.fig.add_subplot(111); self.ax2 = None; self._style_ax()
        self.canvas = FigureCanvasQTAgg(self.fig); self.canvas.setObjectName("plot_canvas")
        pr = W.QVBoxLayout(); pr.addWidget(NavigationToolbar2QT(self.canvas, self)); pr.addWidget(self.canvas, 1); pl.addLayout(pr, 1)
        self.plot_dock = W.QDockWidget("Results and plots", self); self.plot_dock.setWidget(pw); self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.plot_dock)
        self.progress = W.QProgressBar(); self.progress.setMaximumWidth(220); self.progress.setVisible(False)
        self.cancel_btn = W.QPushButton("Cancel"); self.cancel_btn.setVisible(False); self.cancel_btn.setObjectName("cancel_solve"); self.cancel_btn.clicked.connect(self._cancel)
        self.statusBar().addPermanentWidget(self.progress); self.statusBar().addPermanentWidget(self.cancel_btn)
        self._fill_items(); self._plot_rows()
        self.resizeDocks([self.plot_dock], [250], QtCore.Qt.Vertical)
        self.resizeDocks([self.model_dock, self.study_dock, self.analysis_dock], [230, 150, 230], QtCore.Qt.Vertical)
        self.resizeDocks([self.model_dock], [340], QtCore.Qt.Horizontal)

    def _plot_style(self): return plotstyle.plot_settings(self.project.scene.settings if self.project else {})
    def _style_ax(self): plotstyle.style(self.fig, self.ax, self._plot_style(), self.against.currentText() if self.project else "Time (s)")

    def plot_properties(self):
        sc = self.project.scene; dlg = PlotDialog(self, self._plot_style(), [*self.ax.get_xlim(), *self.ax.get_ylim(), *(self.ax2 or self.ax).get_ylim()], [(c[0], bool(s.get("right"))) for c, s in zip(self.curves, sc.curves)])
        if not dlg.exec(): return
        for s, r in zip(sc.curves, dlg.right()): s["right"] = r
        sc.settings = {**sc.settings, "plot": dlg.result()}; self._replot()
        if dlg.keep.isChecked():
            try: save_defaults(plotstyle.without_own({**load_defaults(), "plot": dlg.result()})); self.statusBar().showMessage("Plot properties saved as defaults for new studies", 8000)
            except (OSError, ValueError) as e: self._msg(f"Could not save the defaults: {e}")

    # ------------------------------------------------------------------ helpers
    def _msg(self, text, title="Motion Analysis"):
        """Errors: written to motion.log and the status bar; a modal box only when not in quiet (test) mode."""
        self.errors.append(text)
        crashlog.log(f"{title}: {text}")
        self.statusBar().showMessage(text.splitlines()[0], 10000)
        if not self.quiet: W.QMessageBox.warning(self, title, text)

    def _names(self): return [p.name for p in self.project.scene.parts] if self.project else []

    def _update_actions(self):
        has = self.project is not None
        for a in (self.a_save, self.a_joint, self.a_coup, self.a_spring, self.a_force, self.a_contact, self.a_event, self.a_group, self.a_csys, self.a_chart, self.pprop, self.a_set, self.a_lib, self.a_adams, self.a_grav, self.a_dof, self.a_solve): a.setEnabled(has)
        res = has and self.project.result is not None
        for a in (self.a_play, self.a_vec, self.a_arrows, self.a_sensor, self.a_coll, self.a_csv, self.a_loads): a.setEnabled(res)
        self.slider.setEnabled(res)

    def _draw_paths(self):
        """Orange line for the curve of every path joint and curve contact; it moves with its part. self.paths: name -> actor, self.path_on: name -> part."""
        for n in getattr(self, "paths", {}): self.plotter.remove_actor(f"path_{n}")
        self.paths, self.path_on = {}, {}; todo = []
        for j in self.project.scene.joints:
            if j.kind in ("path", "curve") and j.path: todo.append((j.name, j.a, j.path["points"], j.path.get("closed")))
            if j.kind == "curve" and j.path2: todo.append((j.name + " (B)", j.b, j.path2["points"], j.path2.get("closed")))
        for f in self.project.scene.forces:
            for k, c in enumerate(f.params.get("curves") or [] if f.kind == "contact" else []):
                for m, p in enumerate(c["pieces"]): todo.append((f"{f.name} ({k + 1}.{m + 1})", c["part"], p, c["closed"] and len(c["pieces"]) == 1))
        self._draw_springs()
        for n, part, P, closed in todo:
            P = np.array(P, float); P = np.vstack([P, P[:1]]) if closed else P; self.path_on[n] = part
            self.paths[n] = self.plotter.add_mesh(pv.lines_from_points(P), color="#ff9500", line_width=5, name=f"path_{n}", pickable=False, reset_camera=False)
            if part in self.actors and self.actors[part].GetUserMatrix(): self.paths[n].SetUserMatrix(self.actors[part].GetUserMatrix())

    def _draw_springs(self):
        """Coils of the springs that are to be shown. self.springs: name -> (force, mesh, L0)."""
        for n in getattr(self, "springs", {}): self.plotter.remove_actor(f"spring_{n}")
        self.springs = {}
        for f in self.project.scene.forces:
            p = f.params
            if f.kind not in ("spring", "torsion") or p.get("display", {}) is None: continue
            L = 0.05 if f.kind == "torsion" else float(np.linalg.norm(np.subtract(p["point_b"], p["point_a"]))); X = self._spring_points(f, L)
            self.springs[f.name] = (f, pv.PolyData(X, coil.faces(len(X) // coil.SIDES)), L); self.plotter.add_mesh(self.springs[f.name][1], color="#c8ccd4", name=f"spring_{f.name}", pickable=False, reset_camera=False)

    def _spring_points(self, f, L, P=None, turn=0.0):
        """P: part -> 4x4 display matrix, None as drawn."""
        p = f.params; D, n, d = coil.sizes(L, p.get("display")); at = lambda part, x, w=1.0: (P[part] @ np.append(x, w))[:3] if P and part in P else np.asarray(x, float)
        if f.kind == "torsion": return coil.tube(coil.spiral(at(p["a"], p["point"]), at(p["a"], p["axis"], 0.0), D, n, turn), d)
        return coil.tube(coil.helix(at(p["a"], p["point_a"]), at(p["b"], p["point_b"]), D, n), d)

    def _move_springs(self, P):
        for f, mesh, L in self.springs.values():
            turn = 0.0
            if f.kind == "torsion":                                    # angle of B against A about the axis
                A, B = (P.get(f.params[k], np.eye(4))[:3, :3] for k in ("a", "b")); R = A.T @ B; u = np.array(f.params["axis"], float); u /= np.linalg.norm(u)
                turn = math.atan2(0.5 * u @ [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], 0.5 * (np.trace(R) - 1))
            mesh.points = self._spring_points(f, L, P, turn)

    def _refresh_tree(self):
        self.tree.clear()
        if not self.project: return
        self._draw_paths()
        sc = self.project.scene
        top = W.QTreeWidgetItem(self.tree, [f"Parts ({len(sc.parts)})"])
        for p in sc.parts:
            it = W.QTreeWidgetItem(top, [f"{p.name}   {p.mass:.4g} kg" + ("   [fixed]" if p.fixed else "")]); it.setData(0, QtCore.Qt.UserRole, ("part", p.name))
        if sc.groups:
            gt = W.QTreeWidgetItem(self.tree, [f"Rigid groups ({len(sc.groups)})"])
            for g in sc.groups: it = W.QTreeWidgetItem(gt, [f"{g.name}: {', '.join(g.members)}"]); it.setData(0, QtCore.Qt.UserRole, ("group", g.name))
        to = {m: g.name for g in sc.groups for m in g.members}
        jt = W.QTreeWidgetItem(self.tree, [f"Joints ({len(sc.joints)})"])
        for j in sc.joints:
            lab = f"{j.name}: {j.kind} {j.a} - {j.b}" + (f"  [motor: {j.motor.kind}]" if j.motor else "") + ("  [bushing]" if j.bushing else "") + (f"  [friction {j.friction['mu']:g}]" if j.friction else "") + ("  [limits]" if j.limits else "") + ("  [ignored: inside a rigid group]" if j.a in to and to[j.a] == to.get(j.b) else "")
            it = W.QTreeWidgetItem(jt, [lab]); it.setData(0, QtCore.Qt.UserRole, ("joint", j.name))
        if sc.couplings:
            ct = W.QTreeWidgetItem(self.tree, [f"Gears, cams, couplings ({len(sc.couplings)})"])
            for c in sc.couplings:
                it = W.QTreeWidgetItem(ct, [f"{c.name}: {c.kind} {c.joint_a} - {c.joint_b}"]); it.setData(0, QtCore.Qt.UserRole, ("coupling", c.name))
        ft = W.QTreeWidgetItem(self.tree, [f"Forces ({len(sc.forces)})"])
        for f in sc.forces:
            it = W.QTreeWidgetItem(ft, [f"{f.name} ({dict(torsion='torsional spring', applied='action-reaction' if f.params.get('reaction') else 'applied').get(f.kind, f.kind)})"]); it.setData(0, QtCore.Qt.UserRole, ("force", f.name))
        if sc.csys:
            ct = W.QTreeWidgetItem(self.tree, [f"Coordinate systems ({len(sc.csys)})"])
            for c in sc.csys: it = W.QTreeWidgetItem(ct, [f"{c.name}: on {c.part}"]); it.setData(0, QtCore.Qt.UserRole, ("csys", c.name))
        if sc.sensors:
            ct = W.QTreeWidgetItem(self.tree, [f"Sensors ({len(sc.sensors)})"])
            for s in sc.sensors:
                x, on = self.sensor_text(s); it = W.QTreeWidgetItem(ct, [x]); it.setData(0, QtCore.Qt.UserRole, ("sensor", s.name))
                if on: it.setForeground(0, QtGui.QColor("#ff8a80"))
        if sc.events:
            et = W.QTreeWidgetItem(self.tree, [f"Events ({len(sc.events)})"])
            for e in sc.events:
                a = e.action; it = W.QTreeWidgetItem(et, [f"{e.name}: {e.trigger['kind']} -> " + ("stop the study" if a["on"] == "study" else f"{a['target']} {a['op']}")]); it.setData(0, QtCore.Qt.UserRole, ("event", e.name))
        self.tree.expandAll()
        self._fill_targets()
        if getattr(self, "chart", None) is not None and self.chart.isVisible(): self.chart.show_events(sc, self.project.result)

    def _fill_items(self):
        self.item.blockSignals(True); self.item.clear(); self.item.addItems([e[0] for e in CATALOG[self.cat.currentText()]]); self.item.blockSignals(False)
        self._fill_targets()

    def _fill_targets(self):
        if not self.item.currentText(): return
        kind = next(e[1] for e in CATALOG[self.cat.currentText()] if e[0] == self.item.currentText())
        self.target.clear(); it = self.item.currentText(); old = self.comp.currentText(); cs = list(components(it))
        if cs != [self.comp.itemText(k) for k in range(self.comp.count())]: self.comp.clear(); self.comp.addItems(cs); self.comp.setCurrentText(old if old in cs else "Magnitude" if "Magnitude" in cs else cs[0])
        for c in (self.ref, self.corner):
            if [c.itemText(k) for k in range(1, c.count())] != self._names(): c.clear(); c.addItems([GROUND] + self._names())
        self._plot_rows()
        if not self.project: return
        sc = self.project.scene; done = self.project.result; ran = lambda n: done is None or n in done.joint_names          # joints inside a rigid group have no results
        if kind == "part": self.target.addItems([p.name for p in sc.parts])
        elif kind == "energy": self.target.addItems([ALL] + [p.name for p in sc.parts if not p.fixed])
        elif kind == "joint": self.target.addItems([j.name for j in sc.joints if ran(j.name)] + [c.name for c in sc.couplings if c.kind in ("gear", "rack")])
        elif kind == "jointfric": self.target.addItems([j.name for j in sc.joints if j.friction and ran(j.name)])
        elif kind == "stop": self.target.addItems([j.name for j in sc.joints if j.limits and ran(j.name)])
        elif kind == "motion": self.target.addItems([j.name for j in sc.joints if j.kind in MOTOR_JOINTS and ran(j.name)])
        elif kind == "coupling": self.target.addItems([c.name for c in sc.couplings])
        elif kind == "motor": self.target.addItems([j.name for j in sc.joints if j.motor and ran(j.name)])
        elif kind == "contact" and self.project.result is not None:
            for k in self.project.result.contact_force: a, b = k.split(" | "); self.target.addItems([k, f"{b} | {a}"])
        self.target.setEnabled(kind != "none"); self.comp.setEnabled(kind in ("part", "joint", "contact", "jointfric", "stop") and it != "Angle from 3 points"); self.pframe.setEnabled(kind == "joint")

    def _plot_rows(self, *_):
        it = self.item.currentText(); r = uses_reference(it); ang = it == "Angle from 3 points"; pt = it in KINEMATIC[:3] and self.ref.currentText() != GROUND
        for w, on in ((self.ref, r), (self.ref_com, pt), (self.pt2, ang or (pt and not self.ref_com.isChecked())), (self.pick2, ang or (pt and not self.ref_com.isChecked())), (self.corner, ang), (self.pt3, ang), (self.pick3, ang)):
            self.plot_ctl.setRowVisible(w, on)
        cs = [c.name for c in self.project.scene.csys] if self.project else []; std = "the axes chosen above"; old = self.axes.currentText()
        if [self.axes.itemText(k) for k in range(self.axes.count())] != [std] + cs: self.axes.clear(); self.axes.addItems([std] + cs); self.axes.setCurrentText(old if old in cs else std)
        kind = next((e[1] for e in CATALOG[self.cat.currentText()] if e[0] == it), ""); self.plot_ctl.setRowVisible(self.axes, bool(cs) and (kind in ("joint", "contact", "jointfric") or it in KINEMATIC or "momentum" in it))
        self.plot_ctl.labelForField(self.ref).setText("Second point on" if ang else "Seen from part")

    # ------------------------------------------------------------------ file
    def open_step(self, checked=False, path=None):
        if path is None:
            path, _ = W.QFileDialog.getOpenFileName(self, "Open STEP assembly", "", "STEP (*.step *.stp)")
        if not path: return
        try:
            self.statusBar().showMessage("Importing…"); W.QApplication.processEvents()
            pr = Project.from_step(path); pr.scene.settings = load_defaults()
        except Exception as e:
            self._msg(f"Could not import {path}:\n{e}"); return
        self._set_project(pr)

    def _set_project(self, pr):
        self.timer.stop(); self.project = pr
        self.t_end.setValue(pr.scene.t_end); self.dt.setValue(pr.scene.dt); self.flex.setCurrentIndex(FLEX.index(pr.scene.flex_mode))
        self._show_geometry(); self._refresh_tree(); self._update_actions(); self.refresh_curves()
        self.slider.setRange(0, 0)
        self.statusBar().showMessage(f"{len(pr.scene.parts)} parts loaded", 5000)

    def _show_geometry(self):
        self.plotter.clear(); self.plotter.add_axes(); self.actors = {}; self.edges = {}; self.sel_actor = None
        for k, g in enumerate(self.project.geoms):
            faces = np.hstack([np.full((len(g.tris), 1), 3), g.tris]).ravel()
            mesh = pv.PolyData(g.verts, faces)
            col = g.color if g.color else PALETTE[k % len(PALETTE)]
            self.actors[g.name] = self.plotter.add_mesh(mesh, color=col, smooth_shading=False, show_edges=False, name=f"part_{g.name}")
            if g.edges:
                n = np.cumsum([0] + [len(e) for e in g.edges]); L = pv.PolyData(np.vstack(g.edges), lines=np.concatenate([np.r_[len(e), np.arange(a, a + len(e))] for a, e in zip(n, g.edges)]))
                dark = np.dot(pv.Color(col).float_rgb, (.299, .587, .114)) < 0.25        # light lines on dark parts
                a = self.edges[g.name] = self.plotter.add_mesh(L, color="#737a84" if dark else "#0c0d0f", line_width=1.6, lighting=False, name=f"edges_{g.name}", pickable=False, reset_camera=False)
                a.mapper.SetResolveCoincidentTopologyToPolygonOffset(); a.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-2, -2); a.SetVisibility(self.a_edges.isChecked())
        self.plotter.view_isometric(); self.plotter.reset_camera()
        QtCore.QTimer.singleShot(0, lambda: (self.plotter.reset_camera(), self.plotter.camera.Zoom(1.5), self.plotter.render()))
        self.info.setText(f"{self.project.scene.step_path.replace(chr(92), '/').rsplit('/', 1)[-1]}\n{len(self.actors)} parts")

    def save_project(self):
        path, _ = W.QFileDialog.getSaveFileName(self, "Save study", self.project.path or "", "Motion study (*.motion)")
        if path:
            self._read_study(); self.project.save(path)

    def open_project(self, checked=False, path=None):
        if path is None:
            path, _ = W.QFileDialog.getOpenFileName(self, "Open study", "", "Motion study (*.motion)")
        if path:
            try: self._set_project(Project.load(path))
            except Exception as e: self._msg(f"Could not open study:\n{e}")

    def _read_study(self):
        self.project.scene.t_end, self.project.scene.dt = self.t_end.value(), self.dt.value()
        self.project.scene.flex_mode = FLEX[self.flex.currentIndex()]

    # ------------------------------------------------------------------ picking
    def eventFilter(self, obj, ev):
        if obj is self.plotter.interactor and self.project:
            t = ev.type()
            if t == QtCore.QEvent.MouseButtonPress and ev.button() == QtCore.Qt.LeftButton:
                self._press = ev.position()
            elif t == QtCore.QEvent.MouseButtonRelease and ev.button() == QtCore.Qt.LeftButton and self._press is not None:
                if (ev.position() - self._press).manhattanLength() < 4:
                    self._click(ev.position())
                self._press = None
        return False

    def pick_at(self, pos):
        """Part name, face id, FaceInfo, picked point under widget position pos (QPointF), or None."""
        dpr = self.plotter.interactor.devicePixelRatioF()
        x, y = pos.x() * dpr, (self.plotter.interactor.height() - pos.y()) * dpr
        picker = vtk.vtkCellPicker(); picker.SetTolerance(1e-4)
        if not picker.Pick(x, y, 0, self.plotter.renderer): return None
        act = picker.GetActor()
        for name, a in self.actors.items():
            if a is act:
                g = self.project.geom(name); cid = picker.GetCellId()
                fid = int(g.tri_face[cid]); return name, fid, g.faces[fid], np.array(picker.GetPickPosition())
        return None

    def _click(self, pos):
        hit = self.pick_at(pos)
        if self.pick_cb is not None:
            cb, self.pick_cb = self.pick_cb, None
            self.statusBar().clearMessage()
            if hit and self.pick_edge:                              # nearest edge of the clicked part, in the position drawn
                m = self.actors[hit[0]].GetUserMatrix(); p = np.append(hit[3], 1.0)
                if m is not None: p = np.linalg.solve(np.array([[m.GetElement(a, b) for b in range(4)] for a in range(4)]), p)
                try: cb((outline if self.pick_edge == "outline" else edge_path)(self.project.geom(hit[0]).shape, p[:3]), hit[0])
                except Exception as ex: cb(None, None); self.statusBar().showMessage(f"No usable edge: {ex}")
            elif hit: cb(hit[2], hit[0])
            else: cb(None, None)
            self._clear_highlight(); return
        if hit:
            self._highlight(hit[0], hit[1])
            self.select_part(hit[0])
            fi = hit[2]
            self.statusBar().showMessage(f"{hit[0]}: {fi.kind} face" + (f", radius {fi.radius*1e3:.3f} mm" if fi.kind == "cylinder" else "") +
                                         f", axis ({fi.axis[0]:.3f}, {fi.axis[1]:.3f}, {fi.axis[2]:.3f}), point (mm) ({fi.point[0]*1e3:.3f}, {fi.point[1]*1e3:.3f}, {fi.point[2]*1e3:.3f})")
        else:
            self._clear_highlight()

    pick_edge = False

    def request_pick(self, cb, edge=False):
        self.pick_edge = edge
        def wrapped(info, part):
            cb(info, part)
        self.pick_cb = wrapped
        self.statusBar().showMessage("Click a flat face in the 3D view, near the outline wanted…" if edge == "outline" else "Click next to an edge in the 3D view…" if edge else "Click a face in the 3D view (cylinder: its axis; plane: its centre and normal)…")

    def _highlight(self, part, fid):
        self._clear_highlight()
        g = self.project.geom(part)
        tris = g.tris[g.tri_face == fid]
        faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
        m = pv.PolyData(g.verts, faces).extract_cells(np.arange(len(tris))) if False else pv.PolyData(g.verts, faces)
        act = self.plotter.add_mesh(m, color="#ffd400", name="highlight", pickable=False)
        act.SetUserMatrix(self.actors[part].GetUserMatrix()) if self.actors[part].GetUserMatrix() else None
        self.sel_actor = act

    def _clear_highlight(self):
        if self.sel_actor is not None:
            self.plotter.remove_actor("highlight"); self.sel_actor = None

    def select_part(self, name):
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for k in range(top.childCount()):
                if top.child(k).data(0, QtCore.Qt.UserRole) == ("part", name):
                    self.tree.setCurrentItem(top.child(k)); return

    def _tree_sel(self):
        it = self.tree.currentItem()
        if not it or not self.project: return
        d = it.data(0, QtCore.Qt.UserRole)
        for n in self.actors:
            self._fade(n, 1.0 if not d or d[0] != "part" or d[1] == n else 0.35)
        self.plotter.render()

    # ------------------------------------------------------------------ editing
    def _next(self, base, items): 
        n = len(items) + 1
        names = {x.name for x in items}
        while f"{base}{n}" in names: n += 1
        return f"{base}{n}"

    def add_joint(self):
        sc = self.project.scene
        dlg = JointDialog(self, self._names(), request_pick=self.request_pick, next_name=self._next("Joint", sc.joints), results=offered(sc, MOTOR_JOINTS, LINEAR))
        if dlg.exec():
            j = dlg.result()
            if j.a == j.b: self._msg("A joint needs two different parts."); return
            if self._taken(j.name): return
            sc.joints.append(j); self._refresh_tree()

    def _taken(self, name, old=None):
        sc = self.project.scene
        if name != old and name in [x.name for x in sc.joints + sc.couplings]: self._msg("A joint or coupling with this name exists."); return True
        return False

    def add_coupling(self):
        sc = self.project.scene
        dlg = CouplingDialog(self, sc.joints, next_name=self._next("Coupling", sc.couplings))
        if dlg.exec():
            c = dlg.result()
            if not self._taken(c.name): sc.couplings.append(c); self._refresh_tree()

    def edit_flex(self):
        if not self.project: return
        dlg = BushingDialog(self, self.project.scene.flex)
        if dlg.exec(): self.project.scene.flex = dlg.box.get()

    def add_spring(self):
        sc = self.project.scene
        dlg = SpringDialog(self, self._names(), request_pick=self.request_pick, next_name=self._next("Spring", sc.forces))
        if dlg.exec(): sc.forces.append(dlg.result()); self._refresh_tree()

    def add_force(self):
        sc = self.project.scene
        dlg = ForceDialog(self, self._names(), next_name=self._next("Force", sc.forces), results=offered(sc, MOTOR_JOINTS, LINEAR))
        if dlg.exec(): sc.forces.append(dlg.result()); self._refresh_tree()

    def add_contact(self):
        sc = self.project.scene
        dlg = ContactDialog(self, self._names(), next_name=self._next("Contact", sc.forces), request_pick=self.request_pick)
        if dlg.exec(): sc.forces.append(dlg.result()); self._refresh_tree()

    def add_group(self):
        sc = self.project.scene; dlg = GroupDialog(self, sc, next_name=self._next("Group", sc.groups))
        if dlg.exec(): sc.groups.append(dlg.result()); self._refresh_tree()

    def add_csys(self):
        sc = self.project.scene; dlg = CsysDialog(self, sc, None, self.request_pick, self._next("Axes", sc.csys))
        if dlg.exec(): sc.csys.append(dlg.result()); self._refresh_tree(); self._plot_rows()

    def add_sensor(self):
        sc = self.project.scene
        if not sc.curves: self._msg("Add the result to the plot first. A sensor watches one of the curves."); return
        dlg = self._sensor_dialog(None)
        if dlg.exec(): sc.sensors.append(dlg.result()); self._sensors_changed()

    def _sensor_dialog(self, s):
        sc = self.project.scene; res = self.project.result
        def value(x):
            if self.project.result is None: raise ValueError("solve first")
            return sensor(self.project.result, self.project, x)
        return SensorDialog(self, sc, list(zip(sc.curves, [c[0] for c in self.curves])) if res is not None else [], value, s, self._next("Sensor", sc.sensors))

    def _sensors_changed(self):
        self._refresh_tree()
        if self.project.result is not None and getattr(self, "_last", None): self._set_analysis(*self._last)

    def sensor_text(self, s):
        """(text, alert) of a sensor for the last run."""
        if self.project.result is None: return f"{s.name}: {s.what}, not solved yet", False
        try: v, on, lab = sensor(self.project.result, self.project, s)
        except Exception as ex: return f"{s.name}: no value ({ex})", True
        lim = {"": "", "above": f", limit {s.low:g}", "below": f", limit {s.high:g}"}.get(s.alert, f", limits {s.low:g} and {s.high:g}")
        return f"{s.name}: {s.what} {v:.6g}, {lab}" + (f"   ALERT: {s.alert}{lim}" if on else ""), on

    def add_event(self):
        sc = self.project.scene; dlg = EventDialog(self, sc, next_name=self._next("Event", sc.events))
        if dlg.exec(): sc.events.append(dlg.result()); self._refresh_tree()

    def event_chart(self):
        if getattr(self, "chart", None) is None:
            self.chart = EventChart(self); self.chart.setStyleSheet(DARK); self.chart.edit.connect(lambda n: self._edit_named("event", n))
        self.chart.show_events(self.project.scene, self.project.result); self.chart.show(); self.chart.raise_()

    def _edit_named(self, kind, name):
        it = W.QTreeWidgetItem([name]); it.setData(0, QtCore.Qt.UserRole, (kind, name)); self.edit_item(it)

    def edit_settings(self):
        sc = self.project.scene; dlg = SettingsDialog(self, sc.settings)
        if not dlg.exec(): return
        new, old = dlg.result(), sc.settings
        if new["mesh_tol"] != old["mesh_tol"]: sc.collision.clear()
        if new["units"] != old["units"] and self.project.result is not None:
            was = [self._unit_of(s) for s in sc.sensors]; sc.settings = new
            for s, a in zip(sc.sensors, was):                      # the limits keep their size
                b = self._unit_of(s)
                if a and b: s.low *= b / a; s.high *= b / a
        sc.settings = new; self.refresh_curves(); self._sensors_changed()
        if dlg.keep.isChecked():
            try: save_defaults(plotstyle.without_own(new)); self.statusBar().showMessage("Saved as defaults for new studies", 8000)
            except OSError as e: self._msg(f"Could not save the defaults: {e}")

    def _unit_of(self, s):
        """Size of the unit of a sensor's curve against the program's own unit."""
        try: lab = raw_curve(self.project.result, self.project, s.curve)[2]; return in_units(self.project.scene.settings["units"], lab[lab.rfind("(") + 1:-1])[0]
        except Exception: return None

    def _event_names(self, on, old, new):
        """Events follow a renamed joint, force or event; new=None removes the events that used it."""
        sc = self.project.scene; gone = []
        for e in sc.events:
            t, a = e.trigger, e.action; k = {"joint": "joint", "event": "event"}.get(on); hit = k and t["kind"] == k and t.get(k) == old; act = a["on"] in (("joint", "motor") if on == "joint" else (on,)) and a.get("target") == old
            if (hit or act) and new is None: gone.append(e.name)
            if hit and new: t[k] = new
            if act and new: a["target"] = new
        sc.events = [e for e in sc.events if e.name not in gone]
        for n in gone: gone = gone + self._event_names("event", n, None)
        return gone

    def check_collisions(self):
        dlg = CollisionDialog(self, self.project); dlg.show_hit.connect(self._show_overlap); dlg.setAttribute(QtCore.Qt.WA_DeleteOnClose); dlg.setStyleSheet(DARK); self.a_solve.setEnabled(False)
        dlg.finished.connect(lambda _: self._update_actions()); dlg.show(); self.coll = dlg

    def _show_overlap(self, h):
        self.plotter.remove_actor("overlap", render=False)
        for n in self.actors: self._fade(n, 1.0 if h is None else 0.15)
        if h is not None:
            self.set_frame(h["frame"]); m = pv.PolyData(h["verts"], np.column_stack([np.full(len(h["faces"]), 3), h["faces"]]).ravel())
            self.plotter.add_mesh(m, color="#ff3b30", name="overlap", lighting=False, opacity=0.99, reset_camera=False, pickable=False)
            # 0.99: drawn after the see-through parts, so they do not hide it
            self.plotter.camera.focal_point = h["centre"]
        self.plotter.render()

    def set_gravity(self):
        sc = self.project.scene
        old = next((f for f in sc.forces if f.kind == "gravity"), None)
        dlg = GravityDialog(self, old, self.request_pick)
        if dlg.exec():
            sc.forces = [f for f in sc.forces if f.kind != "gravity"] + [dlg.result()]; self._refresh_tree()

    def edit_item(self, item, col=0):
        d = item.data(0, QtCore.Qt.UserRole)
        if not d: return
        sc = self.project.scene
        if d[0] == "part":
            p = sc.part(d[1]); dlg = PartDialog(self, p)
            if dlg.exec(): dlg.apply(p); self.project.update_mass_properties(); self._refresh_tree()
        elif d[0] == "joint":
            k = next(i for i, j in enumerate(sc.joints) if j.name == d[1])
            dlg = JointDialog(self, self._names(), sc.joints[k], self.request_pick, results=offered(sc, MOTOR_JOINTS, LINEAR))
            if dlg.exec():
                j = dlg.result()
                if j.a == j.b: self._msg("A joint needs two different parts."); return
                if self._taken(j.name, d[1]): return
                for c in sc.couplings:                       # couplings follow a renamed joint
                    if c.joint_a == d[1]: c.joint_a = j.name
                    if c.joint_b == d[1]: c.joint_b = j.name
                self._event_names("joint", d[1], j.name)
                kinds = {e[0]: e[1] for x in CATALOG.values() for e in x}
                for q in sc.curves + [s.curve for s in sc.sensors]:
                    if q["target"] == d[1] and kinds.get(q["name"]) in ("joint", "jointfric", "stop", "motion", "motor"): q["target"] = j.name
                sc.joints[k] = j; self._refresh_tree()
        elif d[0] == "coupling":
            k = next(i for i, c in enumerate(sc.couplings) if c.name == d[1])
            dlg = CouplingDialog(self, sc.joints, sc.couplings[k])
            if dlg.exec():
                c = dlg.result()
                if not self._taken(c.name, d[1]): sc.couplings[k] = c; self._refresh_tree()
        elif d[0] == "force":
            k = next(i for i, f in enumerate(sc.forces) if f.name == d[1]); f = sc.forces[k]
            dlg = self._force_dialog(f)
            if dlg.exec(): sc.forces[k] = dlg.result(); self._event_names("force", d[1], sc.forces[k].name); self._refresh_tree()
        elif d[0] == "group":
            k = next(i for i, g in enumerate(sc.groups) if g.name == d[1]); dlg = GroupDialog(self, sc, sc.groups[k])
            if dlg.exec(): sc.groups[k] = dlg.result(); self._refresh_tree()
        elif d[0] == "csys":
            k = next(i for i, c in enumerate(sc.csys) if c.name == d[1]); dlg = CsysDialog(self, sc, sc.csys[k], self.request_pick)
            if dlg.exec():
                sc.csys[k] = c = dlg.result()
                for q in sc.curves + [s.curve for s in sc.sensors]:
                    if q.get("axes") == d[1]: q["axes"] = c.name
                self._plot_rows(); self.refresh_curves(); self._sensors_changed()
        elif d[0] == "sensor":
            k = next(i for i, s in enumerate(sc.sensors) if s.name == d[1]); dlg = self._sensor_dialog(sc.sensors[k])
            if dlg.exec(): sc.sensors[k] = dlg.result(); self._sensors_changed()
        elif d[0] == "event":
            k = next(i for i, e in enumerate(sc.events) if e.name == d[1]); dlg = EventDialog(self, sc, sc.events[k])
            if dlg.exec(): sc.events[k] = dlg.result(); self._event_names("event", d[1], sc.events[k].name); self._refresh_tree()

    def _force_dialog(self, f):
        return {"spring": lambda: SpringDialog(self, self._names(), f, self.request_pick), "applied": lambda: ForceDialog(self, self._names(), f, results=offered(self.project.scene, MOTOR_JOINTS, LINEAR)),
                "contact": lambda: ContactDialog(self, self._names(), f, request_pick=self.request_pick), "gravity": lambda: GravityDialog(self, f, self.request_pick), "torsion": lambda: SpringDialog(self, self._names(), f, self.request_pick)}[f.kind]()
    def _tree_menu(self, pos):
        it = self.tree.itemAt(pos)
        if not it or not it.data(0, QtCore.Qt.UserRole): return
        m = W.QMenu(self); m.setObjectName("tree_menu"); a_e = m.addAction("Edit…"); a_l = m.addAction("Add to library…"); a_d = m.addAction("Delete")
        d = it.data(0, QtCore.Qt.UserRole); a_d.setEnabled(d[0] != "part"); a_l.setVisible(d[0] == "force" or d[0] == "joint" and any(j.name == d[1] and j.motor for j in self.project.scene.joints))
        r = m.exec(self.tree.viewport().mapToGlobal(pos))
        if r is a_e: self.edit_item(it)
        elif r is a_d: self.delete_item(d)
        elif r is a_l: self.to_library(d)

    def to_library(self, d):
        """Saves the motor of a joint, or a force, spring, contact law, in the library."""
        sc = self.project.scene; j = next((j for j in sc.joints if d == ("joint", j.name)), None); e = library.element(j.motor, j.kind) if j else library.element(next(f for f in sc.forces if f.name == d[1]))
        q = W.QInputDialog(self); q.setObjectName("library_name"); q.setWindowTitle("Add to library"); q.setLabelText(f"Name for this element ({library.label(e)}):"); q.setTextValue(d[1])
        while q.exec():
            n = q.textValue()
            try: library.save(n, e, replace=n == getattr(q, "again", None)); self.statusBar().showMessage(f"'{n.strip()}' saved in the library", 8000); return
            except FileExistsError as ex: q.again = n; q.setLabelText(f"{ex}. Press OK again to replace it, or type another name:")
            except (OSError, ValueError) as ex: q.setLabelText(f"Not saved: {ex}")

    def open_library(self):
        sc = self.project.scene; dlg = LibraryDialog(self, sc)
        if not dlg.exec(): return
        n, e, jn = dlg.choice
        if e["type"] == "motor":
            k = next(i for i, j in enumerate(sc.joints) if j.name == jn); j = copy.deepcopy(sc.joints[k]); j.motor = MotorDef(**copy.deepcopy(e["data"])); d = JointDialog(self, self._names(), j, self.request_pick, results=offered(sc, MOTOR_JOINTS, LINEAR))
            if d.exec():
                j = d.result()
                if j.a == j.b: self._msg("A joint needs two different parts."); return
                j.name = jn; sc.joints[k] = j; self._refresh_tree()
            return
        f, gone = library.place(e, sc, n if n not in {x.name for x in sc.forces} else self._next(n + " ", sc.forces)); d = self._force_dialog(f)
        if gone and hasattr(d, "err"): d.err.setText("This study has no part " + ", ".join(f"'{x}'" for x in gone) + ". Choose the parts and points.")
        if not d.exec(): return
        f = d.result()
        if self._taken(f.name, None): return
        if f.kind == "gravity": sc.forces = [x for x in sc.forces if x.kind != "gravity"]
        sc.forces.append(f); self._refresh_tree()

    def delete_item(self, d):
        sc = self.project.scene
        if d[0] == "joint":
            sc.joints = [j for j in sc.joints if j.name != d[1]]
            gone = [c.name for c in sc.couplings if d[1] in (c.joint_a, c.joint_b)]
            sc.couplings = [c for c in sc.couplings if c.name not in gone]
            gone += self._event_names("joint", d[1], None)
            if gone: self.statusBar().showMessage("Also removed: " + ", ".join(gone), 10000)
        elif d[0] == "coupling": sc.couplings = [c for c in sc.couplings if c.name != d[1]]
        elif d[0] == "csys": sc.csys = [c for c in sc.csys if c.name != d[1]]; self._plot_rows(); self.refresh_curves()
        elif d[0] == "sensor": sc.sensors = [s for s in sc.sensors if s.name != d[1]]; self._sensors_changed(); return
        elif d[0] == "group": sc.groups = [g for g in sc.groups if g.name != d[1]]
        elif d[0] in ("force", "event"):
            setattr(sc, d[0] + "s", [f for f in getattr(sc, d[0] + "s") if f.name != d[1]]); gone = self._event_names(d[0], d[1], None)
            if gone: self.statusBar().showMessage("Also removed: " + ", ".join(gone), 10000)
        self._refresh_tree()

    def show_dof(self):
        try:
            self._read_study(); self.project.prepare_collision(); M = self.engine.build_model(self.project.scene); dof, red = M.dof(); rep = M.redundancy_report()
        except Exception as e:
            self._msg(f"Cannot analyse: {e}"); return
        self._set_analysis(dof, red, rep)

    def _set_analysis(self, dof, red, rep, res=None):
        txt = f"Degrees of freedom (motors applied): {dof}\nRedundant constraint rows: {red}"
        if rep:
            txt += "\nZero reaction force/moment assigned in (redundant): " + ", ".join(f"{n} ({d} of {t} rows)" for n, (d, t) in rep.items())
            txt += "\nWhich joint of a dependent set is blamed follows the order the joints were added. Reactions there are not reliable; remove the redundancy (joints that lock less, such as inline or spherical) or choose bushings under Study."
        if res is not None:
            alarms = [self.sensor_text(s) for s in self.project.scene.sensors]
            if alarms: txt += "\nSensors:" + "".join("\n  " + a for a, _ in alarms)
            if any(on for _, on in alarms): self.statusBar().showMessage("Sensor alert: " + "; ".join(a for a, on in alarms if on))
            elif self.statusBar().currentMessage().startswith("Sensor alert"): self.statusBar().clearMessage()
            if res.events: txt += "\nEvents:" + "".join(f"\n  t = {e['t']:.4f} s: {e['event']} ({e['action']})" for e in res.events[:100])
            for n in res.notes: txt += "\nNote: " + n
            if res.shared: txt += "\nLoads not determined by rigid body mechanics (one possible split is shown): " + ", ".join(res.shared)
            if res.impacts:
                txt += f"\nImpacts: {len(res.impacts)}" + "".join(f"\n  t = {x['t']:.4f} s: {x['a']} - {x['b']}" + (f", stop of '{x['stop']}'" if x.get('stop') else "") + (f", {np.linalg.norm(x['impulse']):.4g} N·s" if np.any(x['impulse']) else f", {np.linalg.norm(x['moment']):.4g} N·m·s") + f", at {x['speed'] * 1e3:.4g} mm/s" for x in res.impacts[:50])
        self.analysis.setText(txt)

    # ------------------------------------------------------------------ solve
    def solve(self):
        if self.worker is not None: return
        self._read_study(); sc = self.project.scene
        if not sc.joints and not sc.forces: self._msg("Add joints, forces or gravity first."); return
        try: self.project.prepare_collision()
        except Exception as e: self._msg(f"Cannot prepare contact geometry: {e}"); return
        self.timer.stop()
        self.worker = Worker(self.engine, sc, sc.t_end, sc.dt)
        self.worker.progress.connect(self._progress); self.worker.done.connect(self._solved); self.worker.failed.connect(self._failed); self.worker.moved.connect(self._show_poses)
        self.progress.setVisible(True); self.cancel_btn.setVisible(True); self.a_solve.setEnabled(False)
        self.worker.start()

    def _cancel(self):
        if self.worker: self.worker.cancel = True

    def _progress(self, t, te):
        self.progress.setMaximum(1000); self.progress.setValue(int(1000 * t / te)); self.statusBar().showMessage(f"Solving… t = {t:.3f} s")

    def _show_poses(self, P):
        if self.worker is None: return                          # a late message; the results are already on screen
        for n, m in P.items(): self._place(n, m)
        for n, p in self.path_on.items():
            if p in P: self.paths[n].user_matrix = P[p]
        for n in [a for a in list(self.plotter.actors) if str(a).startswith("rvec_")]: self.plotter.remove_actor(n, render=False)
        self.plotter.render()

    def _end_worker(self):
        self.worker.wait()                                     # the thread must have ended before its object goes away
        self.worker = None; self.progress.setVisible(False); self.cancel_btn.setVisible(False); self._update_actions()

    def _failed(self, tb):
        self._end_worker(); self._back(); self._msg("The calculation failed:\n\n" + tb.splitlines()[-1] + "\n\n" + tb[-1500:])

    def _back(self):
        """Parts to where the results on screen (or the start pose) have them."""
        if self.project.result is not None: self.set_frame(self.frame); return
        for a in list(self.actors.values()) + list(self.edges.values()) + list(self.paths.values()): a.user_matrix = np.eye(4)
        self.plotter.render()

    def _solved(self, res):
        self._end_worker()
        self.project.result = res
        self.slider.blockSignals(True); self.slider.setRange(0, len(res.t) - 1); self.slider.setValue(0); self.slider.blockSignals(False)
        self.frame = 0; self.set_frame(0); self._update_actions(); self._fill_targets()
        msg = f"Solved: {len(res.t)} frames, {res.dof} DOF, max constraint error {res.constraint_residual.max():.2e} m"
        if res.warnings: msg += "  |  " + "  ".join(res.warnings)
        self.statusBar().showMessage(msg)
        self._last = (res.dof, res.redundant, res.redundancy, res); self.refresh_curves(); self._refresh_tree(); self._set_analysis(*self._last)

    # ------------------------------------------------------------------ animation
    def set_frame(self, k):
        res = self.project.result if self.project else None
        if res is None: return
        k = int(min(max(k, 0), len(res.t) - 1)); self.frame = k
        now = {}
        for p in self.project.scene.parts:
            i = res.body(p.name); A = quat_to_mat(res.q[k, i]); r0 = res.r[0, i]
            M = np.eye(4); M[:3, :3] = A; M[:3, 3] = res.r[k, i] - A @ r0
            self._place(p.name, M); now[p.name] = M
            for n, on in self.path_on.items():
                if on == p.name: self.paths[n].user_matrix = M
        self._move_springs(now); self.time_lbl.setText(f"t = {res.t[k]:.3f} s")
        if self.slider.value() != k:
            self.slider.blockSignals(True); self.slider.setValue(k); self.slider.blockSignals(False)
        self._draw_vectors(); self._move_cursor()
        self.plotter.render()

    def toggle_play(self):
        if self.timer.isActive(): self.timer.stop(); self.a_play.setText("Play")
        else:
            res = self.project.result
            if self.frame >= len(res.t) - 1: self.frame = 0
            self.a_play.setText("Pause"); self._set_timer()

    def _set_timer(self):
        res = self.project.result; dt = float(res.t[1] - res.t[0]) if len(res.t) > 1 else 0.01
        sp = float(self.speed.currentText().rstrip("x"))
        self.timer.start(max(15, int(1000 * dt / sp)))

    def _tick(self):
        res = self.project.result
        if self.frame + 1 >= len(res.t): self.timer.stop(); self.a_play.setText("Play"); return
        self.set_frame(self.frame + 1)

    def toggle_vectors(self):
        if not self.a_vec.isChecked():
            for n in [a for a in list(self.plotter.actors) if str(a).startswith("rvec_")]: self.plotter.remove_actor(n)
        self._draw_vectors(); self.plotter.render()

    ARROWS = {"reaction force": "#ff4040", "reaction moment": "#ffb340", "contact force": "#ff66cc", "displacement": "#c0c0c0", "velocity": "#40c4ff", "acceleration": "#7dff6b", "angular velocity": "#b48cff"}
    arrows, arrow_size = ("reaction force",), 25.0

    def choose_arrows(self):
        dlg = ArrowDialog(self, self.ARROWS, self.arrows, self.arrow_size)
        if dlg.exec():
            self.arrows = tuple(n for n, w in dlg.w.items() if w.isChecked()); self.arrow_size = dlg.size.value()
            if not self.a_vec.isChecked(): self.a_vec.setChecked(True)
            for n in [a for a in list(self.plotter.actors) if str(a).startswith("rvec_")]: self.plotter.remove_actor(n)
            self._draw_vectors(); self.plotter.render()

    def arrow_data(self, kind):
        """{name: (points over time, vectors over time)} in SI units, world axes."""
        res = self.project.result
        if kind in ("reaction force", "reaction moment"):
            V = res.joint_force if kind == "reaction force" else res.joint_moment; return {n: (res.joint_point[:, k], V[:, k]) for k, n in enumerate(res.joint_names)}
        if kind == "contact force": return {n: (res.contact_point[n], f) for n, f in res.contact_force.items()}
        out = {}
        for p in self.project.scene.parts:
            if p.fixed: continue
            i = res.body(p.name); r = res.r[:, i]
            out[p.name] = (np.tile(r[0], (len(r), 1)), r - r[0]) if kind == "displacement" else (r, {"velocity": res.v, "acceleration": res.a, "angular velocity": res.w}[kind][:, i])
        return out

    def _draw_vectors(self):
        res = self.project.result if self.project else None
        if res is None or not self.a_vec.isChecked(): return
        V = np.concatenate([g.verts for g in self.project.geoms]); size = 0.01 * self.arrow_size * float(np.linalg.norm(np.ptp(V, axis=0)))
        for kind in self.arrows:
            data = self.arrow_data(kind); mx = max([float(np.linalg.norm(v, axis=1).max()) for _, v in data.values()] + [1e-12])
            for who, (P, X) in data.items():
                x = X[self.frame]; n = np.linalg.norm(x); name = f"rvec_{who}" if kind == "reaction force" else f"rvec_{kind}_{who}"
                if n < 1e-9 * mx or n < 1e-12: self.plotter.remove_actor(name); continue
                L = n if kind == "displacement" else size * n / mx; r = 0.04 * size / L; tip = min(0.2 * size / L, 0.5)
                self.plotter.add_mesh(pv.Arrow(start=P[self.frame], direction=x / n, scale=L, shaft_radius=0.4 * r, tip_radius=r, tip_length=tip), color=self.ARROWS[kind], name=name, pickable=False, reset_camera=False)

    # ------------------------------------------------------------------ plots
    def add_curve(self):
        res = self.project.result if self.project else None
        if res is None: self._msg("Solve first."); return
        cat, item, tgt = self.cat.currentText(), self.item.currentText(), self.target.currentText()
        try:
            pt = None
            if tgt and tgt in self._names():
                pt = self.project.scene.part(tgt).com if self.use_com.isChecked() else (np.array(self.pt.get()) * 1e-3).tolist()
            m = lambda v: (np.array(v.get()) * 1e-3).tolist(); part = lambda c: None if c.currentText() == GROUND else c.currentText(); kw = {}
            if uses_reference(item): kw["ref"] = part(self.ref)
            if item == "Angle from 3 points": kw.update(ref_point=m(self.pt2), corner=(part(self.corner), m(self.pt3)))
            elif kw.get("ref") and item in KINEMATIC: kw["ref_point"] = self.project.scene.part(kw["ref"]).com if self.ref_com.isChecked() else m(self.pt2)
            if self.plot_ctl.isRowVisible(self.axes) and self.axes.currentIndex() > 0: kw["axes"] = self.axes.currentText()
            spec = dict(category=cat, name=item, target=tgt, comp=self.comp.currentText(), point_world=None if self.use_com.isChecked() else pt, frame=self.pframe.currentText(), right=self.on_right.isChecked(), **kw); t, y, lab = curve(res, self.project, spec)
        except Exception as e:
            self._msg(f"Cannot plot: {e}"); return
        self.project.scene.curves.append(spec); self.curves.append((lab, t, y)); self._replot()

    def _pick_plot_point(self, pt=None, combo=None):
        pt, combo = pt or self.pt, combo or self.target
        def done(info, part):
            if info is not None:
                (self.use_com.setChecked(False) if pt is self.pt else None); pt.set(np.array(info.point) * 1e3)
                if part and combo.findText(part) >= 0: combo.setCurrentText(part)
        self.request_pick(done)

    def clear_curves(self):
        if self.project: self.project.scene.curves = []
        self.curves = []; self.against.setCurrentIndex(0); self._replot()

    def refresh_curves(self):
        """All curves again for the current results. A curve that no longer exists (its joint is gone, for example) is taken off the plot."""
        res = self.project.result; self.curves = []; bad = []
        if res is not None:
            for c in list(self.project.scene.curves):
                try: t, y, lab = curve(res, self.project, c); self.curves.append((lab, t, y))
                except Exception: self.project.scene.curves.remove(c); bad.append(f"{c.get('name')} [{c.get('target')}]")
        if bad: self.statusBar().showMessage("Removed from the plot: " + ", ".join(bad), 10000)
        self._replot()

    def _replot(self):
        if self.ax2 is not None: self.ax2.remove(); self.ax2 = None
        self.ax.clear(); self._style_ax()
        k = self.against.currentIndex(); self.against.clear(); self.against.addItems(["Time (s)", "Frame number"] + [c[0] for c in self.curves]); self.against.setCurrentIndex(k if 0 <= k < self.against.count() else 0); k = self.against.currentIndex()
        X = lambda t: t if k == 0 else np.arange(len(t)) if k == 1 else np.asarray(self.curves[k - 2][2], float); self._style_ax(); st = self._plot_style(); self._x = X(self.curves[0][1]) if self.curves else None; self._dots = []; right = [bool(s.get("right")) for s in self.project.scene.curves] if self.project else []; per = {}
        if any(r and n != k - 2 for n, r in enumerate(right[:len(self.curves)])): self.ax2 = self.ax.twinx(); plotstyle.style(self.fig, self.ax2, st, right=True)
        for n, (lab, t, y) in enumerate(self.curves):
            if n == k - 2: continue                                 # the curve on the horizontal axis
            ax = self.ax2 if self.ax2 is not None and right[n] else self.ax; col = f"C{len(self._dots) % 10}"; ax.plot(X(t), y, label=lab, lw=st["width"], color=col); self._dots.append((ax.plot([], [], "o", ms=6, color=col)[0], np.asarray(y, float))); per.setdefault(ax, []).append(self._dots[-1][1])
        for ax, l in per.items():
            ys = np.concatenate([y[np.isfinite(y)] for y in l])
            if len(ys) and np.ptp(ys) < 1e-9 * np.abs(ys).max(): m = ys.mean(); ax.set_ylim(m - 0.1 * abs(m), m + 0.1 * abs(m))        # constant: do not magnify round-off
        self._cursor = self.ax.axvline(0, color=plotstyle.THEMES[st["theme"]]["cursor"], lw=1, visible=st["marker"]) if self.curves else None
        [d.set_visible(st["marker"]) for d, _ in self._dots]; plotstyle.finish(self.ax, st, self.ax2)
        self._move_cursor(); self.fig.tight_layout(); self.canvas.draw_idle()

    def _move_cursor(self):
        if getattr(self, "_cursor", None) is not None and self.project.result is not None:
            tt = float(self._x[self.frame]); self._cursor.set_xdata([tt, tt]); self.canvas.draw_idle()
            for d, y in self._dots: d.set_data([tt], [y[self.frame]])

    def trace_path(self):
        res = self.project.result if self.project else None
        tgt = self.target.currentText()
        if res is None or tgt not in self._names(): self._msg("Solve first and choose a part in 'Part / joint / pair'."); return
        pos, _, _ = res.point_kinematics(tgt, self.project.scene.part(tgt).com)
        if len(pos) > 1:
            self.plotter.add_mesh(pv.lines_from_points(pos), color="#ff66cc", line_width=3, name=f"trace_{tgt}", pickable=False)
            self.plotter.render()

    def export_csv(self):
        if not self.curves: self._msg("Add a curve to the plot first."); return
        path, _ = W.QFileDialog.getSaveFileName(self, "Export CSV", "results.csv", "CSV (*.csv)")
        if not path: return
        self.save_csv(path)

    def export_loads(self, checked=False, path=None):
        res = self.project.result
        if path is None: path, _ = W.QFileDialog.getSaveFileName(self, "Export loads for FEA", "loads.json", "Motion loads (*.json)")
        if not path: return
        try: d = export_loads(path, res, self.project.scene)
        except Exception as e: self._msg(f"Could not export loads: {e}"); return
        self.statusBar().showMessage(f"Loads written: {len(d['parts'])} parts, {len(d['time'])} time steps, {len(d['impacts'])} impacts")

    def export_adams(self, checked=False, path=None):
        if path is None: path, _ = W.QFileDialog.getSaveFileName(self, "Export to Adams", "study.adm", "Adams/Solver dataset (*.adm)")
        if not path: return
        sc = self.project.scene; sc.t_end, sc.dt = self.t_end.value(), self.dt.value(); sc.flex_mode = FLEX[self.flex.currentIndex()]
        try: out = export_adams(path, sc)
        except Exception as e: self._msg(f"Could not export to Adams: {e}"); return
        self.analysis.setText("Written for Adams (not checked with Adams itself).\n" + ("Left out or changed:\n" + "\n".join("- " + x for x in out) if out else "Nothing was left out.")); self.statusBar().showMessage(f"Written: {path} and its command file (.acf)")

    def save_csv(self, path):
        t = self.curves[0][1]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["t (s)"] + [c[0] for c in self.curves])
            for k in range(len(t)): w.writerow([t[k]] + [c[2][k] for c in self.curves])

    def showEvent(self, e):
        super().showEvent(e)
        if not getattr(self, "_sized", False):            # screens with different scaling: Qt then opens the window smaller than asked for
            self._sized = True; QtCore.QTimer.singleShot(0, lambda: None if self.isMaximized() else self.resize(QtCore.QSize(1500, 900).boundedTo(self.screen().availableSize())))

        QtCore.QTimer.singleShot(300, lambda: self.resizeDocks([self.plot_dock], [230], QtCore.Qt.Vertical))

    def closeEvent(self, e):
        self.timer.stop()
        if self.worker: self.worker.cancel = True; self.worker.wait(5000)
        self.plotter.close(); super().closeEvent(e)


def main(argv=None):
    crashlog.enable()
    app = W.QApplication(argv or sys.argv)
    app.setWindowIcon(QtGui.QIcon(str(Path(__file__).resolve().parents[1] / "launcher" / "motion.ico"))); win = MainWindow(); win.show()
    if len(app.arguments()) > 1: win.open_step(path=app.arguments()[1])
    sys.exit(app.exec())
