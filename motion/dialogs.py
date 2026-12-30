"""Dialogs for joints, motors, springs, forces, gravity, part properties. Lengths in mm, angles in deg/rpm in the UI;
conversion to SI happens here."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6 import QtCore, QtWidgets as W

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .events import SHAPES, save_task_table, task_table
from .core import perpendicular_pair
from .engine import exponents
from .friction import FIELDS, JointFriction
from .functions import SEGMENTS
from .interference import Checker
from . import materials
from .expressions import FUNCTIONS, UNITS
from .path import Path
from .curves import common_plane
from . import coil, library, plotstyle, segtypes
from .quantities import ALERTS, CHOICES, SENSOR_VALUES
from .scene import ACCURACY, CsysDef, SensorDef, LIMITS, LINEAR, load_function, save_function, EventDef, GroupDef, JointDef, MotorDef, ForceDef, CouplingDef, GROUND, JOINT_KINDS, MOTOR_JOINTS, COUPLING_KINDS, BUSHING, MOTOR_KINDS, QUANTITIES, FORCE_PROFILES, force_function


def _spin(lo=-1e9, hi=1e9, val=0.0, dec=6, suffix=""):
    s = W.QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setValue(val); s.setSuffix(suffix)
    s.setKeyboardTracking(False); return s


def read_table(name, columns):
    """Numbers from a text file: one row per line, separated by commas, semicolons, tabs or spaces. Lines before the first number row are skipped."""
    out = []
    for n, l in enumerate(open(name, encoding="utf-8-sig"), 1):
        l = l.split("#")[0].strip()
        if not l: continue
        w = l.replace(";", " ").replace("\t", " ").split() if ";" in l or "," not in l else l.split(",")
        try: r = [float(x.replace(",", ".")) for x in w if x.strip()]
        except ValueError:
            if out: raise ValueError(f"line {n} is not a row of numbers: {l[:40]}")
            continue
        if len(r) < columns: raise ValueError(f"line {n} has {len(r)} numbers, {columns} are needed")
        out.append(r[:columns])
    if len(out) < 2: raise ValueError("fewer than two rows of numbers")
    return np.array(out)


class Vec3(W.QWidget):
    def __init__(self, vals=(0, 0, 0), suffix="", name="", stacked=False):
        """stacked: one below the other, for narrow panels."""
        super().__init__()
        lay = (W.QVBoxLayout if stacked else W.QHBoxLayout)(self); lay.setContentsMargins(0, 0, 0, 0)
        self.s = [_spin(val=v, suffix=suffix) for v in vals]
        for k, w in zip("xyz", self.s):
            w.setObjectName(f"{name}_{k}"); lay.addWidget(w)
            if stacked: w.setPrefix(k.upper() + "  "); w.setMinimumWidth(120)

    def get(self): return [w.value() for w in self.s]
    def set(self, v):
        for w, x in zip(self.s, v): w.setValue(float(x))


class PickMixin:
    """Dialog that can hide itself while the user clicks a face in the 3D view."""
    pick_request = QtCore.Signal(object)       # callback(FaceInfo, part_name) installed by the main window


HELP = {"revolute": "Hinge: turns about the axis.", "prismatic": "Slides along the axis, no rotation.", "cylindrical": "Slides along and turns about the axis.",
        "spherical": "Ball joint.", "fixed": "No relative motion.", "universal": "Cardan joint between shaft A (axis) and shaft B (second axis).",
        "screw": "Turns about the axis and advances by the lead per turn.", "planar": "Two flat faces stay flush; axis = face normal.",
        "inplane": "Point of B stays in a plane of A; axis = plane normal.", "inline": "Point of B stays on a line of A.",
        "parallel": "Axis of B stays parallel to the axis of A.", "perpendicular": "Second axis (on B) stays at right angles to the axis (on A).", "angle": "The angle between the axis (on A) and the second axis (on B) stays as drawn, or a motor changes it (within 0 to 180 deg).",
        "distance": "The distance between a point of A and a point of B stays as drawn, or a motor changes it.", "path": "The point of B stays on a curve of A: an edge, or points from a file.", "curve": "A curve of A and a curve of B, in the same or parallel planes, always touch (cam and follower). No friction. For curves that can separate use a contact."}


class BushingBox(W.QGroupBox):
    """Stiffness, damping and preload of a flexible joint, the same in all directions or for each one."""
    ROWS = (("kt", "Stiffness", " N/mm", 1e3, (1e-3, 1e12, 3)), ("ct", "Damping", " N·s/mm", 1e3, (0, 1e12, 4)), ("kr", "Rotational stiffness", " N·m/deg", math.degrees(1), (0, 1e12, 4)),
            ("cr", "Rotational damping", " N·m·s/deg", math.degrees(1), (0, 1e12, 5)), ("ft", "Preload force on B", " N", 1.0, (-1e12, 1e12, 4)), ("fr", "Preload torque on B", " N·m", 1.0, (-1e12, 1e12, 5)))

    def __init__(self, title, vals=None, checkable=True):
        super().__init__(title); self.setCheckable(checkable); f = self.f = W.QFormLayout(self); self.w = {}
        self.each = W.QCheckBox("Different in each direction, with preload"); self.each.setObjectName("bush_each"); f.addRow(self.each)
        self.dirs = W.QLabel(); self.dirs.setWordWrap(True); f.addRow(self.dirs)
        for k, lab, suf, u, (lo, hi, dec) in self.ROWS:
            h = W.QWidget(); l = W.QHBoxLayout(h); l.setContentsMargins(0, 0, 0, 0); ws = [_spin(lo, hi, 0, dec, suf) for _ in range(3)]
            for n, w in enumerate(ws): w.setObjectName(f"bush_{k}" + (f"_{n}" if n else "")); l.addWidget(w)
            f.addRow(lab, h); self.w[k] = (h, ws, u); setattr(self, k, ws[0])
        self.set(vals or BUSHING); self.each.setChecked(any(np.ndim(v) for v in (vals or {}).values())); self.each.toggled.connect(self.show_rows); self.show_rows()
        if checkable: self.setChecked(bool(vals))

    def show_rows(self, *_):
        e = self.each.isChecked(); on = not self.isCheckable() or self.isChecked(); self.each.setVisible(on); self.dirs.setVisible(on and e)
        for k, (h, ws, _) in self.w.items():
            self.f.setRowVisible(h, on and (e or k not in ("ft", "fr")))
            for w in ws[1:]: w.setVisible(on and e)

    def axes(self, h):
        """Names the directions of the three values. h: joint axis, None for joints without one (world axes)."""
        t = lambda v: "(" + ", ".join(f"{x + 0.0:.3g}" for x in v) + ")"
        if h is None or not np.linalg.norm(h): self.dirs.setText("Values along world X, Y, Z."); return
        h = np.array(h, float) / np.linalg.norm(h); a, b = perpendicular_pair(h); self.dirs.setText(f"Values along {t(a)}, {t(b)} and {t(h)}, turning with part A.")

    def set(self, v):
        for k, (_, ws, s) in self.w.items():
            for w, x in zip(ws, np.broadcast_to(np.asarray(v.get(k, 0.0), float), 3)): w.setValue(x / s)

    def get(self):
        e = self.each.isChecked(); return {k: [w.value() * s for w in ws] if e else ws[0].value() * s for k, (_, ws, s) in self.w.items() if e or k not in ("ft", "fr")}


class FrictionBox(W.QGroupBox):
    """Friction of a joint; the dimensions depend on the joint type (friction.FIELDS)."""
    LABEL = {"radius": {"revolute": "Pin radius", "cylindrical": "Pin radius", "spherical": "Ball radius", "planar": "Face radius (turning on the spot)", "universal": "Pin radius (cross)"},
             "length": {"revolute": "Bearing length", "cylindrical": "Bearing length", "prismatic": "Guide length", "universal": "Pin length (cross)"}, "thrust_radius": {"revolute": "Radius of the axial face"}, "width": {"prismatic": "Guide width"}}

    def __init__(self, vals=None):
        super().__init__("Friction in this joint"); self.setCheckable(True); self.f = W.QFormLayout(self); v = vals or {}
        self.mu = _spin(0, 10, v.get("mu", 0.1)); self.mu.setObjectName("fric_mu"); self.mat = MaterialRow("fric", self._material, v.get("materials")); self.f.addRow("Material pair", self.mat); self.f.addRow("Friction coefficient", self.mu)
        self.mu.valueChanged.connect(lambda _: self.mat.own())
        self.w = {k: _spin(0, 1e6, v.get(k, d) * 1e3, suffix=" mm") for k, d in (("radius", 0.005), ("length", 0.02), ("thrust_radius", v.get("radius", 0.005)), ("width", 0.02))}
        for k, w in self.w.items(): w.setObjectName("fric_" + k); self.f.addRow(k, w)
        n = W.QLabel("The bearing or guide is centred on the joint point. 0.1 and the dimensions are placeholders: enter your own."); n.setWordWrap(True); self.f.addRow(n); self.setChecked(bool(vals))

    def _material(self, r):
        if r["mu_d"] is not None: n = self.mat.box.currentIndex(); self.mu.setValue(r["mu_d"]); self.mat.box.setCurrentIndex(n)

    def show_for(self, kind):
        on = kind in FIELDS; self.setVisible(on)
        for w in self.findChildren(W.QWidget): w.setVisible(self.isChecked())
        for k, w in self.w.items():
            self.f.setRowVisible(w, self.isChecked() and on and k in FIELDS[kind])
            if on and k in FIELDS[kind]: self.f.labelForField(w).setText(self.LABEL[k][kind])
        for w in self.findChildren(W.QWidget): w.setEnabled(self.isChecked())

    def get(self, kind): return {"mu": self.mu.value(), **{k: self.w[k].value() * 1e-3 for k in FIELDS[kind]}, **({"materials": self.mat.names()} if self.mat.names() else {})} if self.isChecked() and kind in FIELDS else None


class LimitBox(W.QGroupBox):
    """Rigid stops of a joint, measured from the position drawn."""
    LABEL = {("turn", 0): ("Smallest angle", " deg"), ("turn", 1): ("Largest angle", " deg"), ("slide", 0): ("Smallest travel", " mm"), ("slide", 1): ("Largest travel", " mm")}

    def __init__(self, vals=None):
        super().__init__("Limits of this joint"); self.setCheckable(True); self.setObjectName("limit_group"); self.f = W.QFormLayout(self); v = vals or {}; self.w = {}
        for (k, i), (lab, suf) in self.LABEL.items():
            x = (v.get(k) or [None, None])[i]; h = W.QWidget(); l = W.QHBoxLayout(h); l.setContentsMargins(0, 0, 0, 0); c = W.QCheckBox(); c.setObjectName(f"lim_on_{k}{i}"); s = _spin(-1e7, 1e7, 0.0 if x is None else x * self._u(k), 4, suf); s.setObjectName(f"lim_{k}{i}")
            c.setChecked(x is not None); s.setEnabled(x is not None); c.toggled.connect(s.setEnabled); l.addWidget(c); l.addWidget(s, 1); self.f.addRow(lab, h); self.w[k, i] = (h, c, s)
        self.e = _spin(0, 1, v.get("e", 0.0), 3); self.e.setObjectName("lim_e"); self.f.addRow("Bounce (0 to 1)", self.e)
        n = W.QLabel("Measured from the position drawn. The stops are rigid: hitting one is reported as an impact. Needs rigid joints and, if there is contact, rigid contact."); n.setWordWrap(True); self.f.addRow(n); self.setChecked(bool(vals))

    @staticmethod
    def _u(k): return math.degrees(1) if k == "turn" else 1e3

    def show_for(self, kind):
        self.setVisible(kind in LIMITS)
        for w in self.findChildren(W.QWidget): w.setVisible(self.isChecked())
        for (k, i), (h, c, s) in self.w.items():
            self.f.setRowVisible(h, self.isChecked() and k in LIMITS.get(kind, ())); s.setEnabled(self.isChecked() and c.isChecked())

    def get(self, kind):
        if not self.isChecked() or kind not in LIMITS: return None
        out = {k: x for k in LIMITS[kind] for x in [[self.w[k, i][2].value() / self._u(k) if self.w[k, i][1].isChecked() else None for i in (0, 1)]] if x != [None, None]}
        return {**out, "e": self.e.value()} if out else None


class GroupDialog(W.QDialog):
    """Parts that move as one."""
    def __init__(self, parent, scene, group=None, next_name="Group1"):
        super().__init__(parent); self.setWindowTitle("Rigid group"); self.setObjectName("GroupDialog"); f = W.QFormLayout(self); self.sc, self.old = scene, group
        self.name = W.QLineEdit(group.name if group else next_name); box = W.QWidget(); bl = W.QVBoxLayout(box); bl.setContentsMargins(4, 4, 4, 4); self.checks = {}; self.err = W.QLabel()
        other = {m: g.name for g in scene.groups if g is not group for m in g.members}
        for p in scene.parts:
            n = p.name; c = W.QCheckBox(n + (f"   (in {other[n]})" if n in other else "")); c.setObjectName(f"group_part_{n}"); c.setEnabled(n not in other); c.setChecked(bool(group) and n in group.members); c.toggled.connect(lambda _: self.err.clear()); bl.addWidget(c); self.checks[n] = c
        sa = W.QScrollArea(); sa.setWidget(box); sa.setWidgetResizable(True); sa.setMinimumHeight(140); f.addRow("Name", self.name); f.addRow("Parts that move as one", sa)
        n = W.QLabel("Joints between these parts are ignored. The group is fixed if one of its parts is fixed. Loads are reported for the group as a whole."); n.setWordWrap(True); f.addRow(n)
        self.err.setObjectName("group_error"); self.err.setWordWrap(True); self.err.setStyleSheet("color:#ff8a80"); f.addRow(self.err)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)

    def _ok(self):
        g = self.result()
        if len(g.members) < 2: self.err.setText("Tick at least two parts."); return
        if g.name in [p.name for p in self.sc.parts] + [x.name for x in self.sc.groups if x is not self.old] + [GROUND]: self.err.setText("This name is already used."); return
        self.accept()

    def result(self): return GroupDef(self.name.text().strip() or "Group", [n for n, c in self.checks.items() if c.isChecked()])


def _buttons(d, f):
    d.err = W.QLabel(); d.err.setObjectName("dialog_error"); d.err.setWordWrap(True); d.err.setStyleSheet("color:#ff8a80"); f.addRow(d.err)
    bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(d._ok); bb.rejected.connect(d.reject); f.addRow(bb)


class CsysDialog(W.QDialog):
    """Own coordinate system for the components of plots."""
    def __init__(self, parent, scene, csys=None, request_pick=None, next_name="Axes1"):
        super().__init__(parent); self.setWindowTitle("Coordinate system"); self.setObjectName("CsysDialog"); f = W.QFormLayout(self); self.sc, self.old, self.request_pick = scene, csys, request_pick; c = csys or CsysDef(next_name)
        self.name = W.QLineEdit(c.name); self.part = W.QComboBox(); self.part.setObjectName("csys_part"); self.part.addItems([GROUND] + [p.name for p in scene.parts]); self.part.setCurrentText(c.part)
        self.origin = Vec3(np.array(c.origin) * 1e3, " mm", "csys_origin"); self.z = Vec3(c.z, name="csys_z"); self.x = Vec3(c.x, name="csys_x"); b = W.QPushButton("Origin and Z from a face in the 3D view…"); b.setObjectName("csys_pick"); b.clicked.connect(self._pick)
        for l, w in (("Name", self.name), ("Moves with", self.part), ("Origin (world, t=0)", self.origin), ("Z direction (world, t=0)", self.z), ("X direction (world, t=0)", self.x), ("", b)): f.addRow(l, w)
        n = W.QLabel("X is turned to be at right angles to Z. Used for the components in plots (\"Components in\")."); n.setWordWrap(True); f.addRow(n); _buttons(self, f)

    def _pick(self):
        if not self.request_pick: return
        def done(info, part):
            if info is not None:
                self.origin.set(np.array(info.point) * 1e3); self.z.set(info.axis)
                if part: self.part.setCurrentText(part)
                if abs(np.dot(info.axis, self.x.get())) > 0.999 * np.linalg.norm(self.x.get()): self.x.set(perpendicular_pair(np.array(info.axis, float))[0])
            self.show(); self.raise_()
        self.hide(); self.request_pick(done)

    def result(self): return CsysDef(self.name.text().strip() or "Axes", self.part.currentText(), (np.array(self.origin.get()) * 1e-3).tolist(), list(self.z.get()), list(self.x.get()))

    def _ok(self):
        c = self.result()
        if c.name in [x.name for x in self.sc.csys if x is not self.old]: self.err.setText("This name is already used."); return
        try: c.axes()
        except ValueError as ex: self.err.setText(str(ex)); return
        self.accept()


class SensorDialog(W.QDialog):
    """A number from a curve, with an alert."""
    def __init__(self, parent, scene, curves, value, sensor=None, next_name="Sensor1"):
        """curves: [(stored curve, label)]; value(SensorDef) -> (value, alert, label) for the last run."""
        super().__init__(parent); self.setWindowTitle("Sensor"); self.setObjectName("SensorDialog"); f = W.QFormLayout(self); self.sc, self.old, self.value = scene, sensor, value; self.cs = list(curves); s = sensor or SensorDef(next_name)
        if sensor and sensor.curve not in [c for c, _ in self.cs]: self.cs.insert(0, (sensor.curve, f"{sensor.curve.get('name')} {sensor.curve.get('comp', '')} [{sensor.curve.get('target')}]"))
        self.name = W.QLineEdit(s.name); self.curve = W.QComboBox(); self.curve.setObjectName("sensor_curve"); self.curve.addItems([l for _, l in self.cs]); self.what = W.QComboBox(); self.what.setObjectName("sensor_what"); self.what.addItems(SENSOR_VALUES); self.what.setCurrentText(s.what)
        if sensor: self.curve.setCurrentIndex([c for c, _ in self.cs].index(sensor.curve))
        self.at = _spin(0, 1e6, s.at, 5, " s"); self.at.setObjectName("sensor_at"); self.alert = W.QComboBox(); self.alert.setObjectName("sensor_alert"); self.alert.addItems(("no alert",) + ALERTS); self.alert.setCurrentText(s.alert or "no alert")
        self.low = _spin(-1e12, 1e12, s.low, 6); self.low.setObjectName("sensor_low"); self.high = _spin(-1e12, 1e12, s.high, 6); self.high.setObjectName("sensor_high"); self.now = W.QLabel(); self.now.setObjectName("sensor_now"); self.now.setWordWrap(True)
        for l, w in (("Name", self.name), ("Curve", self.curve), ("Value", self.what), ("Time", self.at), ("Alert if the value is", self.alert), ("Lower limit", self.low), ("Upper limit", self.high), ("Last run", self.now)): f.addRow(l, w)
        self.f = f; _buttons(self, f)
        for w in (self.curve, self.what, self.alert): w.currentIndexChanged.connect(self._refresh)
        for w in (self.at, self.low, self.high): w.valueChanged.connect(self._refresh)
        self._refresh()

    def _refresh(self, *_):
        a = self.alert.currentText(); self.f.setRowVisible(self.at, self.what.currentText() == "value at a time"); self.f.setRowVisible(self.low, a in ("above", "between", "not between")); self.f.setRowVisible(self.high, a in ("below", "between", "not between")); self.err.clear()
        self.f.labelForField(self.low).setText("Limit" if a == "above" else "Lower limit"); self.f.labelForField(self.high).setText("Limit" if a == "below" else "Upper limit")
        try: v, on, _ = self.value(self.result()); self.now.setText(f"{v:.6g}" + ("   ALERT" if on else ""))
        except Exception as ex: self.now.setText(f"no value: {ex}")

    def result(self):
        a = self.alert.currentText(); return SensorDef(self.name.text().strip() or "Sensor", self.cs[self.curve.currentIndex()][0], self.what.currentText(), self.at.value(), "" if a == "no alert" else a, self.low.value(), self.high.value())

    def _ok(self):
        s = self.result()
        if s.name in [x.name for x in self.sc.sensors if x is not self.old]: self.err.setText("This name is already used."); return
        if s.alert in ("between", "not between") and s.low > s.high: self.err.setText("The lower limit is above the upper one."); return
        self.accept()


class SettingsDialog(W.QDialog):
    """Study settings: accuracy, contact shapes, units, defaults."""
    def __init__(self, parent, s):
        super().__init__(parent); self.setWindowTitle("Study settings"); self.setObjectName("SettingsDialog"); f = W.QFormLayout(self); self.old = s
        self.acc = W.QComboBox(); self.acc.setObjectName("set_accuracy"); self.acc.addItems(list(ACCURACY)); self.acc.setCurrentText(s["accuracy"]); self.mesh = _spin(0.001, 10, s["mesh_tol"], 3, " mm"); self.mesh.setObjectName("set_mesh")
        self.live = W.QCheckBox("Show the motion while it is calculated"); self.live.setObjectName("set_live"); self.live.setChecked(s["live"]); f.addRow("Accuracy", self.acc); f.addRow("Contact shapes within", self.mesh); self.precise = W.QCheckBox("Precise contact on the true curved surfaces (slower)"); self.precise.setObjectName("set_precise"); self.precise.setChecked(bool(s.get("precise"))); f.addRow("", self.precise); f.addRow("", self.live)
        n = W.QLabel("High and very high tighten the error limits 10 and 100 times; rigid contact takes steps 2 and 4 times shorter. Contact uses triangles; this is how far they may lie from curved faces. Smaller values take longer."); n.setWordWrap(True); f.addRow(n)
        f.addRow(W.QLabel("<b>Units of plots, sensors and the CSV file</b>")); self.u = {}
        for k, v in CHOICES.items(): c = W.QComboBox(); c.setObjectName("set_" + k.replace(" ", "_")); c.addItems(v); c.setCurrentText(s["units"][k]); f.addRow(k.capitalize(), c); self.u[k] = c
        n = W.QLabel("Input fields keep mm, N and the units shown in them. Energy, power, momentum, mass and inertia stay in SI units, and so does the loads file for FEA."); n.setWordWrap(True); f.addRow(n)
        self.keep = W.QCheckBox("Use as defaults for new studies"); self.keep.setObjectName("set_default"); f.addRow("", self.keep); _buttons(self, f)

    def _ok(self): self.accept()
    def result(self): return {**self.old, "accuracy": self.acc.currentText(), "mesh_tol": self.mesh.value(), "precise": self.precise.isChecked(), "live": self.live.isChecked(), "units": {k: c.currentText() for k, c in self.u.items()}}


class PlotDialog(W.QDialog):
    """Plot properties: titles, ranges, text size, grid, legend, curves, numbers, colours."""
    def __init__(self, parent, p, now, curves=()):
        """p: plotstyle.PLOT values; now: [x0, x1, y0, y1, right y0, y1] shown at the moment; curves: [(label, on the right-hand axis)]."""
        super().__init__(parent); self.setWindowTitle("Plot properties"); self.setObjectName("PlotDialog"); f = W.QFormLayout(self); E = lambda k: self._named(W.QLineEdit(p[k]), k)
        def C(k, v): c = self._named(W.QComboBox(), k); c.addItems(v); c.setCurrentText(p[k]); return c
        self.title, self.xl, self.yl = E("title"), E("xlabel"), E("ylabel"); self.xl.setPlaceholderText("as chosen under 'Plot against'"); [f.addRow(a, w) for a, w in (("Title", self.title), ("Horizontal axis title", self.xl), ("Vertical axis title", self.yl))]; self.lim = {}
        for k, lab, d in (("xlim", "Set the horizontal range", now[:2]), ("ylim", "Set the vertical range", now[2:4]), ("ylim2", "Set the range of the right-hand axis", now[4:])):
            b = self._named(W.QCheckBox(lab), k); v = p[k] or d; s = [self._named(_spin(-1e15, 1e15, x, 6), f"{k}{n}") for n, x in enumerate(v)]; h = W.QWidget(); l = W.QHBoxLayout(h); l.setContentsMargins(0, 0, 0, 0); [l.addWidget(x) for x in s]
            b.setChecked(p[k] is not None); h.setEnabled(b.isChecked()); b.toggled.connect(h.setEnabled); f.addRow(b); f.addRow("from, to", h); self.lim[k] = (b, s)
        self.size, self.width, self.dec = self._named(_spin(4, 40, p["size"], 1, " pt"), "size"), self._named(_spin(0.2, 20, p["width"], 1, " pt"), "width"), self._named(_spin(0, 12, p["decimals"], 0), "decimals")
        self.legend, self.numbers, self.theme = C("legend", plotstyle.LEGENDS), C("numbers", plotstyle.NUMBERS), C("theme", list(plotstyle.THEMES)); self.grid, self.marker = (self._named(W.QCheckBox(t), k) for t, k in (("Grid lines", "grid"), ("Mark the time shown in the 3D view", "marker"))); self.grid.setChecked(p["grid"]); self.marker.setChecked(p["marker"])
        self.font_ = C("font", plotstyle.fonts()); self.yl2 = E("ylabel2"); self.cv = self._named(W.QListWidget(), "curves"); self.cv.setMaximumHeight(90)
        for t, r in curves: i = W.QListWidgetItem(t); i.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable); i.setCheckState(QtCore.Qt.Checked if r else QtCore.Qt.Unchecked); self.cv.addItem(i)
        for lab, w in (("On the right-hand axis", self.cv), ("Right-hand axis title", self.yl2), ("Font", self.font_), ("Text size", self.size), ("Curve thickness", self.width), ("Legend", self.legend), ("Numbers on the axes", self.numbers), ("Decimals", self.dec), ("Background", self.theme), ("", self.grid), ("", self.marker)): f.addRow(lab, w)
        self.form = f; self.numbers.currentTextChanged.connect(self._show); self.keep = self._named(W.QCheckBox("Use as defaults for new studies (without titles and ranges)"), "default"); f.addRow("", self.keep)
        n = W.QLabel("Colour, line style and markers of single curves: button with the zigzag arrow above the plot."); n.setWordWrap(True); f.addRow(n); _buttons(self, f); self._show()

    def _named(self, w, n): w.setObjectName("pp_" + n); return w
    def right(self): return [self.cv.item(k).checkState() == QtCore.Qt.Checked for k in range(self.cv.count())]
    def _show(self, *_): self.form.setRowVisible(self.dec, self.numbers.currentText() != "automatic")

    def _ok(self):
        if any(b.isChecked() and s[0].value() >= s[1].value() for b, s in self.lim.values()): self.err.setText("A range must end above its start."); return
        self.accept()

    def result(self):
        r = {k: [x.value() for x in s] if b.isChecked() else None for k, (b, s) in self.lim.items()}
        return dict(title=self.title.text(), xlabel=self.xl.text(), ylabel=self.yl.text(), ylabel2=self.yl2.text(), font=self.font_.currentText(), **r, size=self.size.value(), width=self.width.value(), decimals=int(self.dec.value()), legend=self.legend.currentText(), numbers=self.numbers.currentText(), theme=self.theme.currentText(), grid=self.grid.isChecked(), marker=self.marker.isChecked())


class EventChart(W.QDialog):
    """Task table and time chart of all events. Stays open beside the main window."""
    edit = Signal(str)

    def __init__(self, parent):
        super().__init__(parent); self.setWindowTitle("Events: table and chart"); self.setObjectName("EventChart"); self.resize(1050, 480); v = W.QVBoxLayout(self); sp = W.QSplitter(QtCore.Qt.Vertical); v.addWidget(sp); self.data = []
        self.table = W.QTableWidget(); self.table.setObjectName("event_table"); self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers); self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows); sp.addWidget(self.table)
        self.table.cellDoubleClicked.connect(lambda r, c: self.edit.emit(self.data[r]["Name"])); self.fig = Figure(figsize=(8, 2.4), facecolor="#2b2d31"); self.canvas = FigureCanvasQTAgg(self.fig); self.canvas.setObjectName("event_canvas"); self.canvas.setMinimumHeight(150); sp.addWidget(self.canvas)
        h = W.QHBoxLayout(); v.addLayout(h); self.msg = W.QLabel(); self.msg.setObjectName("event_msg"); self.msg.setWordWrap(True); h.addWidget(self.msg, 1); b = W.QPushButton("Export table…"); b.setObjectName("event_export"); b.clicked.connect(lambda: self.export()); h.addWidget(b); c = W.QPushButton("Close"); c.setObjectName("event_close"); c.clicked.connect(self.close); h.addWidget(c)

    def show_events(self, scene, res):
        log = res.events if res is not None else []; self.data = rows = task_table(scene, log); keys = list(rows[0]) if rows else []; T = self.table; T.setRowCount(len(rows)); T.setColumnCount(len(keys)); T.setHorizontalHeaderLabels(keys)
        for i, r in enumerate(rows):
            for j, k in enumerate(keys): x = r[k]; T.setItem(i, j, W.QTableWidgetItem(", ".join(f"{q:.4f}" for q in x) if isinstance(x, list) else f"{x:g}" if isinstance(x, float) else str(x)))
        T.resizeColumnsToContents(); [T.setColumnWidth(j, T.columnWidth(j) + 22) for j in range(len(keys))]; self.fig.clear(); ax = self.ax = self.fig.add_subplot(111); ax.set_facecolor("#1f2023"); ax.tick_params(colors="#ddd"); [s.set_color("#666") for s in ax.spines.values()]; ax.grid(True, axis="x", color="#3a3d44"); ax.set_axisbelow(True)
        end = float(res.t[-1]) if res is not None else scene.t_end; ax.set_xlim(0, end); ax.set_ylim(len(rows) - .5, -.5); ax.set_yticks(range(len(rows)), [r["Name"] for r in rows]); ax.set_xlabel("Time (s)", color="#ddd"); self.bars = []
        for i, r in enumerate(rows):
            for a, b in zip(r["Start (s)"], r["End (s)"]):
                if b > a: ax.barh(i, b - a, left=a, height=.55, color="#0b72e0")
                ax.plot([a], [i], "D", ms=7, color="#ffd400", clip_on=False); self.bars.append((r["Name"], a, b))
        self.fig.tight_layout(); self.canvas.draw_idle(); idle = [r["Name"] for r in rows if not r["Start (s)"]]
        self.msg.setText("There are no events yet." if not rows else "Solve to see when the events happen. Double-click a line to change it." if res is None else "Double-click a line to change it." + (f" Did not happen in this run: {', '.join(idle)}." if idle else ""))

    def export(self, path=None):
        if path is None: path, _ = W.QFileDialog.getSaveFileName(self, "Export task table", "events.csv", "CSV (*.csv)")
        if not path: return
        try: save_task_table(path, self.data); self.msg.setText(f"Written: {path}")
        except OSError as ex: self.msg.setText(f"Could not write the file: {ex}")


class ArrowDialog(W.QDialog):
    """Which vectors are drawn in the 3D view."""
    def __init__(self, parent, kinds, on, size):
        """kinds: {name: colour}"""
        super().__init__(parent); self.setWindowTitle("Arrows in the 3D view"); self.setObjectName("ArrowDialog"); f = W.QFormLayout(self); self.w = {}
        for n, c in kinds.items():
            w = W.QCheckBox(n); w.setObjectName("arrow_" + n.replace(" ", "_")); w.setChecked(n in on); w.setStyleSheet(f"color:{c}"); f.addRow(w); self.w[n] = w
        self.size = _spin(1, 200, size, 1, " %"); self.size.setObjectName("arrow_size"); f.addRow("Longest arrow, of the model size", self.size)
        n = W.QLabel("Each kind has its own scale: its largest value during the run gets the longest arrow. A displacement is drawn in its true length."); n.setWordWrap(True); f.addRow(n); _buttons(self, f)

    def _ok(self): self.accept()


class BushingDialog(W.QDialog):
    def __init__(self, parent, vals):
        super().__init__(parent); self.setWindowTitle("Bushing stiffness"); self.setObjectName("BushingDialog")
        l = W.QVBoxLayout(self); self.box = BushingBox("Used for joints replaced by bushings", vals, False); l.addWidget(self.box)
        n = W.QLabel("How redundant joints share the load depends on these values. The defaults are starting values, not measured data."); n.setWordWrap(True); l.addWidget(n)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); l.addWidget(bb)


class SegmentTable(W.QWidget):
    """Rows: segment end, value at the end, shape. The first segment starts at the start values above the table."""
    changed = Signal()                  # a Qt signal: Qt drops the connection itself when the dialog goes away

    def __init__(self, name):
        super().__init__(); v = W.QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0); h = W.QHBoxLayout(); v.addLayout(h)
        self.x0 = _spin(val=0.0); self.y0 = _spin(val=0.0); h.addWidget(W.QLabel("Start at")); h.addWidget(self.x0); h.addWidget(W.QLabel("with value")); h.addWidget(self.y0)
        self.t = W.QTableWidget(0, 3); self.t.setObjectName(name); self.t.setHorizontalHeaderLabels(["End", "Value", "Shape"]); self.t.verticalHeader().hide()
        self.t.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.Stretch); self.t.setColumnWidth(0, 150); self.t.setColumnWidth(1, 170); self.t.setMinimumWidth(520); self.t.setFixedHeight(150); v.addWidget(self.t)
        b = W.QHBoxLayout(); v.addLayout(b); self.add = W.QPushButton("Add segment"); self.rem = W.QPushButton("Remove last segment"); b.addWidget(self.add); b.addWidget(self.rem)
        self.own = W.QPushButton("Own shapes…"); self.own.setObjectName(name + "_own"); self.own.clicked.connect(self._own); b.addWidget(self.own); self.types = {}; self.kept = {}; self._read()
        self.add.clicked.connect(lambda: self.row()); self.rem.clicked.connect(lambda: self.t.setRowCount(max(1, self.t.rowCount() - 1))); self.row()

    def row(self, x=None, y=0.0, kind="Cubic"):
        k = self.t.rowCount(); x = x if x is not None else (self.t.cellWidget(k - 1, 0).value() if k else 0.0) + 1.0; self.t.insertRow(k)
        c = W.QComboBox(); self._fill(c, kind)
        for j, w in enumerate((_spin(val=x), _spin(val=y), c)):
            self.t.setCellWidget(k, j, w); (w.currentTextChanged if w is c else w.valueChanged).connect(self._emit)

    def _emit(self, *_): self.changed.emit()

    def _read(self):
        """Own shapes of the file, with those of the study where the file has none or another text of that name."""
        try: self.types = segtypes.definitions(segtypes.load())
        except (OSError, ValueError) as ex: self.types = {}; self.own.setToolTip(f"The file with own shapes cannot be used: {ex}")
        self.types = {**self.types, **self.kept}

    def _fill(self, c, kind):
        c.blockSignals(True); c.clear(); c.addItems(list(SEGMENTS) + [n + segtypes.USER for n in self.types])
        if c.findText(kind) >= 0: c.setCurrentText(kind)
        c.blockSignals(False)

    def _own(self):
        if not SegmentTypeDialog(self.window()).exec(): return
        used = {self.t.cellWidget(k, 2).currentText().removesuffix(segtypes.USER) for k in range(self.t.rowCount())}
        try: new = segtypes.definitions(segtypes.load())
        except (OSError, ValueError): new = {}
        self.kept = {n: t for n, t in self.types.items() if n in used and n not in new}; self._read()      # what was just written counts; a removed shape stays where it is used
        for k in range(self.t.rowCount()): c = self.t.cellWidget(k, 2); self._fill(c, c.currentText())
        self._emit()

    def set(self, p, a):
        self.kept = dict(p.get("types") or {}); self._read()
        self.x0.setValue(p.get("x0", 0.0)); self.y0.setValue(p.get("y0", 0.0) / a); self.t.setRowCount(0)
        for x, y, k in p["rows"]: self.row(x, y / a, k)

    def get(self, a):
        w = self.t.cellWidget
        p = dict(x0=self.x0.value(), y0=self.y0.value() * a, rows=[[w(k, 0).value(), w(k, 1).value() * a, w(k, 2).currentText()] for k in range(self.t.rowCount())])
        used = [r[2].removesuffix(segtypes.USER) for r in p["rows"] if r[2] not in SEGMENTS]
        if used: p.update(types={n: self.types[n] for n in used}, unit=a)
        return p


class SegmentTypeDialog(W.QDialog):
    """The user's own segment shapes in the syntax of SegmentTypes.txt."""
    def __init__(self, parent):
        super().__init__(parent); self.setWindowTitle("Own segment shapes"); self.setObjectName("SegmentTypeDialog"); self.resize(720, 520); l = W.QVBoxLayout(self)
        n = W.QLabel("Written as in the SegmentTypes.txt of SolidWorks. x, y1 and y2 are in the units of the segment table, angles in radians. The value must be y1 at x1 and y2 at x2. An empty text leaves only the standard shapes."); n.setWordWrap(True); l.addWidget(n)
        self.text = W.QPlainTextEdit(); self.text.setObjectName("segtypes_text"); self.text.setStyleSheet("font-family: Consolas"); l.addWidget(self.text)
        self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setObjectName("segtypes_error"); l.addWidget(self.err)
        try: self.text.setPlainText(segtypes.load())
        except OSError as ex: self.err.setText(str(ex))
        h = W.QHBoxLayout(); l.addLayout(h)
        for t, name, f in (("Insert example", "segtypes_example", self.example), ("Add from a file…", "segtypes_file", lambda: self.add())):
            b = W.QPushButton(t); b.setObjectName(name); b.setAutoDefault(False); b.clicked.connect(f); h.addWidget(b)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); h.addWidget(bb); self.text.textChanged.connect(self.check); self.check()

    def _more(self, t): s = self.text.toPlainText().rstrip(); self.text.setPlainText((s + "\n\n" if s else "") + t)
    def example(self): self._more(segtypes.EXAMPLE)

    def add(self, name=None):
        if name is None: name, _ = W.QFileDialog.getOpenFileName(self, "Segment types", "", "Text (*.txt);;All files (*)")
        if not name: return
        try: self._more(open(name, encoding="utf-8-sig", errors="replace").read())
        except OSError as ex: self.err.setText(f"File not usable: {ex}")

    def check(self):
        try: d = segtypes.definitions(self.text.toPlainText())
        except ValueError as ex: self.err.setStyleSheet("color:#ff8a80"); self.err.setText(str(ex)); return False
        self.err.setStyleSheet(""); self.err.setText(("Usable: " + ", ".join(d)) if d else "No own shapes."); return True

    def _ok(self):
        if not self.check(): return
        try: segtypes.save(self.text.toPlainText())
        except OSError as ex: self.err.setText(f"Not saved: {ex}"); return
        self.accept()


class ProfileRows:
    """Input rows for segments, data points and expressions, shared by motors and forces."""
    def __init__(self, form, prefix, expr, results=()):
        self.seg = SegmentTable(prefix + "_segments"); self.data = W.QPlainTextEdit("0, 0\n1, 90\n2, 0"); self.data.setMaximumHeight(70); self.data.setObjectName(prefix + "_data")
        self.method = W.QComboBox(); self.method.addItems(["akima", "cubic", "linear"]); self.expr = W.QLineEdit(expr); self.expr.setObjectName(prefix + "_expr")
        self.against = W.QComboBox(); self.against.setObjectName(prefix + "_against"); self.against.addItems(["Time (s)", "Cycle angle (deg)"]); self.cycle = _spin(1e-6, 1e6, 1.0, suffix=" s")
        self.fun = W.QComboBox(); self.fun.setObjectName(prefix + "_functions"); self.fun.addItems(["Insert a function…"] + sorted(FUNCTIONS)); self.fun.activated.connect(lambda n: self._insert(self.fun, n, self.fun.itemText(n) + "("))
        self.res = W.QComboBox(); self.res.setObjectName(prefix + "_results"); self.res.addItems(["Insert a result (motion, acceleration, load)…"] + list(results)); self.res.activated.connect(lambda n: self._insert(self.res, n, "{" + self.res.itemText(n) + "}")); self.has_results = bool(results)
        self.res.setToolTip(f"Results in {UNITS}."); self.read = W.QPushButton("Load points from a file (x, value)…"); self.read.setObjectName(prefix + "_read"); self.read.clicked.connect(lambda: self.load_points())
        h = self.files = W.QWidget(); l = W.QHBoxLayout(h); l.setContentsMargins(0, 0, 0, 0); a, b = W.QPushButton("Save function…"), W.QPushButton("Open function…"); a.setObjectName(prefix + "_save"); b.setObjectName(prefix + "_open"); l.addWidget(a); l.addWidget(b)
        a.clicked.connect(lambda: self.save_function()); b.clicked.connect(lambda: self.open_function())
        T = ("segments", "data", "expression")
        self.rows = [(T, "Against", self.against), (T, "Time of one cycle", self.cycle), (("segments",), "Segments", self.seg), (("data",), "Interpolation", self.method), (("data",), "x, value", self.data), (("data",), "", self.read),
                     (("expression",), "f(t)", self.expr), (("expression",), "", self.fun), (("expression",), "", self.res), (T, "", self.files)]
        self.form = form; self.owner = None                           # owner: dialog with profile_use, profile_get, profile_set, profile_error

    def _insert(self, box, n, text):
        if n: self.expr.insert(text)
        box.setCurrentIndex(0); self.expr.setFocus()

    def load_points(self, name=None):
        if name is None: name, _ = W.QFileDialog.getOpenFileName(self.form.parentWidget(), "Points of the profile", "", "Text (*.csv *.txt);;All files (*)")
        if not name: return
        try: P = read_table(name, 2)
        except (OSError, ValueError) as ex: self.owner.profile_error(f"File not usable: {ex}"); return
        self.data.setPlainText("\n".join(f"{x:.12g}, {y:.12g}" for x, y in P))

    def save_function(self, name=None):
        try: use, kind, p = self.owner.profile_get(); force_function(dict(kind=kind, **p)).value(0.0)
        except Exception as ex: self.owner.profile_error(f"Function not usable: {ex}"); return
        if name is None: name, _ = W.QFileDialog.getSaveFileName(self.form.parentWidget(), "Save function", "", "Function (*.motionfn)")
        if name:
            try: save_function(name, use, kind, p)
            except OSError as ex: self.owner.profile_error(f"Not saved: {ex}")

    def open_function(self, name=None):
        if name is None: name, _ = W.QFileDialog.getOpenFileName(self.form.parentWidget(), "Open function", "", "Function (*.motionfn *.sldfnc);;All files (*)")
        if not name: return
        try: self.owner.profile_set(*load_function(name, self.owner.profile_get()[0]))
        except Exception as ex: self.owner.profile_error(f"File not usable: {ex}")

    def show(self, kind):
        cyc = self.against.currentIndex() == 1
        for ks, _, w in self.rows: self.form.setRowVisible(w, kind in ks and (w is not self.cycle or cyc) and (w is not self.res or (self.has_results and not cyc)))
        l = self.form.labelForField(self.expr); l.setText("f(CYCLE)" if cyc else "f(t)")

    def get(self, kind, a):
        if kind == "expression": p = dict(text=self.expr.text())
        elif kind == "segments": p = self.seg.get(a)
        else:
            rows = [r.replace(";", ",").split(",") for r in self.data.toPlainText().strip().splitlines() if r.strip()]
            p = {"t": [float(r[0]) for r in rows], "y": [float(r[1]) * a for r in rows], "method": self.method.currentText()}
        if self.against.currentIndex() == 1: p["cycle"] = self.cycle.value()
        return p

    def set(self, kind, p, a):
        self.against.setCurrentIndex(1 if p.get("cycle") else 0)
        if p.get("cycle"): self.cycle.setValue(p["cycle"])
        if kind == "expression": self.expr.setText(p["text"])
        elif kind == "segments": self.seg.set(p, a)
        else: self.data.setPlainText("\n".join(f"{t:.12g}, {y / a:.12g}" for t, y in zip(p["t"], p["y"]))); self.method.setCurrentText(p.get("method", "akima"))


class MaterialDialog(W.QDialog):
    """The user's table of material pairs."""
    COLS = (("a", "Material 1", 1), ("b", "Material 2", 1), ("mu_s", "Static friction", 1), ("mu_d", "Dynamic friction", 1), ("e", "Bounce (0 to 1)", 1), ("k", "Stiffness, N/mm^exp", 0), ("exp", "Exponent", 1), ("cmax", "Max damping, N·s/mm", 1e3),
            ("dmax", "Penetration, mm", 1e-3), ("source", "Source", 1))

    def __init__(self, parent):
        super().__init__(parent); self.setWindowTitle("Material pairs"); self.setObjectName("MaterialDialog"); self.resize(1050, 420); l = W.QVBoxLayout(self)
        n = W.QLabel("The order of the two materials does not matter. Empty cells leave the setting as it is. Stiffness, exponent, damping and penetration are for elastic contact. Published friction values differ widely; measured values of your own are better."); n.setWordWrap(True); l.addWidget(n)
        self.t = W.QTableWidget(0, len(self.COLS)); self.t.setObjectName("materials"); self.t.setHorizontalHeaderLabels([c[1] for c in self.COLS]); l.addWidget(self.t)
        self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setObjectName("material_error"); self.err.setStyleSheet("color:#ff8a80"); l.addWidget(self.err)
        try: rows = materials.load()
        except (OSError, ValueError) as ex: rows = []; self.err.setText(f"{ex}. OK replaces it with this table.")
        for r in rows: self._row(r)
        self.t.setStyleSheet("QTableWidget::item { padding: 0 6px; }")
        self.t.resizeColumnsToContents(); h = W.QHBoxLayout(); l.addLayout(h)
        for text, name, f in (("Add row", "material_add", lambda: (self._row({}), self.t.scrollToBottom(), self.t.setCurrentCell(self.t.rowCount() - 1, 0))), ("Delete row", "material_delete", lambda: self.t.removeRow(self.t.currentRow()))):
            b = W.QPushButton(text); b.setObjectName(name); b.clicked.connect(f); b.setAutoDefault(False); h.addWidget(b)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); h.addWidget(bb)

    def _unit(self, key, scale, exp): return 1e3 ** (exp or 1.5) if key == "k" else scale

    def _row(self, r):
        n = self.t.rowCount(); self.t.insertRow(n)
        for c, (k, _, s) in enumerate(self.COLS):
            v = r.get(k); self.t.setItem(n, c, W.QTableWidgetItem("" if v is None else v if isinstance(v, str) else f"{v / self._unit(k, s, r.get('exp')):.6g}"))

    def rows(self):
        out = []
        for n in range(self.t.rowCount()):
            x = {k: (self.t.item(n, c).text() if self.t.item(n, c) else "").strip() for c, (k, _, _) in enumerate(self.COLS)}
            if not any(x.values()): continue
            for k, lab, s in self.COLS[2:9]:
                if x[k]:
                    try: x[k] = float(x[k].replace(",", "."))
                    except ValueError: raise ValueError(f"row {n + 1}: '{x[k]}' is not a number ({lab})") from None
            for k, _, s in self.COLS[2:9]:
                if x[k] != "": x[k] *= self._unit(k, s, x["exp"] or None) if k != "exp" else 1
            out.append(x)
        return out

    def _ok(self):
        try: materials.save(self.rows())
        except (OSError, ValueError) as ex: self.err.setText(f"Not saved: {ex}"); return
        self.accept()


class MaterialRow(W.QWidget):
    """Choice of a material pair and a button for the table. chosen(row) is called with the values of the pair."""
    def __init__(self, prefix, chosen, names=None):
        super().__init__(); l = W.QHBoxLayout(self); l.setContentsMargins(0, 0, 0, 0); self.box = W.QComboBox(); self.box.setObjectName(prefix + "_materials"); self.edit = W.QPushButton("Table…"); self.edit.setObjectName(prefix + "_table"); self.edit.setAutoDefault(False)
        l.addWidget(self.box, 1); l.addWidget(self.edit); self.chosen = chosen; self.fill(names); self.box.activated.connect(self._pick); self.edit.clicked.connect(self._edit)

    def fill(self, names=None):
        try: self.rows = materials.load()
        except (OSError, ValueError) as ex: self.rows = []; self.box.setToolTip(str(ex))
        self.box.clear(); self.box.addItem("own values"); self.box.addItems([f"{r['a']} - {r['b']}" for r in self.rows])
        if names:
            for n, r in enumerate(self.rows):
                if {r["a"], r["b"]} == set(names): self.box.setCurrentIndex(n + 1)

    def _pick(self, n):
        if n: r = self.rows[n - 1]; self.box.setToolTip(r["source"]); self.chosen(r)

    def names(self): n = self.box.currentIndex(); return [self.rows[n - 1]["a"], self.rows[n - 1]["b"]] if n > 0 else None
    def own(self): self.box.setCurrentIndex(0)

    def _edit(self):
        n = self.names()
        if MaterialDialog(self.window()).exec(): self.fill(n)


class CurvePick(W.QGroupBox):
    """A curve of a part: an edge, the outline of a flat face (with corners) or points from a file."""
    changed = Signal()

    def __init__(self, title, name, owner, parts=(), corners=False):
        """owner: dialog with request_pick; corners: offer outlines and a choice of the part."""
        super().__init__(title); self.owner, self.data, self.corners = owner, None, corners; f = W.QFormLayout(self); self.info = W.QLabel(); self.info.setObjectName(name + "_info"); f.addRow(self.info)
        self.part = W.QComboBox(); self.part.setObjectName(name + "_part"); self.part.addItems([GROUND] + list(parts)); h = W.QHBoxLayout(); f.addRow("On part", self.part) if corners else None; f.addRow(h)
        for text, n, slot in (("Pick an edge…", "edge", lambda: self._pick(True)), ("Pick an outline…", "outline", lambda: self._pick("outline")), ("From a file…", "file", lambda: self.load())):
            if n == "outline" and not corners: continue
            b = W.QPushButton(text); b.setObjectName(f"{name}_{n}"); b.clicked.connect(slot); h.addWidget(b)
        self._show()

    def _show(self):
        if self.data is None: self.info.setText("No curve yet."); return
        n = len(self.data["pieces"]); L = sum(Path(p, self.data["closed"] and n == 1).L for p in self.data["pieces"])
        self.info.setText(f"Length {L * 1e3:.3f} mm, {'closed' if self.data['closed'] or (n > 1 and np.allclose(self.data['pieces'][0][0], self.data['pieces'][-1][-1])) else 'open'}" + (f", {n} pieces between corners" if n > 1 else ""))

    def set(self, pieces, closed, part=None):
        self.data = dict(pieces=[np.asarray(p, float).tolist() for p in pieces], closed=bool(closed))
        if part and self.part.findText(part) >= 0: self.part.setCurrentText(part)
        self._show(); self.changed.emit()

    def _pick(self, mode):
        d = self.owner
        if not d.request_pick: return
        def done(found, part):
            if found is not None: self.set(found[0] if mode == "outline" else [found[0]], found[1], part); self.picked(part)
            d.show(); d.raise_()
        d.hide(); d.request_pick(done, edge=mode)

    def picked(self, part): pass

    def load(self, name=None):
        if name is None: name, _ = W.QFileDialog.getOpenFileName(self, "Points of the curve", "", "Text (*.csv *.txt);;All files (*)")
        if not name: return
        try: P = read_table(name, 3) * 1e-3
        except (OSError, ValueError) as ex: self.owner.err.setText(f"File not usable: {ex}"); return
        c = np.linalg.norm(P[0] - P[-1]) < 1e-9 and len(P) > 3; self.set([P[:-1] if c else P], c)

    def get(self): return {"part": self.part.currentText(), **self.data} if self.data else None


class JointDialog(W.QDialog):
    def __init__(self, parent, part_names, joint: JointDef | None = None, request_pick=None, next_name="Joint1", results=()):
        super().__init__(parent)
        self.setWindowTitle("Joint / mate"); self.setObjectName("JointDialog")
        self.request_pick = request_pick
        f = W.QFormLayout(self)
        self.name = W.QLineEdit(joint.name if joint else next_name); self.name.setObjectName("joint_name")
        self.kind = W.QComboBox(); self.kind.setObjectName("joint_kind"); self.kind.addItems(JOINT_KINDS)
        self.a = W.QComboBox(); self.a.setObjectName("joint_a"); self.a.addItems([GROUND] + part_names)
        self.b = W.QComboBox(); self.b.setObjectName("joint_b"); self.b.addItems(part_names)
        self.point = Vec3(name="point", suffix=" mm"); self.axis = Vec3((0, 0, 1), name="axis")
        pick = W.QPushButton("Pick axis/point from a face in the 3D view…"); pick.setObjectName("joint_pick"); pick.clicked.connect(self._pick)
        f.addRow("Name", self.name); f.addRow("Type", self.kind)
        f.addRow("Part A (reference)", self.a); f.addRow("Part B (reactions reported on B)", self.b)
        f.addRow("Point (world)", self.point); f.addRow("Axis (world)", self.axis); f.addRow(pick); self.form, self.pickb = f, pick
        self.axis2 = Vec3((0, 0, 1), name="axis2"); self.axis2_l = W.QLabel("Second axis (on B, world)"); f.addRow(self.axis2_l, self.axis2)
        self.point2 = Vec3(name="point2", suffix=" mm"); self.point2_l = W.QLabel("Point on B (world)"); f.addRow(self.point2_l, self.point2)
        self.path = dict(joint.path) if joint and joint.path else None; self.pbox = W.QGroupBox("Path on part A"); pl = W.QFormLayout(self.pbox); f.addRow(self.pbox); self.path_l = W.QLabel(); self.path_l.setObjectName("path_info"); pl.addRow(self.path_l)
        self.path_pick = W.QPushButton("Pick an edge in the 3D view…"); self.path_pick.setObjectName("path_pick"); self.path_pick.clicked.connect(self._pick_path); pl.addRow(self.path_pick)
        self.path_file = W.QPushButton("Load points from a file (x, y, z in mm)…"); self.path_file.setObjectName("path_file"); self.path_file.clicked.connect(lambda: self.load_path()); pl.addRow(self.path_file)
        self.closed = W.QCheckBox("Closed curve"); self.follow = W.QCheckBox("Part B follows the direction of the path"); self.roll = W.QCheckBox("and does not roll against the up direction"); self.up = Vec3((0, 0, 1), name="path_up")
        for w, n in ((self.closed, "path_closed"), (self.follow, "path_follow"), (self.roll, "path_roll"), (self.up, "path_up")): w.setObjectName(n); pl.addRow("Up (world)", w) if w is self.up else pl.addRow(w)
        if self.path: self.closed.setChecked(self.path.get("closed", False)); self.follow.setChecked(self.path.get("follow", False)); self.roll.setChecked(self.path.get("up") is not None); self.up.set(self.path.get("up") or (0, 0, 1))
        for w in (self.follow, self.roll, self.closed): w.toggled.connect(self._refresh)
        self.c1 = CurvePick("Curve on part A", "curve1", self); self.c2 = CurvePick("Curve on part B", "curve2", self); f.addRow(self.c1); f.addRow(self.c2)
        self.c1.picked = lambda p: self.a.setCurrentText(p) if p else None; self.c2.picked = lambda p: self.b.setCurrentText(p) if p else None
        if joint and joint.kind == "curve": self.path = None; [c.set([p["points"]], p.get("closed", False)) for c, p in ((self.c1, joint.path), (self.c2, joint.path2))]
        self.pl = pl; self.lead = _spin(val=5.0, suffix=" mm/turn"); self.lead.setObjectName("joint_lead"); self.lead_l = W.QLabel("Lead (+ = right-hand)"); f.addRow(self.lead_l, self.lead)
        self.help = W.QLabel(); self.help.setWordWrap(True); f.insertRow(2, self.help)
        self.bush = BushingBox("Flexible joint (bushing)", joint.bushing if joint else None); self.bush.setObjectName("bushing_group")
        self.mbox = W.QGroupBox("Motor on this joint"); self.mbox.setCheckable(True); self.mbox.setChecked(False); self.mbox.setObjectName("motor_group")
        ml = W.QFormLayout(self.mbox)
        self.mkind = W.QComboBox(); self.mkind.setObjectName("motor_kind")
        self.mkind.addItems(MOTOR_KINDS)
        ml.addRow("Motion", self.mkind)
        self.p_speed = _spin(val=60.0); self.p_speed.setObjectName("motor_speed")
        self.p_amp = _spin(val=30.0); self.p_freq = _spin(val=1.0); self.p_phase = _spin(); self.p_off = _spin()
        self.p_disp = _spin(val=90.0); self.p_t0 = _spin(val=0.0); self.p_dur = _spin(val=1.0)
        self.prof = ProfileRows(ml, "motor", "45*pi/180*sin(2*pi*t)", results); self.prof.owner = self; self.quant = W.QComboBox(); self.quant.setObjectName("motor_quantity"); self.quant.addItems(QUANTITIES)
        self.unit_lbl = W.QLabel()
        ml.addRow(self.unit_lbl)
        self.rows = {
            "constant": [("Speed", self.p_speed)],
            "oscillating": [("Amplitude", self.p_amp), ("Frequency (Hz)", self.p_freq), ("Phase (deg)", self.p_phase), ("Offset", self.p_off)],
            "distance": [("Total displacement", self.p_disp), ("Start (s)", self.p_t0), ("Duration (s)", self.p_dur)],
        }
        self._mrows = []
        for k, lst in self.rows.items():
            for lab, w in lst:
                lw = W.QLabel(lab); ml.addRow(lw, w); self._mrows.append(((k,), lw, w))
        lw = W.QLabel("Values are"); ml.addRow(lw, self.quant); self._mrows.append((("segments", "data", "expression"), lw, self.quant))
        for ks, lab, w in self.prof.rows: ml.addRow(lab, w)
        self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setObjectName("joint_error"); self.err.setStyleSheet("color:#ff8a80")
        self.fric = FrictionBox(joint.friction if joint else None); self.fric.setObjectName("friction_group"); self.fric.toggled.connect(self._refresh)
        for w in (self.fric.mu, *self.fric.w.values()): w.valueChanged.connect(lambda _: self.err.clear())
        self.lim = LimitBox(joint.limits if joint else None); self.lim.toggled.connect(self._refresh)
        for _, c, s in self.lim.w.values(): c.toggled.connect(lambda _: self.err.clear()); s.valueChanged.connect(lambda _: self.err.clear())
        f.addRow(self.mbox); f.addRow(self.bush); f.addRow(self.fric); f.addRow(self.lim); f.addRow(self.err); self.bush.toggled.connect(self._refresh)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.prof.seg.changed.connect(self.err.clear)
        for c in (self.kind, self.mkind, self.quant, self.prof.against): c.currentTextChanged.connect(self._refresh)
        if joint:
            self.kind.setCurrentText(joint.kind); self.a.setCurrentText(joint.a); self.b.setCurrentText(joint.b)
            self.point.set(np.array(joint.point) * 1e3); self.axis.set(joint.axis)
            if joint.axis2: self.axis2.set(joint.axis2)
            if joint.point2: self.point2.set(np.array(joint.point2) * 1e3)
            if joint.kind == "screw": self.lead.setValue(joint.lead * 1e3)
            if joint.motor: self._load_motor(joint)
        self._refresh()

    def _rot(self): return self.kind.currentText() not in LINEAR

    def _refresh(self):
        self.err.clear(); kd = self.kind.currentText(); can = kd in MOTOR_JOINTS; self.help.setText(HELP[kd])
        for w in (self.axis2, self.axis2_l): w.setVisible(kd in ("universal", "perpendicular", "angle"))
        for w in (self.lead, self.lead_l): w.setVisible(kd == "screw")
        for w in (self.point2, self.point2_l): w.setVisible(kd == "distance")
        [w.setVisible(kd == "curve") for w in (self.c1, self.c2)]; [self.form.setRowVisible(w, kd != "curve") for w in (self.point, self.axis, self.pickb)]
        self.pbox.setVisible(kd == "path"); self.pl.setRowVisible(self.roll, self.follow.isChecked()); self.pl.setRowVisible(self.up, self.follow.isChecked() and self.roll.isChecked()); self.bush.setVisible(kd not in ("path", "curve"))
        if self.path is None: self.path_l.setText("No path yet.")
        else: p = np.array(self.path["points"]); self.path_l.setText(f"{len(p)} points, length {np.linalg.norm(np.diff(np.vstack([p, p[:1]]) if self.closed.isChecked() else p, axis=0), axis=1).sum() * 1e3:.3f} mm")
        self.bush.show_rows(); self.bush.axes(None if kd in ("spherical", "distance") else (0, 0, 1) if kd == "fixed" else self.axis.get())
        self.fric.show_for(kd); self.lim.show_for(kd)
        self.mbox.setEnabled(can)
        if not can: self.mbox.setChecked(False)
        k = self.mkind.currentText()
        for kk, lw, w in self._mrows:
            lw.setVisible(k in kk); w.setVisible(k in kk)
        self.prof.show(k)
        n = ["", "/s", "/s²"][self.quant.currentIndex()] if k in ("segments", "data", "expression") else ""
        if k == "expression": u = f"Value in {'rad' if self._rot() else 'm'}{n}, t in seconds, angles in rad (30D = 30 deg)"
        elif k in ("segments", "data"): u = f"Values in {'deg' if self._rot() else 'mm'}{n}"
        else: u = "Speed in rpm, angles in degrees" if self._rot() else "Speed in mm/s, lengths in mm"
        self.unit_lbl.setText(u + (". The motion starts at 0." if n else "") + (" With a result in the expression the motor follows it with a time constant of 1 ms and starts from the pose drawn." if k == "expression" else "")); self.unit_lbl.setWordWrap(True)
        self.p_speed.setSuffix(" rpm" if self._rot() else " mm/s")
        for w in (self.p_amp, self.p_disp, self.p_off): w.setSuffix(" deg" if self._rot() else " mm")

    def _ok(self):
        try:
            m = self.result().motor
            if m: m.function().value(0.0)
            j = self.result()
            if j.kind == "path":
                if self.path is None: raise ValueError("pick an edge or load points first")
                pt = Path(self.path["points"], self.closed.isChecked()); d = np.linalg.norm(pt.at(pt.nearest(np.array(j.point)))[0] - j.point)
                if d > 1e-4: raise ValueError(f"the point of B is {d * 1e3:.3g} mm away from the path. The nearest point on the path is " + ", ".join(f"{x * 1e3 + 0.0:.4f}" for x in pt.at(pt.nearest(np.array(j.point)))[0]) + " mm")
            if j.kind == "curve":
                if not (j.path and j.path2): raise ValueError("choose a curve on each part first")
                common_plane(j.path["points"], j.path2["points"], j.name)
            if j.kind == "distance" and np.allclose(j.point, j.point2, atol=1e-6): raise ValueError("the two points are the same")
            if j.friction: JointFriction(j, j.friction)
            for k in ("turn", "slide"):
                lo, hi = (j.limits or {}).get(k) or (None, None); lo, hi = -math.inf if lo is None else lo, math.inf if hi is None else hi
                if not lo <= 0 <= hi or lo >= hi: raise ValueError("the position drawn (0) must lie between the limits")
            if j.limits and j.bushing: raise ValueError("limits do not work together with a bushing")
        except Exception as ex: self.err.setText(f"Not usable: {ex}"); return
        self.accept()

    def _pick(self):
        if self.request_pick:
            self.hide(); self.request_pick(self._picked)

    def set_path(self, points, closed):
        self.path = dict(points=np.asarray(points).tolist()); self.closed.setChecked(bool(closed)); self._refresh()

    def _pick_path(self):
        if not self.request_pick: return
        def done(found, part):
            if found is not None:
                self.set_path(*found)
                if part and part != self.b.currentText(): self.a.setCurrentText(part)
            self.show(); self.raise_()
        self.hide(); self.request_pick(done, edge=True)

    def load_path(self, name=None):
        if name is None: name, _ = W.QFileDialog.getOpenFileName(self, "Points of the path", "", "Text (*.csv *.txt);;All files (*)")
        if not name: return
        try: P = read_table(name, 3) * 1e-3
        except (OSError, ValueError) as ex: self.err.setText(f"File not usable: {ex}"); return
        c = np.linalg.norm(P[0] - P[-1]) < 1e-9 and len(P) > 3; self.set_path(P[:-1] if c else P, c)

    def _picked(self, info, part):
        if info is not None:
            self.point.set(np.array(info.point) * 1e3); self.axis.set(info.axis)
            if info.kind == "cylinder" and self.kind.currentText() == "fixed": pass
            if part and self.b.currentText() != part and self.a.currentText() == GROUND:
                pass
            if part:
                if self.b.currentText() == self.b.itemText(0) and self.b.currentText() != part: self.b.setCurrentText(part)
        self.show(); self.raise_()

    def _load_motor(self, joint):
        m = joint.motor; self.mbox.setChecked(True); self.mkind.setCurrentText(m.kind); p = m.params
        a = 180 / math.pi if joint.kind not in LINEAR else 1e3
        if m.kind == "constant": self.p_speed.setValue(p["speed"] * (60 / (2 * math.pi) if joint.kind not in LINEAR else 1e3))
        elif m.kind == "oscillating":
            self.p_amp.setValue(p["amplitude"] * a); self.p_freq.setValue(p["freq_hz"]); self.p_phase.setValue(math.degrees(p.get("phase", 0))); self.p_off.setValue(p.get("offset", 0) * a)
        elif m.kind == "distance": self.p_disp.setValue(p["displacement"] * a); self.p_t0.setValue(p["start"]); self.p_dur.setValue(p["duration"])
        else: self.quant.setCurrentText(p.get("quantity", "displacement")); self.prof.set(m.kind, p, 1 / a)

    def profile_error(self, text): self.err.setText(text)
    def profile_get(self): m = self.result().motor; return ("rotation" if self._rot() else "travel"), m.kind, m.params
    def profile_set(self, kind, p): self.mkind.setCurrentText(kind); self.quant.setCurrentText(p.get("quantity", "displacement")); self.prof.set(kind, p, math.pi / 180 if self._rot() else 1e-3); self._refresh()

    def result(self) -> JointDef:
        rot = self._rot(); a = math.pi / 180 if rot else 1e-3
        motor = None
        if self.mbox.isChecked() and self.mbox.isEnabled():
            k = self.mkind.currentText()
            if k == "constant": p = {"speed": self.p_speed.value() * (2 * math.pi / 60 if rot else 1e-3)}
            elif k == "oscillating": p = {"amplitude": self.p_amp.value() * a, "freq_hz": self.p_freq.value(), "phase": math.radians(self.p_phase.value()), "offset": self.p_off.value() * a}
            elif k == "distance": p = {"displacement": self.p_disp.value() * a, "start": self.p_t0.value(), "duration": self.p_dur.value()}
            else: p = {**self.prof.get(k, a), "quantity": self.quant.currentText()}
            motor = MotorDef(k, p)
        ax = np.array(self.axis.get(), float); one = lambda c: dict(points=c.data["pieces"][0], closed=c.data["closed"]) if c.data and self.kind.currentText() == "curve" else None
        return JointDef(self.name.text().strip() or "Joint", self.kind.currentText(), self.a.currentText(), self.b.currentText(),
                        (np.array(self.point.get()) * 1e-3).tolist(), (ax / np.linalg.norm(ax)).tolist() if np.linalg.norm(ax) else [0, 0, 1], motor,
                        self.axis2.get() if self.kind.currentText() in ("universal", "perpendicular", "angle") else None,
                        self.lead.value() * 1e-3 if self.kind.currentText() == "screw" else 0.0, self.bush.get() if self.bush.isChecked() and self.kind.currentText() not in ("path", "curve") else None, self.fric.get(self.kind.currentText()), limits=self.lim.get(self.kind.currentText()), point2=(np.array(self.point2.get()) * 1e-3).tolist() if self.kind.currentText() == "distance" else None,
                        path=dict(points=self.path["points"], closed=self.closed.isChecked(), follow=self.follow.isChecked(), up=self.up.get() if self.follow.isChecked() and self.roll.isChecked() else None) if self.path and self.kind.currentText() == "path" else one(self.c1), path2=one(self.c2))


class CouplingDialog(W.QDialog):
    """Gears, rack and pinion, ratio and cam between two existing joints."""
    LABEL = {"gear": "Gears", "rack": "Rack and pinion", "ratio": "Motion ratio", "cam": "Cam and follower"}
    NOTE = {"gear": "Gears are part B of two parallel revolute joints. Pitch radii follow from the axis distance and the teeth. The tooth force loads the pivots.",
            "rack": "Pinion: part B of a revolute joint. Rack: part B of a prismatic joint at right angles to it.",
            "ratio": "Joint 2 moves by the ratio times joint 1. Carries force or torque along the joint axes only: no side load on the bearings.",
            "cam": "Joint 2 follows the lift for the angle of joint 1. It never lifts off and gives no side load; for the real cam shape use Add contact."}

    def __init__(self, parent, joints, c: CouplingDef | None = None, next_name="Coupling1"):
        super().__init__(parent); self.setWindowTitle("Gear / cam / coupling"); self.setObjectName("CouplingDialog"); self.kinds = {j.name: j.kind for j in joints}
        f = W.QFormLayout(self); rot = [j.name for j in joints if j.kind in ("revolute", "screw")]; lin = [j.name for j in joints if j.kind == "prismatic"]
        self._names = {"gear": ([j.name for j in joints if j.kind == "revolute"],) * 2, "rack": ([j.name for j in joints if j.kind == "revolute"], lin), "ratio": (rot + lin, rot + lin), "cam": (rot, lin + rot)}
        self.name = W.QLineEdit(c.name if c else next_name); self.name.setObjectName("coupling_name")
        self.kind = W.QComboBox(); self.kind.setObjectName("coupling_kind"); self.kind.addItems([self.LABEL[k] for k in COUPLING_KINDS])
        self.note = W.QLabel(); self.note.setWordWrap(True)
        self.ja = W.QComboBox(); self.ja.setObjectName("coupling_a"); self.jb = W.QComboBox(); self.jb.setObjectName("coupling_b")
        for lab, w in (("Name", self.name), ("Type", self.kind), ("", self.note), ("Joint 1 (driver)", self.ja), ("Joint 2 (driven)", self.jb)): f.addRow(lab, w)
        self.z1 = _spin(1e-3, 1e6, 20, 3); self.z2 = _spin(1e-3, 1e6, 40, 3); self.internal = W.QCheckBox("Internal (ring) gear"); self.pa = _spin(0, 45, 20, 2, " deg")
        self.rad = _spin(1e-6, 1e6, 20, 4, " mm"); self.flip = W.QCheckBox("Rack on the other side of the pinion")
        self.ratio = _spin(val=1.0); self.ratio_l = W.QLabel()
        self.prof = W.QComboBox(); self.prof.addItems(["rise, dwell, fall", "table"])
        self.lift = _spin(val=10.0); self.rise = _spin(0.01, 360, 90, 3, " deg"); self.dwell = _spin(0, 360, 60, 3, " deg"); self.fall = _spin(0.01, 360, 90, 3, " deg"); self.start = _spin(-360, 360, 0, 3, " deg")
        self.table = W.QPlainTextEdit("0, 0\n90, 5\n180, 10\n270, 5"); self.table.setMaximumHeight(90)
        self.rows = []
        for ks, lab, w in (("gear", "Teeth, gear 1", self.z1), ("gear", "Teeth, gear 2", self.z2), ("gear", "", self.internal), ("rack", "Pitch radius", self.rad), ("rack", "", self.flip),
                           ("gear rack", "Pressure angle", self.pa), ("ratio", self.ratio_l, self.ratio), ("cam", "Profile", self.prof), ("cam0", "Lift", self.lift), ("cam0", "Rise", self.rise),
                           ("cam0", "Dwell at top", self.dwell), ("cam0", "Fall", self.fall), ("cam0", "Rise starts at", self.start), ("cam1", "Cam angle (deg), lift", self.table)):
            lw = lab if isinstance(lab, W.QLabel) else W.QLabel(lab); f.addRow(lw, w); self.rows.append((ks.split(), lw, w))
        for n in ("z1", "z2", "internal", "pa", "rad", "flip", "ratio", "prof", "lift", "rise", "dwell", "fall", "start", "table"): getattr(self, n).setObjectName(f"coupling_{n}")
        self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setStyleSheet("color:#ff8080"); f.addRow(self.err)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)
        self.kind.currentTextChanged.connect(self._kind); self.prof.currentTextChanged.connect(self._refresh)
        self.ja.currentTextChanged.connect(self._refresh); self.jb.currentTextChanged.connect(self._refresh)
        if c: self.kind.setCurrentText(self.LABEL[c.kind])
        self._kind()
        if c: self._load(c)

    def k(self): return COUPLING_KINDS[self.kind.currentIndex()]
    def _lin(self, combo): return self.kinds.get(combo.currentText()) == "prismatic"
    def _out(self): return 1e-3 if self._lin(self.jb) else math.pi / 180            # SI per display unit of joint 2

    def _kind(self):
        for cb, names in zip((self.ja, self.jb), self._names[self.k()]):
            old = cb.currentText(); cb.blockSignals(True); cb.clear(); cb.addItems(names)
            if old in names: cb.setCurrentText(old)
            cb.blockSignals(False)
        if self.jb.currentText() == self.ja.currentText() and self.jb.count() > 1: self.jb.setCurrentIndex(1 if self.ja.currentIndex() == 0 else 0)
        self._refresh()

    def _refresh(self):
        k = self.k(); on = {k, "cam0" if self.prof.currentIndex() == 0 else "cam1"} if k == "cam" else {k}
        for ks, lw, w in self.rows: v = bool(on & set(ks)); lw.setVisible(v); w.setVisible(v)
        self.note.setText(self.NOTE[k]); self.err.clear()
        a, b = self._lin(self.ja), self._lin(self.jb)
        self.ratio_l.setText(("mm" if b else "deg") + " of joint 2 per " + ("mm" if a else "turn" if b else "deg") + " of joint 1")
        self.lift.setSuffix(" mm" if b else " deg"); self.adjustSize()

    def _rs(self): return self._out() / (1e-3 if self._lin(self.ja) else 2 * math.pi if self._lin(self.jb) else math.pi / 180)

    def _load(self, c):
        p = c.params; self.ja.setCurrentText(c.joint_a); self.jb.setCurrentText(c.joint_b)
        if c.kind == "gear": self.z1.setValue(p["z1"]); self.z2.setValue(p["z2"]); self.internal.setChecked(p["internal"])
        if c.kind == "rack": self.rad.setValue(p["radius"] * 1e3); self.flip.setChecked(p["flip"])
        if c.kind in ("gear", "rack"): self.pa.setValue(math.degrees(p["pressure_angle"]))
        if c.kind == "ratio": self.ratio.setValue(p["ratio"] / self._rs())
        if c.kind == "cam":
            if p.get("table"): self.prof.setCurrentIndex(1); self.table.setPlainText("\n".join(f"{a:g}, {y / self._out():.9g}" for a, y in p["table"]))
            else:
                self.lift.setValue(p["lift"] / self._out())
                for n in ("rise", "dwell", "fall", "start"): getattr(self, n).setValue(math.degrees(p[n]))

    def _ok(self):
        try:
            c = self.result()
            if not c.joint_a or not c.joint_b or c.joint_a == c.joint_b: raise ValueError("Needs two different joints of the right type. Add them first.")
            if c.kind in ("ratio", "cam"): c.function()
        except (ValueError, IndexError) as ex: self.err.setText(str(ex)); return
        self.accept()

    def result(self) -> CouplingDef:
        k = self.k(); r = math.radians
        if k == "gear": p = dict(z1=self.z1.value(), z2=self.z2.value(), internal=self.internal.isChecked(), pressure_angle=r(self.pa.value()))
        elif k == "rack": p = dict(radius=self.rad.value() * 1e-3, flip=self.flip.isChecked(), pressure_angle=r(self.pa.value()))
        elif k == "ratio": p = dict(ratio=self.ratio.value() * self._rs())
        elif self.prof.currentIndex() == 1:
            rows = [x.replace(";", ",").split(",") for x in self.table.toPlainText().strip().splitlines() if x.strip()]
            p = dict(table=[[float(x[0]), float(x[1]) * self._out()] for x in rows])
        else: p = dict(lift=self.lift.value() * self._out(), rise=r(self.rise.value()), dwell=r(self.dwell.value()), fall=r(self.fall.value()), start=r(self.start.value()))
        return CouplingDef(self.name.text().strip() or "Coupling", k, self.ja.currentText(), self.jb.currentText(), p)


class SpringDialog(W.QDialog):
    """Linear or torsional spring and damper. Units with an exponent n: N/mm^n, N·m/deg^n."""
    def __init__(self, parent, part_names, force: ForceDef | None = None, request_pick=None, next_name="Spring1"):
        super().__init__(parent); self.setWindowTitle("Spring / damper"); self.setObjectName("SpringDialog")
        self.request_pick = request_pick; f = self.form = W.QFormLayout(self)
        self.name = W.QLineEdit(force.name if force else next_name)
        self.type = W.QComboBox(); self.type.setObjectName("spring_type"); self.type.addItems(["Linear", "Torsional"])
        self.a = W.QComboBox(); self.a.addItems([GROUND] + part_names); self.b = W.QComboBox(); self.b.addItems([GROUND] + part_names)
        self.pa = Vec3(name="pa", suffix=" mm"); self.pb = Vec3(name="pb", suffix=" mm"); self.ax = Vec3((0, 0, 1), name="spring_axis")
        self.k = _spin(0, 1e12, 100.0, 6); self.c = _spin(0, 1e12, 0.0, 6); self.ke = W.QComboBox(); self.ke.addItems([str(n) for n in (1, 2, 3, 4, -1, -2, -3, -4)]); self.ce = W.QComboBox(); self.ce.addItems([str(n) for n in (1, 2, 3, 4, -1, -2, -3, -4)])
        for w, n in ((self.k, "k"), (self.c, "c"), (self.ke, "k_exp"), (self.ce, "c_exp")): w.setObjectName("spring_" + n)
        self.l0 = _spin(0, 1e9, 0.0, 4, " mm"); self.auto = W.QCheckBox("Free length = current distance"); self.auto.setChecked(True); self.th = _spin(-1e6, 1e6, 0.0, 4, " deg"); self.th.setObjectName("spring_free_angle")
        self.pick_a = W.QPushButton("Pick point A on a face…"); self.pick_a.clicked.connect(lambda: self._pick(self.pa)); self.pick_b = W.QPushButton("Pick point B on a face…"); self.pick_b.clicked.connect(lambda: self._pick(self.pb))
        self.pick_x = W.QPushButton("Pick axis and part B on a face…"); self.pick_x.clicked.connect(lambda: self._pick(self.ax))
        for lab, w in (("Name", self.name), ("Type", self.type), ("Attach to part A", self.a), ("Point on A (world)", self.pa), ("Axis, fixed on A (world)", self.ax), ("Attach to part B", self.b),
                       ("Point on B (world)", self.pb), ("Spring constant", self.k), ("Spring exponent", self.ke), ("Damping constant", self.c), ("Damper exponent", self.ce), ("", self.auto), ("Free length", self.l0), ("Free angle", self.th)):
            f.addRow(lab, w)
        for b in (self.pick_a, self.pick_b, self.pick_x): f.addRow(b)
        self.note = W.QLabel("The free angle is where the spring is relaxed, turned from the position drawn (0 = relaxed as drawn). Positive turns part B by the right-hand rule about the axis. Full turns are counted."); self.note.setWordWrap(True); f.addRow(self.note)
        self.draw = W.QGroupBox("Show the spring in the 3D view (no effect on the forces)"); self.draw.setObjectName("spring_draw"); self.draw.setCheckable(True); dl = W.QFormLayout(self.draw)
        self.dd = _spin(0.001, 1e5, 10.0, 3, " mm"); self.dn = _spin(0.5, 200, 8.0, 1); self.dw = _spin(0.001, 1e4, 1.0, 3, " mm")
        for lab, w, n in (("Coil diameter", self.dd, "coil_d"), ("Number of coils", self.dn, "coils"), ("Wire diameter", self.dw, "wire_d")): w.setObjectName("spring_" + n); dl.addRow(lab, w)
        f.addRow(self.draw); self.own = [False]; [w.valueChanged.connect(lambda _: self.own.__setitem__(0, True)) for w in (self.dd, self.dn, self.dw)]
        self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setObjectName("spring_error"); self.err.setStyleSheet("color:#ff8a80"); f.addRow(self.err)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)
        if force:
            p = force.params; tors = force.kind == "torsion"; self.type.setCurrentIndex(int(tors)); self.a.setCurrentText(p["a"]); self.b.setCurrentText(p["b"]); ke, ce = p.get("k_exp", 1.0), p.get("c_exp", 1.0)
            self.ke.setCurrentText(f"{ke:g}"); self.ce.setCurrentText(f"{ce:g}"); u = self._u(); self.k.setValue(p.get("k", 0.0) / u**ke); self.c.setValue(p.get("c", 0.0) / u**ce)
            if tors: self.pa.set(np.array(p["point"]) * 1e3); self.ax.set(p["axis"]); self.th.setValue(math.degrees(p.get("free_angle", 0.0)))
            else:
                self.pa.set(np.array(p["point_a"]) * 1e3); self.pb.set(np.array(p["point_b"]) * 1e3); self.auto.setChecked(p.get("free_length") is None)
                if p.get("free_length") is not None: self.l0.setValue(p["free_length"] * 1e3)
        d = force.params.get("display", {}) if force else {}; self.draw.setChecked(d is not None)
        if d: self.dd.setValue(d["coil_d"] * 1e3); self.dn.setValue(d["coils"]); self.dw.setValue(d["wire_d"] * 1e3)
        self.own[0] = bool(d)                                        # sizes typed in; otherwise they follow from the length
        for v in (*self.pa.s, *self.pb.s): v.valueChanged.connect(lambda _: self._auto_size())
        self._auto_size()
        for c in (self.type, self.ke, self.ce): c.currentTextChanged.connect(self._refresh)
        self.auto.toggled.connect(self._refresh); self._refresh()

    def _auto_size(self):
        if self.own[0]: return
        L = 0.05 if self._tors() else float(np.linalg.norm(np.subtract(self.pb.get(), self.pa.get()))) * 1e-3
        for w, v in zip((self.dd, self.dn, self.dw), coil.sizes(L)): w.blockSignals(True); w.setValue(v * (1 if w is self.dn else 1e3)); w.blockSignals(False)

    def _tors(self): return self.type.currentIndex() == 1
    def _u(self): return math.degrees(1) if self._tors() else 1e3                       # display units (deg, mm) per rad or m

    def _refresh(self, *_):
        self.err.clear(); t = self._tors(); f = self.form; self._auto_size()
        for w in (self.pb, self.auto, self.pick_a, self.pick_b): f.setRowVisible(w, not t)
        f.setRowVisible(self.l0, not t and not self.auto.isChecked())
        for w in (self.ax, self.th, self.pick_x, self.note): f.setRowVisible(w, t)
        f.labelForField(self.pa).setText("Point on the axis (world)" if t else "Point on A (world)")
        for w, e, v in ((self.k, self.ke, ""), (self.c, self.ce, "/s")):
            n = e.currentText(); x = "" if n == "1" else "^" + n; u = "deg" if t else "mm"; w.setSuffix(f" N{'·m' if t else ''}/" + (f"({u}{v}){x}" if x and v else u + v + x))
        self.adjustSize()

    def _pick(self, vec):
        if self.request_pick:
            self.hide()
            def done(info, part):
                if info is not None:
                    (self.pa if vec is self.ax else vec).set(np.array(info.point) * 1e3); cb = self.a if vec is self.pa else self.b
                    if vec is self.ax: self.ax.set(info.axis)
                    if part: cb.setCurrentText(part)
                self.show(); self.raise_()
            self.request_pick(done)

    def _ok(self):
        r = self.result(); p = r.params
        if p["a"] == p["b"]: self.err.setText("Parts A and B must be different."); return
        if p["display"] and p["display"]["wire_d"] >= p["display"]["coil_d"]: self.err.setText("The wire must be thinner than the coil."); return
        if r.kind == "torsion" and not any(p["axis"]): self.err.setText("The axis has no direction."); return
        try: exponents(r, -p["free_angle"] if r.kind == "torsion" else (float(np.linalg.norm(np.subtract(p["point_b"], p["point_a"]))) - p["free_length"] if p["free_length"] is not None else 0.0))
        except ValueError as ex: self.err.setText(str(ex)); return
        self.accept()

    def result(self) -> ForceDef:
        u = self._u(); ke, ce = float(self.ke.currentText()), float(self.ce.currentText()); m = lambda v: (np.array(v.get()) * 1e-3).tolist()
        p = dict(a=self.a.currentText(), b=self.b.currentText(), k=self.k.value() * u**ke, c=self.c.value() * u**ce, k_exp=ke, c_exp=ce, display=(dict(coil_d=self.dd.value() * 1e-3, coils=self.dn.value(), wire_d=self.dw.value() * 1e-3) if self.own[0] else {}) if self.draw.isChecked() else None)
        if self._tors(): return ForceDef(self.name.text() or "Spring", "torsion", dict(p, point=m(self.pa), axis=self.ax.get(), free_angle=math.radians(self.th.value())))
        return ForceDef(self.name.text() or "Spring", "spring", dict(p, point_a=m(self.pa), point_b=m(self.pb), free_length=None if self.auto.isChecked() else self.l0.value() * 1e-3))


class ForceDialog(W.QDialog):
    def __init__(self, parent, part_names, force: ForceDef | None = None, next_name="Force1", results=()):
        super().__init__(parent); self.setWindowTitle("Applied force / torque"); self.setObjectName("ForceDialog")
        f = W.QFormLayout(self)
        self.name = W.QLineEdit(force.name if force else next_name)
        self.part = W.QComboBox(); self.part.addItems(part_names)
        self.torque = W.QCheckBox("Torque (moment) instead of force")
        self.point = Vec3(name="fpoint", suffix=" mm"); self.dir = Vec3((1, 0, 0), name="fdir")
        self.mag = _spin(val=10.0, suffix=" N or N·m"); self.mag.setObjectName("force_mag")
        self.frame = W.QComboBox(); self.frame.setObjectName("force_frame"); self.frame.addItems(["world", "this part"] + [f"part {n}" for n in part_names])
        self.re = W.QComboBox(); self.re.setObjectName("force_reaction"); self.re.addItems(["none (action only)", GROUND] + part_names); self.rp = Vec3(name="rpoint", suffix=" mm")
        for lab, w in (("Name", self.name), ("Part", self.part), ("", self.torque), ("Point of application (world)", self.point),
                       ("Direction", self.dir), ("Direction fixed to", self.frame), ("Reaction on", self.re), ("Point of reaction (world)", self.rp)):
            f.addRow(lab, w)
        self.rnote = W.QLabel("The force acts along the line between the two points. Positive pushes the parts apart."); self.rnote.setWordWrap(True); f.addRow(self.rnote)
        self.prof = W.QComboBox(); self.prof.setObjectName("force_profile"); self.prof.addItems(FORCE_PROFILES); f.addRow("Magnitude over time", self.prof); u = " N or N·m"
        self.v = {n: _spin(val=v, suffix=s) for n, v, s in (("initial", 0.0, u), ("final", 10.0, u), ("start", 0.0, " s"), ("end", 1.0, " s"),
                                                            ("amplitude", 10.0, u), ("freq_hz", 1.0, " Hz"), ("average", 0.0, u), ("phase", 0.0, " deg"))}
        lab = dict(initial="Initial value", final="Final value", start="Start time", end="End time", amplitude="Amplitude", freq_hz="Frequency", average="Average", phase="Phase")
        f.addRow("Magnitude", self.mag)
        for n, w in self.v.items(): w.setObjectName("force_" + n); f.addRow(lab[n], w)
        self.rows = ProfileRows(f, "force", "10*sin(2*pi*t)", results); self.rows.owner = self; self.form = f
        for ks, l, w in self.rows.rows: f.addRow(l, w)
        self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setObjectName("force_error"); self.err.setStyleSheet("color:#ff8a80"); f.addRow(self.err)
        self.rows.seg.changed.connect(self.err.clear)
        for c in (self.prof, self.rows.against, self.re, self.part): c.currentTextChanged.connect(self._refresh)
        self.torque.toggled.connect(self._refresh)
        for w in (*self.point.s, *self.rp.s, *self.dir.s): w.valueChanged.connect(lambda _: self.err.clear())
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)
        if force:
            p = force.params; self.part.setCurrentText(p["part"]); self.torque.setChecked(p.get("torque", False))
            self.point.set(np.array(p["point"]) * 1e3); self.dir.set(p["direction"]); fr = p.get("frame", "world"); self.frame.setCurrentText({"body": "this part", "part": f"part {p.get('frame_part')}"}.get(fr, fr))
            if p.get("reaction"): self.re.setCurrentText(p["reaction"]); self.rp.set(np.array(p.get("reaction_point", p["point"])) * 1e3)
            m = p["magnitude"]; m = m if isinstance(m, dict) else dict(kind="constant", value=m); k = m["kind"]; self.prof.setCurrentText(k)
            if k == "constant": self.mag.setValue(m["value"])
            elif k in ("step", "harmonic"):
                for n, w in self.v.items():
                    if n in m: w.setValue(math.degrees(m[n]) if n == "phase" else m[n])
            else: self.rows.set(k, m, 1.0)
        self._refresh()

    def _refresh(self):
        re = self.re.currentIndex() > 0; line = re and not self.torque.isChecked(); self.form.setRowVisible(self.rp, line); self.form.setRowVisible(self.rnote, line); self.form.setRowVisible(self.dir, not line); self.form.setRowVisible(self.frame, not line)
        self.err.clear(); k = self.prof.currentText(); self.form.setRowVisible(self.mag, k == "constant"); self.rows.show(k)
        for n, w in self.v.items(): self.form.setRowVisible(w, n in dict(step=("initial", "final", "start", "end"), harmonic=("amplitude", "freq_hz", "average", "phase")).get(k, ()))
        self.adjustSize()

    def profile_error(self, text): self.err.setText(text)
    def profile_get(self): m = self._magnitude(); return "force", m["kind"], {k: v for k, v in m.items() if k != "kind"}
    def profile_set(self, kind, p): self.prof.setCurrentText(kind); self.rows.set(kind, p, 1.0); self._refresh()

    def _magnitude(self):
        k = self.prof.currentText(); g = lambda *ns: {n: self.v[n].value() for n in ns}
        if k == "constant": return self.mag.value()
        if k == "step": return dict(kind=k, **g("initial", "final", "start", "end"))
        if k == "harmonic": return dict(kind=k, **g("amplitude", "freq_hz", "average"), phase=math.radians(self.v["phase"].value()))
        return dict(kind=k, **self.rows.get(k, 1.0))

    def _ok(self):
        try: force_function(self._magnitude()).value(0.0)
        except Exception as ex: self.err.setText(f"Force not usable: {ex}"); return
        p = self.result().params
        if p.get("reaction") == p["part"]: self.err.setText("The reaction must be on another part."); return
        if p.get("reaction") and not p["torque"]:
            if np.allclose(p["reaction_point"], p["point"], atol=1e-9): self.err.setText("The two points are the same, so the force has no direction."); return
        elif not any(p["direction"]): self.err.setText("The direction is zero."); return
        self.accept()

    def result(self) -> ForceDef:
        d = np.array(self.dir.get(), float); d = d / np.linalg.norm(d) if np.linalg.norm(d) else d
        fr = self.frame.currentText(); ex = {"frame": {"world": "world", "this part": "body"}.get(fr, "part")}
        if ex["frame"] == "part": ex["frame_part"] = fr[5:]
        if self.re.currentIndex() > 0: ex.update(reaction=self.re.currentText(), reaction_point=(np.array((self.point if self.torque.isChecked() else self.rp).get()) * 1e-3).tolist())
        return ForceDef(self.name.text() or "Force", "applied", dict(part=self.part.currentText(), point=(np.array(self.point.get()) * 1e-3).tolist(),
                        direction=d.tolist(), magnitude=self._magnitude(), torque=self.torque.isChecked(), **ex))


class ContactDialog(W.QDialog):
    """Solid-body contact between all ticked parts."""
    def __init__(self, parent, part_names, force: ForceDef | None = None, next_name="Contact1", request_pick=None):
        super().__init__(parent); self.setWindowTitle("Contact"); self.setObjectName("ContactDialog"); self.request_pick = request_pick
        f = W.QFormLayout(self)
        self.name = W.QLineEdit(force.name if force else next_name)
        box = W.QWidget(); bl = W.QVBoxLayout(box); bl.setContentsMargins(4, 4, 4, 4)
        self.checks = {}; self.err = W.QLabel()
        for n in part_names:
            c = W.QCheckBox(n); c.setObjectName(f"contact_part_{n}"); c.toggled.connect(lambda _: self.err.clear()); bl.addWidget(c); self.checks[n] = c
        sa = W.QScrollArea(); sa.setWidget(box); sa.setWidgetResizable(True); sa.setMinimumHeight(110)
        box2 = W.QWidget(); bl2 = W.QVBoxLayout(box2); bl2.setContentsMargins(4, 4, 4, 4); self.checks2 = {}
        for n in part_names: c = W.QCheckBox(n); c.setObjectName(f"contact_part2_{n}"); c.toggled.connect(lambda _: self.err.clear()); bl2.addWidget(c); self.checks2[n] = c
        self.sb = W.QScrollArea(); self.sb.setWidget(box2); self.sb.setWidgetResizable(True); self.sb.setMinimumHeight(110)
        self.two = W.QCheckBox("Only between two groups"); self.two.setObjectName("contact_two"); self.two.toggled.connect(lambda _: self._model())
        self.what = W.QComboBox(); self.what.setObjectName("contact_what"); self.what.addItems(["Solid parts", "Two curves in a plane"]); self.what.currentIndexChanged.connect(lambda _: self._model())
        self.cu = [CurvePick(f"Curve {k}", f"ccurve{k}", self, part_names, True) for k in (1, 2)]; self.sa = sa; [c.changed.connect(self.err.clear) for c in self.cu]
        self.model = W.QComboBox(); self.model.setObjectName("contact_model"); self.model.addItems(["Rigid (no penetration)", "Elastic (stiffness and damping)"])
        self.rest = _spin(0, 1, 0.0, 3); self.rest.setObjectName("contact_e"); self.vimp = _spin(0.01, 1e6, 10.0, 3, " mm/s")
        self.k = _spin(1e-6, 1e12, 3000.0, 3); self.e = _spin(1.0, 5.0, 1.5, 2)
        self.c = _spin(0, 1e9, 0.5, 4, " N·s/mm"); self.dmax = _spin(1e-5, 1e3, 0.01, 5, " mm")
        self.fric = W.QCheckBox("Friction"); self.fric.setChecked(True); self.fric.setObjectName("contact_friction"); self.mat = MaterialRow("contact", self._material)
        self.mus = _spin(0, 10, 0.3, 3); self.mud = _spin(0, 10, 0.25, 3)
        self.vs = _spin(1e-4, 1e6, 0.1, 4, " mm/s"); self.vd = _spin(2e-4, 1e6, 10.16, 4, " mm/s")
        for w, o in ((self.k, "k"), (self.e, "e"), (self.c, "c"), (self.mus, "mus"), (self.mud, "mud")): w.setObjectName(f"contact_{o}")
        for lab, w in (("Name", self.name), ("Contact of", self.what), ("", self.cu[0]), ("", self.cu[1]), ("Parts that can touch", sa), ("", self.two), ("Second group", self.sb), ("Contact model", self.model), ("Material pair", self.mat), ("Bounce (restitution, 0 to 1)", self.rest), ("Impact if faster than", self.vimp), ("Stiffness k (N/mm^e)", self.k), ("Exponent e", self.e),
                       ("Max damping", self.c), ("Penetration at max damping", self.dmax), ("", self.fric), ("Static coefficient", self.mus),
                       ("at slip speed", self.vs), ("Dynamic coefficient", self.mud), ("from slip speed", self.vd)): f.addRow(lab, w)
        for w in (self.mus, self.mud, self.vs, self.vd): self.fric.toggled.connect(w.setEnabled)
        self.form = f; self.model.currentIndexChanged.connect(self._model)
        self.note = note = W.QLabel("Impact force depends strongly on stiffness and damping. The stiffness and damping defaults are starting values, not material data. Friction defaults: dry steel, from the SolidWorks help."); note.setWordWrap(True); f.addRow(note)
        self.err.setObjectName("contact_error"); self.err.setStyleSheet("color:#ff8080"); f.addRow(self.err)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)
        self._model()
        for w in (self.mus, self.mud, self.rest, self.k, self.e, self.c, self.dmax): w.valueChanged.connect(lambda _: self.mat.own())
        if force: self._load(force); self.mat.fill(force.params.get("materials"))

    def _load(self, force):
        p = force.params
        self.two.setChecked(bool(p.get("group_a")))
        if p.get("curves"): self.what.setCurrentIndex(1); [c.set(q["pieces"], q["closed"], q["part"]) for c, q in zip(self.cu, p["curves"])]
        for ch, ns in ((self.checks, p.get("parts") or p.get("group_a") or []), (self.checks2, p.get("group_b") or [])):
            for n in ns:
                if n in ch: ch[n].setChecked(True)
        if p.get("model", "elastic") == "rigid":
            self.rest.setValue(p["e"]); self.vimp.setValue(p["v_impact"] * 1e3); self.mus.setValue(p["mu_s"]); self.mud.setValue(p["mu_d"])
            self.fric.setChecked(p["mu_s"] > 0 or p["mu_d"] > 0); return
        self.model.setCurrentIndex(1); e = p["exp"]
        self.k.setValue(p["k"] / 1e3 ** e); self.e.setValue(e); self.c.setValue(p["cmax"] * 1e-3); self.dmax.setValue(p["dmax"] * 1e3)
        self.fric.setChecked(p["mu_s"] > 0 or p["mu_d"] > 0)
        self.mus.setValue(p["mu_s"]); self.mud.setValue(p["mu_d"]); self.vs.setValue(p["v_s"] * 1e3); self.vd.setValue(p["v_d"] * 1e3)

    def _material(self, r):
        n = self.mat.box.currentIndex()
        if r["exp"] is not None: self.e.setValue(r["exp"])
        for k, w, u in (("mu_s", self.mus, 1), ("mu_d", self.mud, 1), ("e", self.rest, 1), ("cmax", self.c, 1e3), ("dmax", self.dmax, 1e-3), ("k", self.k, 1e3 ** self.e.value())):
            if r[k] is not None: w.setValue(r[k] / u)
        if r["mu_s"] is not None: self.fric.setChecked(True)
        self.mat.box.setCurrentIndex(n)

    def _model(self):
        rigid = self.model.currentIndex() == 0; self.err.clear(); cv = self.what.currentIndex() == 1; self.form.setRowVisible(self.sb, self.two.isChecked() and not cv); [self.form.setRowVisible(w, cv) for w in self.cu]; [self.form.setRowVisible(w, not cv) for w in (self.sa, self.two)]
        for w in (self.rest, self.vimp): self.form.setRowVisible(w, rigid)
        for w in (self.k, self.e, self.c, self.dmax, self.vs, self.vd): self.form.setRowVisible(w, not rigid)
        self.note.setText("Parts never overlap. An impact is reported as an impulse (N·s), because a rigid impact has no peak force. Friction defaults: dry steel, from the SolidWorks help." if rigid else
                          "Impact force depends strongly on stiffness and damping. Their defaults are starting values, not material data. Friction defaults: dry steel, from the SolidWorks help.")
        self.adjustSize()

    def _ok(self):
        p = self.result().params
        if self.what.currentIndex() == 1:
            if None in p["curves"]: self.err.setText("Choose two curves."); return
            if p["curves"][0]["part"] == p["curves"][1]["part"]: self.err.setText("The two curves must be on different parts."); return
            try: common_plane(*(np.concatenate(c["pieces"]) for c in p["curves"]), "curves")
            except ValueError as ex: self.err.setText(str(ex)); return
        elif self.two.isChecked():
            if not p["group_a"] or not p["group_b"] or len(set(p["group_a"] + p["group_b"])) < 2: self.err.setText("Tick at least one part in each group, two different parts in total."); return
        elif len(p["parts"]) < 2: self.err.setText("Tick at least two parts."); return
        if self.fric.isChecked() and self.mud.value() > self.mus.value(): self.err.setText("The dynamic coefficient must not be above the static one."); return
        if self.model.currentIndex() == 1 and self.vd.value() <= self.vs.value(): self.err.setText("The dynamic slip speed must be above the static one."); return
        self.accept()

    def result(self) -> ForceDef:
        e = self.e.value(); fr = self.fric.isChecked(); on = lambda ch: [n for n, c in ch.items() if c.isChecked()]
        who = dict(group_a=on(self.checks), group_b=on(self.checks2)) if self.two.isChecked() else dict(parts=on(self.checks))
        if self.what.currentIndex() == 1: who = dict(curves=[c.get() for c in self.cu])
        if self.mat.names(): who["materials"] = self.mat.names()
        if self.model.currentIndex() == 0:
            return ForceDef(self.name.text() or "Contact", "contact", dict(model="rigid", **who, e=self.rest.value(),
                            mu_s=self.mus.value() if fr else 0.0, mu_d=self.mud.value() if fr else 0.0, v_impact=self.vimp.value() * 1e-3))
        return ForceDef(self.name.text() or "Contact", "contact", dict(model="elastic", **who, k=self.k.value() * 1e3 ** e, exp=e, cmax=self.c.value() * 1e3,
            dmax=self.dmax.value() * 1e-3, mu_s=self.mus.value() if fr else 0.0, mu_d=self.mud.value() if fr else 0.0,
            v_s=self.vs.value() * 1e-3, v_d=self.vd.value() * 1e-3))


class GravityDialog(W.QDialog):
    def __init__(self, parent, force: ForceDef | None = None, request_pick=None):
        super().__init__(parent); self.setWindowTitle("Gravity"); self.setObjectName("GravityDialog")
        f = W.QFormLayout(self)
        self.dir = W.QComboBox(); self.dir.setObjectName("gravity_dir"); self.dir.addItems(["-Y", "-Z", "-X", "+X", "+Y", "+Z", "Other"]); self.vec = Vec3((0, -1, 0), name="gravity_vec")
        self.request_pick = request_pick; self.pick = W.QPushButton("Pick direction from a face…"); self.pick.setObjectName("gravity_pick"); self.pick.clicked.connect(self._pick)
        self.err = W.QLabel(); self.err.setObjectName("gravity_error"); self.err.setStyleSheet("color:#ff8a80")
        self.val = _spin(0, 1e6, 9.80665, 5, " m/s²"); self.val.setObjectName("gravity_val")
        f.addRow("Direction", self.dir); f.addRow("Points along", self.vec); f.addRow(self.pick); f.addRow("Value", self.val); f.addRow(self.err); self.form = f
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)
        if force:
            g = np.array(force.params["g"]); n = np.linalg.norm(g); self.val.setValue(n)
            if n > 0: self.vec.set(g / n); self.dir.setCurrentText("Other")
            for i, ax in enumerate("XYZ"):
                if n > 0 and abs(g[i]) > (1 - 1e-12) * n: self.dir.setCurrentText(("+" if g[i] > 0 else "-") + ax)
        self.dir.currentTextChanged.connect(self._refresh); self._refresh()

    def _refresh(self, *_):
        o = self.dir.currentText() == "Other"; self.err.clear(); self.form.setRowVisible(self.vec, o); self.form.setRowVisible(self.pick, o); self.adjustSize()

    def _pick(self):
        if self.request_pick:
            self.hide()
            def done(info, part):
                if info is not None: self.vec.set(info.axis)
                self.show(); self.raise_()
            self.request_pick(done)

    def _ok(self):
        if self.dir.currentText() == "Other" and not any(self.vec.get()): self.err.setText("The direction is zero."); return
        self.accept()

    def result(self) -> ForceDef:
        s = self.dir.currentText(); v = np.zeros(3)
        if s == "Other": v = np.array(self.vec.get(), float); v *= self.val.value() / np.linalg.norm(v)
        else: v["XYZ".index(s[1])] = (1 if s[0] == "+" else -1) * self.val.value()
        return ForceDef("Gravity", "gravity", {"g": v.tolist()})


class PartDialog(W.QDialog):
    def __init__(self, parent, part):
        super().__init__(parent); self.setWindowTitle(f"Part: {part.name}"); self.setObjectName("PartDialog")
        f = W.QFormLayout(self)
        self.dens = _spin(1, 1e6, part.density, 2, " kg/m³"); self.dens.setObjectName("part_density")
        self.fixed = W.QCheckBox("Fixed to ground"); self.fixed.setChecked(part.fixed); self.fixed.setObjectName("part_fixed")
        self.v0 = Vec3(np.array(part.initial_velocity) * 1e3, " mm/s", "v0"); self.w0 = Vec3(part.initial_angular_velocity, " rad/s", "w0")
        f.addRow("Density", self.dens); f.addRow(self.fixed); f.addRow("Initial velocity", self.v0); f.addRow("Initial angular velocity", self.w0)
        f.addRow(W.QLabel(f"Mass {part.mass:.5g} kg (from CAD volume x density)"))
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); f.addRow(bb)

    def apply(self, part):
        part.density, part.fixed = self.dens.value(), self.fixed.isChecked()
        part.initial_velocity = (np.array(self.v0.get()) * 1e-3).tolist(); part.initial_angular_velocity = self.w0.get()


class EventDialog(W.QDialog):
    """Task of an event-based study: when something happens, a motor, force or joint is switched (motion/events.py)."""
    TR = {"time": "At a time", "event": "Another event", "joint": "Joint reaches an angle or travel", "distance": "Distance between two points", "line": "Part crosses a line", "interference": "Two parts overlap"}
    WHEN = {"event": (("start", "starts"), ("end", "ends")), "joint": (("above", "rises to the value"), ("below", "falls to the value")), "distance": (("below", "gets as small as"), ("above", "gets as large as")),
            "line": (("on", "part enters the line"), ("off", "part leaves the line")), "interference": (("on", "overlap begins"), ("off", "overlap ends"))}
    AC = {"motor": "Motor", "force": "Force or torque", "joint": "Joint", "study": "Stop the study"}
    OP = {"motor": (("change", "change speed to"), ("accelerate", "accelerate to"), ("move", "move by"), ("stop", "stop and hold"), ("on", "on (its own motion)"), ("off", "off (joint moves freely)")),
          "force": (("on", "on"), ("off", "off"), ("change", "change to")), "joint": (("off", "off (release)"), ("on", "on (lock again)")), "study": ()}

    def __init__(self, parent, scene, e: EventDef | None = None, next_name="Event1"):
        super().__init__(parent); self.setWindowTitle("Event"); self.setObjectName("EventDialog"); self.sc = scene; parts = [p.name for p in scene.parts]
        f = self.form = W.QFormLayout(self); C = lambda items=(), n="": self._combo(items, n); self.old = e.name if e else None
        self.name = W.QLineEdit(e.name if e else next_name); self.tr = C(self.TR.values(), "event_trigger"); self.when = C(n="event_when")
        self.at = _spin(0, 1e6, 1.0, suffix=" s"); self.ev = C([x.name for x in scene.events if x.name != self.old], "event_event")
        self.joint = C([j.name for j in scene.joints if j.kind in MOTOR_JOINTS], "event_joint"); self.val = _spin(val=0.0); self.pa = C([GROUND] + parts, "event_part_a"); self.pta = Vec3(suffix=" mm", name="event_pta")
        self.pb = C(parts, "event_part_b"); self.ptb = Vec3(suffix=" mm", name="event_ptb"); self.dist = _spin(0, 1e9, 10.0, suffix=" mm")
        self.pt = Vec3(suffix=" mm", name="event_pt"); self.dir = Vec3((0, 0, 1), name="event_dir"); self.range = _spin(0, 1e9, 100.0, suffix=" mm"); self.depth = _spin(0, 1e6, 0.05, 4, " mm"); self.delay = _spin(0, 1e6, 0.0, suffix=" s")
        self.repeat = W.QCheckBox("Repeat every time the condition becomes true again")
        self.ac = C(self.AC.values(), "event_action"); self.tg = C(n="event_target"); self.op = C(n="event_op"); self.v = _spin(val=0.0); self.dur = _spin(0, 1e6, 0.1, suffix=" s"); self.shape = C(SHAPES, "event_profile"); self.shape.setCurrentText("Cubic")
        self.note = W.QLabel(); self.note.setWordWrap(True); self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setObjectName("event_error"); self.err.setStyleSheet("color:#ff8a80")
        head = lambda t: W.QLabel(f"<b>{t}</b>")
        self.descr = W.QLineEdit(e.note if e else ""); self.descr.setObjectName("event_note")
        self.rows = [("", "Name", self.name), ("", "Description", self.descr), ("", head("When"), None), ("", "Trigger", self.tr), ("time", "Time", self.at), ("event", "Event", self.ev), ("joint", "Joint", self.joint), ("distance", "Point 1 on", self.pa), ("distance", "at (start pose)", self.pta),
                     ("distance line interference", "Part", self.pb), ("distance", "Point 2 at (start pose)", self.ptb), ("line", "Line starts at", self.pt), ("line", "Direction", self.dir), ("line", "Length", self.range),
                     ("event joint distance line interference", "Condition", self.when), ("joint", "Value", self.val), ("distance", "Distance", self.dist), ("interference", "Ignore overlap thinner than", self.depth),
                     ("event joint distance line interference", "Delay", self.delay), ("event joint distance line interference", "", self.repeat), ("", head("Then"), None), ("", "Act on", self.ac)]
        for ks, lab, w in self.rows: f.addRow(lab) if w is None else f.addRow(lab, w)
        for lab, w in (("Which", self.tg), ("Action", self.op), ("Value", self.v), ("Duration", self.dur), ("Shape over time", self.shape)): f.addRow(lab, w)
        f.addRow(self.note); f.addRow(self.err)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)
        if e: self._load(e)
        else: self._trig(); self._act()
        self.tr.currentIndexChanged.connect(self._trig); self.ac.currentIndexChanged.connect(self._act)
        for c in (self.op, self.tg, self.joint): c.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _combo(self, items, name): c = W.QComboBox(); c.addItems(list(items)); c.setObjectName(name); return c
    def k(self): return list(self.TR)[self.tr.currentIndex()]
    def on(self): return list(self.AC)[self.ac.currentIndex()]
    def _key(self, c, table): return table[c.currentIndex()][0] if 0 <= c.currentIndex() < len(table) else None
    def _lin(self, n): return any(j.name == n and j.kind in LINEAR for j in self.sc.joints)

    def _trig(self): self.when.clear(); self.when.addItems([t for _, t in self.WHEN.get(self.k(), ())]); self._refresh()

    def _act(self):
        o = self.on(); self.op.blockSignals(True); self.op.clear(); self.op.addItems([t for _, t in self.OP[o]]); self.op.blockSignals(False); self.tg.blockSignals(True); self.tg.clear()
        self.tg.addItems(dict(motor=[j.name for j in self.sc.joints if j.motor], force=[x.name for x in self.sc.forces if x.kind == "applied"], joint=[j.name for j in self.sc.joints], study=[])[o]); self.tg.blockSignals(False); self._refresh()

    def _refresh(self):
        self.err.clear(); k, o, op = self.k(), self.on(), self._key(self.op, self.OP[self.on()])
        for ks, _, w in self.rows:
            if ks: self.form.setRowVisible(w, k in ks.split())
        self.form.setRowVisible(self.tg, o != "study"); self.form.setRowVisible(self.op, o != "study"); self.form.setRowVisible(self.v, op in ("change", "accelerate", "move"))
        for w in (self.dur, self.shape): self.form.setRowVisible(w, op in ("change", "accelerate", "move") or (o == "motor" and op == "stop"))
        self.val.setSuffix(" mm" if self._lin(self.joint.currentText()) else " deg"); lin = self._lin(self.tg.currentText())
        self.v.setSuffix(" N or N·m" if o == "force" else (" mm" if lin else " deg") if op == "move" else (" mm/s²" if lin else " deg/s²") if op == "accelerate" else (" mm/s" if lin else " rpm"))
        self.note.setText("A motor, force or joint whose first event in the list is 'on' is off until then." if op == "on" else
                          "The acceleration goes from its present value to this one within the duration and then stays, until another event changes the motor." if op == "accelerate" else
                          "A duration of 0 makes the speed jump, which needs an infinite force. That force is missing from the results." if o == "motor" and op in ("change", "stop", "move") else "")
        self.adjustSize()

    def _unit(self, o, op, tg): return 1.0 if o == "force" else 1e-3 if self._lin(tg) else math.pi / 180 if op in ("move", "accelerate") else 2 * math.pi / 60

    def _load(self, e):
        t, a = e.trigger, e.action; k = t["kind"]; self.tr.setCurrentIndex(list(self.TR).index(k)); self._trig(); w = [x for x, _ in self.WHEN.get(k, ())]
        if w: self.when.setCurrentIndex(w.index(t.get("when", {"event": "end"}.get(k, w[0]))))
        self.delay.setValue(t.get("delay", 0.0)); self.repeat.setChecked(e.repeat); mm = lambda x: np.array(x) * 1e3
        if k == "time": self.at.setValue(t["at"])
        elif k == "event": self.ev.setCurrentText(t["event"])
        elif k == "joint": self.joint.setCurrentText(t["joint"]); self.val.setValue(t["value"] * (1e3 if self._lin(t["joint"]) else 180 / math.pi))
        elif k == "distance": self.pa.setCurrentText(t["part_a"]); self.pb.setCurrentText(t["part_b"]); self.pta.set(mm(t["point_a"])); self.ptb.set(mm(t["point_b"])); self.dist.setValue(t["value"] * 1e3)
        elif k == "line": self.pb.setCurrentText(t["part"]); self.pt.set(mm(t["point"])); self.dir.set(t["direction"]); self.range.setValue(t["range"] * 1e3)
        else: self.pa.setCurrentText(t["part_a"]); self.pb.setCurrentText(t["part_b"]); self.depth.setValue(t.get("min_depth", 5e-5) * 1e3)
        o, op, tg = a["on"], a.get("op"), a.get("target"); self.ac.setCurrentIndex(list(self.AC).index(o)); self._act()
        if o != "study":
            self.tg.setCurrentText(tg); self.op.setCurrentIndex([x for x, _ in self.OP[o]].index(op)); self.v.setValue(a.get("value", 0.0) / self._unit(o, op, tg)); self.dur.setValue(a.get("duration", 0.0)); self.shape.setCurrentText(a.get("profile", "Cubic"))

    def _ok(self):
        n = self.name.text().strip(); k = self.k(); need = {"event": self.ev, "joint": self.joint}.get(k)
        if not n or n in [x.name for x in self.sc.events if x.name != self.old]: self.err.setText("The event needs a name of its own."); return
        if need is not None and not need.currentText(): self.err.setText("There is no other event yet." if k == "event" else "There is no joint with an angle or travel yet."); return
        if self.on() != "study" and not self.tg.currentText(): self.err.setText("There is no motor yet; add one to a joint first." if self.on() == "motor" else f"There is no {'applied force' if self.on() == 'force' else 'joint'} yet."); return
        if k in ("interference", "distance") and self.pa.currentText() == self.pb.currentText(): self.err.setText("Choose two different parts."); return
        if k == "interference" and self.pa.currentText() == GROUND: self.err.setText("The ground has no shape; choose a part."); return
        if k == "line" and not np.any(self.dir.get()): self.err.setText("The line needs a direction."); return
        self.accept()

    def result(self) -> EventDef:
        k = self.k(); m = lambda v: (np.array(v.get()) * 1e-3).tolist(); t = {"kind": k}
        if k == "time": t["at"] = self.at.value()
        else: t["when"] = self._key(self.when, self.WHEN[k]); t["delay"] = self.delay.value()
        if k == "event": t["event"] = self.ev.currentText()
        elif k == "joint": n = self.joint.currentText(); t.update(joint=n, value=self.val.value() * (1e-3 if self._lin(n) else math.pi / 180))
        elif k == "distance": t.update(part_a=self.pa.currentText(), point_a=m(self.pta), part_b=self.pb.currentText(), point_b=m(self.ptb), value=self.dist.value() * 1e-3)
        elif k == "line": t.update(part=self.pb.currentText(), point=m(self.pt), direction=list(map(float, self.dir.get())), range=self.range.value() * 1e-3)
        elif k == "interference": t.update(part_a=self.pa.currentText(), part_b=self.pb.currentText(), min_depth=self.depth.value() * 1e-3)
        o = self.on(); a = {"on": o}
        if o != "study":
            op = self._key(self.op, self.OP[o]); tg = self.tg.currentText(); a.update(target=tg, op=op)
            if op in ("change", "accelerate", "move"): a["value"] = self.v.value() * self._unit(o, op, tg)
            if op in ("change", "accelerate", "move") or (o == "motor" and op == "stop"): a.update(duration=self.dur.value(), profile=self.shape.currentText())
        return EventDef(self.name.text().strip(), t, a, self.repeat.isChecked() and k != "time", self.descr.text().strip())


class CollisionDialog(W.QDialog):
    """Find overlaps between chosen parts over the solved motion. Stays open beside the 3D view; choosing a line shows that moment."""
    show_hit = Signal(object)

    def __init__(self, parent, project):
        super().__init__(parent); self.setWindowTitle("Collision check over time"); self.setObjectName("CollisionDialog"); self.pr, self.hits, self.job = project, [], None
        v = W.QVBoxLayout(self); f = W.QFormLayout(); v.addLayout(f); n = len(project.result.t) - 1; box = W.QWidget(); bl = W.QVBoxLayout(box); self.checks = {}
        for p in project.scene.parts: c = W.QCheckBox(p.name); c.setObjectName("collide_" + p.name); bl.addWidget(c); self.checks[p.name] = c
        sa = W.QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(box); sa.setMinimumHeight(110)
        self.a = W.QSpinBox(); self.b = W.QSpinBox(); self.step = W.QSpinBox()
        for w, lo, x in ((self.a, 0, 0), (self.b, 0, n), (self.step, 1, 1)): w.setRange(lo, max(n, 1)); w.setValue(x)
        self.depth = _spin(0, 1e6, 0.05, 4, " mm"); self.only = W.QCheckBox("Stop at the first overlap")
        for lab, w in (("Parts to check", sa), ("First output step", self.a), ("Last output step", self.b), ("Check every … steps", self.step), ("Ignore overlap thinner than", self.depth), ("", self.only)): f.addRow(lab, w)
        t = W.QLabel("Checked at the output steps only. Curved faces are triangles within 0.02 mm, so a pin in a hole of the same size can seem to overlap by up to 0.04 mm."); t.setWordWrap(True); v.addWidget(t)
        h = W.QHBoxLayout(); v.addLayout(h); self.go = W.QPushButton("Find now"); self.halt = W.QPushButton("Stop"); self.halt.setEnabled(False); h.addWidget(self.go); h.addWidget(self.halt)
        self.table = W.QTableWidget(0, 5); self.table.setObjectName("collide_table"); self.table.setHorizontalHeaderLabels(["Time (s)", "Part", "Part", "Volume (mm³)", "Mean depth (mm)"]); self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers); self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch); self.table.setMinimumSize(560, 180); v.addWidget(self.table)
        self.msg = W.QLabel(); self.msg.setObjectName("collide_msg"); self.msg.setWordWrap(True); v.addWidget(self.msg)
        self.timer = QTimer(self); self.timer.timeout.connect(self._next); self.go.clicked.connect(self.start); self.halt.clicked.connect(self.stop); self.table.itemSelectionChanged.connect(self._sel)

    def start(self):
        names = [n for n, c in self.checks.items() if c.isChecked()]
        if len(names) < 2: self.msg.setText("Tick at least two parts."); return
        if self.b.value() < self.a.value(): self.msg.setText("The last step is before the first one."); return
        try: self.pr.prepare_collision(names); ch = Checker(self.pr.result, self.pr.scene, names, self.depth.value() * 1e-3)
        except Exception as ex: self.msg.setText(str(ex)); return
        self.hits = []; self.table.setRowCount(0); self.job = (ch, iter(range(self.a.value(), self.b.value() + 1, self.step.value()))); self.go.setEnabled(False); self.halt.setEnabled(True); self.timer.start(0)

    def _next(self):
        ch, it = self.job; k = next(it, None)
        if k is None: self._end("Finished"); return
        try: new = ch.frame(k)
        except Exception as ex: self._end(f"Failed: {ex}"); return
        for h in new:
            r = self.table.rowCount(); self.table.insertRow(r); self.hits.append(h)
            for c, x in enumerate((f"{h['t']:.4f}", h["a"], h["b"], f"{h['volume'] * 1e9:.4g}", f"{h['thickness'] * 1e3:.4g}")): self.table.setItem(r, c, W.QTableWidgetItem(x))
        self.msg.setText(f"Checking t = {self.pr.result.t[k]:.3f} s")
        if new and self.only.isChecked(): self._end("Stopped at the first overlap"); self.table.selectRow(0)

    def _end(self, text):
        self.timer.stop(); self.go.setEnabled(True); self.halt.setEnabled(False); n = len(self.hits)
        self.msg.setText(f"{text}: " + (f"{n} overlap{'s' if n > 1 else ''}, first at t = {self.hits[0]['t']:.4f} s." if n else "no overlap found."))

    def stop(self): self._end("Stopped")
    def _sel(self):
        r = {i.row() for i in self.table.selectedItems()}
        if r: self.show_hit.emit(self.hits[min(r)])
    def done(self, r): self.timer.stop(); self.show_hit.emit(None); super().done(r)


class LibraryDialog(W.QDialog):
    """Saved motors, springs, forces and contact laws; picks one for this study. choice: (name, element, joint name or None)."""
    def __init__(self, parent, scene):
        super().__init__(parent); self.setWindowTitle("Library"); self.setObjectName("LibraryDialog"); self.scene, self.choice = scene, None; f = W.QVBoxLayout(self)
        f.addWidget(W.QLabel("Right-click a motor, spring, force or contact in the model tree and choose 'Add to library…' to save it here."))
        self.list = W.QTreeWidget(); self.list.setObjectName("library_list"); self.list.setHeaderLabels(["Name", "Element"]); self.list.setRootIsDecorated(False); self.list.setMinimumSize(520, 220); f.addWidget(self.list)
        h = W.QHBoxLayout(); self.jl = W.QLabel("Put the motor on joint"); self.joint = W.QComboBox(); self.joint.setObjectName("library_joint"); h.addWidget(self.jl); h.addWidget(self.joint, 1); f.addLayout(h)
        self.err = W.QLabel(); self.err.setWordWrap(True); self.err.setObjectName("library_error"); self.err.setStyleSheet("color:#ff8a80"); f.addWidget(self.err)
        h = W.QHBoxLayout(); f.addLayout(h); self.use = W.QPushButton("Use in this study…"); self.use.setObjectName("library_use"); self.rm = W.QPushButton("Delete"); self.rm.setObjectName("library_delete"); c = W.QPushButton("Close")
        for b, g in ((self.use, self._use), (self.rm, self._delete), (c, self.reject)): b.setAutoDefault(False); b.clicked.connect(g); h.addWidget(b)
        self.list.itemSelectionChanged.connect(self._sel); self.list.itemDoubleClicked.connect(lambda *_: self._use()); self.fill()

    def fill(self):
        self.items, bad = library.load(); self.list.clear()
        for n, e in self.items.items(): W.QTreeWidgetItem(self.list, [n, library.label(e)])
        self.list.resizeColumnToContents(0); self.err.setText("Not usable: " + "; ".join(bad) if bad else ""); self._sel()

    def name(self): i = self.list.selectedItems(); return i[0].text(0) if i else None

    def _sel(self):
        n = self.name(); e = self.items.get(n); m = bool(e and e["type"] == "motor"); self.joint.clear(); self.asked = None; self.rm.setText("Delete"); [w.setVisible(m) for w in (self.jl, self.joint)]
        if m: self.joint.addItems([j.name for j in self.scene.joints if j.kind in MOTOR_JOINTS and (j.kind in LINEAR) == (e["moves"] == "slide")])
        self.use.setEnabled(bool(e) and (not m or self.joint.count() > 0)); self.rm.setEnabled(bool(e))
        if e: self.err.setText("This study has no joint that this motor can drive." if m and not self.joint.count() else "")

    def _use(self):
        if self.use.isEnabled(): n = self.name(); self.choice = (n, self.items[n], self.joint.currentText() or None); self.accept()

    def _delete(self):
        n = self.name()
        if self.asked != n: self.asked = n; self.rm.setText("Really delete?"); return          # second press deletes
        try: library.remove(n)
        except OSError as ex: self.err.setText(str(ex)); return
        self.fill()
