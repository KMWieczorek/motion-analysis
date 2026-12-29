"""Dialogs for joints, motors, springs, forces, gravity, part properties. Lengths in mm, angles in deg/rpm in the UI;
conversion to SI happens here."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtWidgets as W

from .scene import JointDef, MotorDef, ForceDef, GROUND, JOINT_KINDS


def _spin(lo=-1e9, hi=1e9, val=0.0, dec=6, suffix=""):
    s = W.QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setValue(val); s.setSuffix(suffix)
    s.setKeyboardTracking(False); return s


class Vec3(W.QWidget):
    def __init__(self, vals=(0, 0, 0), suffix="", name=""):
        super().__init__()
        lay = W.QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.s = [_spin(val=v, suffix=suffix) for v in vals]
        for k, w in zip("xyz", self.s):
            w.setObjectName(f"{name}_{k}"); lay.addWidget(w)

    def get(self): return [w.value() for w in self.s]
    def set(self, v):
        for w, x in zip(self.s, v): w.setValue(float(x))


class PickMixin:
    """Dialog that can hide itself while the user clicks a face in the 3D view."""
    pick_request = QtCore.Signal(object)       # callback(FaceInfo, part_name) installed by the main window


class JointDialog(W.QDialog):
    def __init__(self, parent, part_names, joint: JointDef | None = None, request_pick=None, next_name="Joint1"):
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
        f.addRow("Point (world)", self.point); f.addRow("Axis (world)", self.axis); f.addRow(pick)
        self.mbox = W.QGroupBox("Motor on this joint"); self.mbox.setCheckable(True); self.mbox.setChecked(False); self.mbox.setObjectName("motor_group")
        ml = W.QFormLayout(self.mbox)
        self.mkind = W.QComboBox(); self.mkind.setObjectName("motor_kind")
        self.mkind.addItems(["constant", "oscillating", "distance", "data", "expression"])
        ml.addRow("Motion", self.mkind)
        self.p_speed = _spin(val=60.0); self.p_speed.setObjectName("motor_speed")
        self.p_amp = _spin(val=30.0); self.p_freq = _spin(val=1.0); self.p_phase = _spin(); self.p_off = _spin()
        self.p_disp = _spin(val=90.0); self.p_t0 = _spin(val=0.0); self.p_dur = _spin(val=1.0)
        self.p_data = W.QPlainTextEdit("0, 0\n1, 90\n2, 0"); self.p_data.setMaximumHeight(70)
        self.p_data_method = W.QComboBox(); self.p_data_method.addItems(["akima", "cubic", "linear"])
        self.p_expr = W.QLineEdit("45*sin(2*pi*t)")
        self.unit_lbl = W.QLabel()
        ml.addRow(self.unit_lbl)
        self.rows = {
            "constant": [("Speed", self.p_speed)],
            "oscillating": [("Amplitude", self.p_amp), ("Frequency (Hz)", self.p_freq), ("Phase (deg)", self.p_phase), ("Offset", self.p_off)],
            "distance": [("Total displacement", self.p_disp), ("Start (s)", self.p_t0), ("Duration (s)", self.p_dur)],
            "data": [("Interpolation", self.p_data_method), ("t [s], value", self.p_data)],
            "expression": [("f(t) in rad or m", self.p_expr)],
        }
        self._mrows = []
        for k, lst in self.rows.items():
            for lab, w in lst:
                lw = W.QLabel(lab); ml.addRow(lw, w); self._mrows.append((k, lw, w))
        f.addRow(self.mbox)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.kind.currentTextChanged.connect(self._refresh); self.mkind.currentTextChanged.connect(self._refresh)
        if joint:
            self.kind.setCurrentText(joint.kind); self.a.setCurrentText(joint.a); self.b.setCurrentText(joint.b)
            self.point.set(np.array(joint.point) * 1e3); self.axis.set(joint.axis)
            if joint.motor: self._load_motor(joint)
        self._refresh()

    def _rot(self): return self.kind.currentText() == "revolute"

    def _refresh(self):
        can = self.kind.currentText() in ("revolute", "prismatic")
        self.mbox.setEnabled(can)
        if not can: self.mbox.setChecked(False)
        k = self.mkind.currentText()
        for kk, lw, w in self._mrows:
            lw.setVisible(kk == k); w.setVisible(kk == k)
        self.unit_lbl.setText("Speed in rpm, angles in degrees" if self._rot() else "Speed in mm/s, lengths in mm")
        self.p_speed.setSuffix(" rpm" if self._rot() else " mm/s")
        for w in (self.p_amp, self.p_disp, self.p_off): w.setSuffix(" deg" if self._rot() else " mm")

    def _pick(self):
        if self.request_pick:
            self.hide(); self.request_pick(self._picked)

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
        a = 180 / math.pi if joint.kind == "revolute" else 1e3
        if m.kind == "constant": self.p_speed.setValue(p["speed"] * (60 / (2 * math.pi) if joint.kind == "revolute" else 1e3))
        elif m.kind == "oscillating":
            self.p_amp.setValue(p["amplitude"] * a); self.p_freq.setValue(p["freq_hz"]); self.p_phase.setValue(math.degrees(p.get("phase", 0))); self.p_off.setValue(p.get("offset", 0) * a)
        elif m.kind == "distance": self.p_disp.setValue(p["displacement"] * a); self.p_t0.setValue(p["start"]); self.p_dur.setValue(p["duration"])
        elif m.kind == "data":
            self.p_data.setPlainText("\n".join(f"{t}, {y * a}" for t, y in zip(p["t"], p["y"]))); self.p_data_method.setCurrentText(p.get("method", "akima"))
        elif m.kind == "expression": self.p_expr.setText(p["text"])

    def result(self) -> JointDef:
        rot = self._rot(); a = math.pi / 180 if rot else 1e-3
        motor = None
        if self.mbox.isChecked() and self.mbox.isEnabled():
            k = self.mkind.currentText()
            if k == "constant": p = {"speed": self.p_speed.value() * (2 * math.pi / 60 if rot else 1e-3)}
            elif k == "oscillating": p = {"amplitude": self.p_amp.value() * a, "freq_hz": self.p_freq.value(), "phase": math.radians(self.p_phase.value()), "offset": self.p_off.value() * a}
            elif k == "distance": p = {"displacement": self.p_disp.value() * a, "start": self.p_t0.value(), "duration": self.p_dur.value()}
            elif k == "data":
                rows = [r.replace(";", ",").split(",") for r in self.p_data.toPlainText().strip().splitlines() if r.strip()]
                p = {"t": [float(r[0]) for r in rows], "y": [float(r[1]) * a for r in rows], "method": self.p_data_method.currentText()}
            else: p = {"text": self.p_expr.text()}
            motor = MotorDef(k, p)
        ax = np.array(self.axis.get(), float)
        return JointDef(self.name.text().strip() or "Joint", self.kind.currentText(), self.a.currentText(), self.b.currentText(),
                        (np.array(self.point.get()) * 1e-3).tolist(), (ax / np.linalg.norm(ax)).tolist() if np.linalg.norm(ax) else [0, 0, 1], motor)


class SpringDialog(W.QDialog):
    def __init__(self, parent, part_names, force: ForceDef | None = None, request_pick=None, next_name="Spring1"):
        super().__init__(parent); self.setWindowTitle("Spring / damper"); self.setObjectName("SpringDialog")
        self.request_pick = request_pick
        f = W.QFormLayout(self)
        self.name = W.QLineEdit(force.name if force else next_name)
        self.a = W.QComboBox(); self.a.addItems([GROUND] + part_names); self.b = W.QComboBox(); self.b.addItems([GROUND] + part_names)
        self.pa = Vec3(name="pa", suffix=" mm"); self.pb = Vec3(name="pb", suffix=" mm")
        self.k = _spin(0, 1e12, 100.0, 4, " N/mm"); self.c = _spin(0, 1e12, 0.0, 4, " N·s/mm")
        self.k.setObjectName("spring_k"); self.c.setObjectName("spring_c")
        self.l0 = _spin(0, 1e9, 0.0, 4, " mm"); self.auto = W.QCheckBox("Free length = current distance"); self.auto.setChecked(True)
        for lab, w in (("Name", self.name), ("Attach to part A", self.a), ("Point on A (world)", self.pa), ("Attach to part B", self.b),
                       ("Point on B (world)", self.pb), ("Spring constant", self.k), ("Damping constant", self.c), ("", self.auto), ("Free length", self.l0)):
            f.addRow(lab, w)
        for t, w in (("Pick point A on a face…", self.pa), ("Pick point B on a face…", self.pb)):
            b = W.QPushButton(t); b.clicked.connect(lambda _=False, w=w: self._pick(w)); f.addRow(b)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); f.addRow(bb)
        if force:
            p = force.params; self.a.setCurrentText(p["a"]); self.b.setCurrentText(p["b"]); self.pa.set(np.array(p["point_a"]) * 1e3); self.pb.set(np.array(p["point_b"]) * 1e3)
            self.k.setValue(p["k"] * 1e-3); self.c.setValue(p["c"] * 1e-3)
            self.auto.setChecked(p.get("free_length") is None)
            if p.get("free_length") is not None: self.l0.setValue(p["free_length"] * 1e3)

    def _pick(self, vec):
        if self.request_pick:
            self.hide()
            def done(info, part):
                if info is not None:
                    vec.set(np.array(info.point) * 1e3)
                    cb = self.a if vec is self.pa else self.b
                    if part: cb.setCurrentText(part)
                self.show(); self.raise_()
            self.request_pick(done)

    def result(self) -> ForceDef:
        return ForceDef(self.name.text() or "Spring", "spring", dict(
            a=self.a.currentText(), b=self.b.currentText(), point_a=(np.array(self.pa.get()) * 1e-3).tolist(),
            point_b=(np.array(self.pb.get()) * 1e-3).tolist(), k=self.k.value() * 1e3, c=self.c.value() * 1e3,
            free_length=None if self.auto.isChecked() else self.l0.value() * 1e-3))


class ForceDialog(W.QDialog):
    def __init__(self, parent, part_names, force: ForceDef | None = None, next_name="Force1"):
        super().__init__(parent); self.setWindowTitle("Applied force / torque"); self.setObjectName("ForceDialog")
        f = W.QFormLayout(self)
        self.name = W.QLineEdit(force.name if force else next_name)
        self.part = W.QComboBox(); self.part.addItems(part_names)
        self.torque = W.QCheckBox("Torque (moment) instead of force")
        self.point = Vec3(name="fpoint", suffix=" mm"); self.dir = Vec3((1, 0, 0), name="fdir")
        self.mag = _spin(val=10.0, suffix=" N or N·m"); self.mag.setObjectName("force_mag")
        self.frame = W.QComboBox(); self.frame.addItems(["world", "body"])
        for lab, w in (("Name", self.name), ("Part", self.part), ("", self.torque), ("Point of application (world)", self.point),
                       ("Direction", self.dir), ("Frame", self.frame), ("Magnitude (constant)", self.mag)):
            f.addRow(lab, w)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); f.addRow(bb)
        if force:
            p = force.params; self.part.setCurrentText(p["part"]); self.torque.setChecked(p.get("torque", False))
            self.point.set(np.array(p["point"]) * 1e3); self.dir.set(p["direction"]); self.mag.setValue(p["magnitude"]); self.frame.setCurrentText(p.get("frame", "world"))

    def result(self) -> ForceDef:
        d = np.array(self.dir.get(), float); d = d / np.linalg.norm(d) if np.linalg.norm(d) else d
        return ForceDef(self.name.text() or "Force", "applied", dict(part=self.part.currentText(), point=(np.array(self.point.get()) * 1e-3).tolist(),
                        direction=d.tolist(), magnitude=self.mag.value(), torque=self.torque.isChecked(), frame=self.frame.currentText()))


class GravityDialog(W.QDialog):
    def __init__(self, parent, force: ForceDef | None = None):
        super().__init__(parent); self.setWindowTitle("Gravity"); self.setObjectName("GravityDialog")
        f = W.QFormLayout(self)
        self.dir = W.QComboBox(); self.dir.setObjectName("gravity_dir"); self.dir.addItems(["-Y", "-Z", "-X", "+X", "+Y", "+Z"])
        self.val = _spin(0, 1e6, 9.80665, 5, " m/s²"); self.val.setObjectName("gravity_val")
        f.addRow("Direction", self.dir); f.addRow("Value", self.val)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); f.addRow(bb)
        if force:
            g = np.array(force.params["g"]); n = np.linalg.norm(g); self.val.setValue(n)
            for i, ax in enumerate("XYZ"):
                if abs(g[i]) > 0.99 * n: self.dir.setCurrentText(("+" if g[i] > 0 else "-") + ax)

    def result(self) -> ForceDef:
        s = self.dir.currentText(); v = np.zeros(3); v["XYZ".index(s[1])] = (1 if s[0] == "+" else -1) * self.val.value()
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
