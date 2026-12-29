"""Dialogs for joints, motors, springs, forces, gravity, part properties. Lengths in mm, angles in deg/rpm in the UI;
conversion to SI happens here."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtWidgets as W

from .scene import JointDef, MotorDef, ForceDef, CouplingDef, GROUND, JOINT_KINDS, MOTOR_JOINTS, COUPLING_KINDS, BUSHING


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


HELP = {"revolute": "Hinge: turns about the axis.", "prismatic": "Slides along the axis, no rotation.", "cylindrical": "Slides along and turns about the axis.",
        "spherical": "Ball joint.", "fixed": "No relative motion.", "universal": "Cardan joint between shaft A (axis) and shaft B (second axis).",
        "screw": "Turns about the axis and advances by the lead per turn.", "planar": "Two flat faces stay flush; axis = face normal.",
        "inplane": "Point of B stays in a plane of A; axis = plane normal.", "inline": "Point of B stays on a line of A.",
        "parallel": "Axis of B stays parallel to the axis of A.", "perpendicular": "Second axis (on B) stays at right angles to the axis (on A)."}


class BushingBox(W.QGroupBox):
    """Stiffness and damping of a flexible joint."""
    def __init__(self, title, vals=None, checkable=True):
        super().__init__(title); self.setCheckable(checkable); f = W.QFormLayout(self); d = math.degrees(1)
        self.kt = _spin(1e-3, 1e12, 0, 3, " N/mm"); self.ct = _spin(0, 1e12, 0, 4, " N·s/mm")
        self.kr = _spin(0, 1e12, 0, 4, " N·m/deg"); self.cr = _spin(0, 1e12, 0, 5, " N·m·s/deg")
        self.u = {"kt": (self.kt, 1e3), "ct": (self.ct, 1e3), "kr": (self.kr, d), "cr": (self.cr, d)}      # SI per display unit
        for k, lab in (("kt", "Stiffness"), ("ct", "Damping"), ("kr", "Rotational stiffness"), ("cr", "Rotational damping")):
            self.u[k][0].setObjectName(f"bush_{k}"); f.addRow(lab, self.u[k][0])
        self.set(vals or BUSHING)
        if checkable: self.setChecked(bool(vals))

    def set(self, v):
        for k, (w, s) in self.u.items(): w.setValue(v[k] / s)

    def get(self): return {k: w.value() * s for k, (w, s) in self.u.items()}


class BushingDialog(W.QDialog):
    def __init__(self, parent, vals):
        super().__init__(parent); self.setWindowTitle("Bushing stiffness"); self.setObjectName("BushingDialog")
        l = W.QVBoxLayout(self); self.box = BushingBox("Used for joints replaced by bushings", vals, False); l.addWidget(self.box)
        n = W.QLabel("How redundant joints share the load depends on these values. The defaults are starting values, not measured data."); n.setWordWrap(True); l.addWidget(n)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); l.addWidget(bb)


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
        self.axis2 = Vec3((0, 0, 1), name="axis2"); self.axis2_l = W.QLabel("Second axis (on B, world)"); f.addRow(self.axis2_l, self.axis2)
        self.lead = _spin(val=5.0, suffix=" mm/turn"); self.lead.setObjectName("joint_lead"); self.lead_l = W.QLabel("Lead (+ = right-hand)"); f.addRow(self.lead_l, self.lead)
        self.help = W.QLabel(); self.help.setWordWrap(True); f.insertRow(2, self.help)
        self.bush = BushingBox("Flexible joint (bushing)", joint.bushing if joint else None); self.bush.setObjectName("bushing_group")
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
        f.addRow(self.mbox); f.addRow(self.bush); self.bush.toggled.connect(self._refresh)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.kind.currentTextChanged.connect(self._refresh); self.mkind.currentTextChanged.connect(self._refresh)
        if joint:
            self.kind.setCurrentText(joint.kind); self.a.setCurrentText(joint.a); self.b.setCurrentText(joint.b)
            self.point.set(np.array(joint.point) * 1e3); self.axis.set(joint.axis)
            if joint.axis2: self.axis2.set(joint.axis2)
            if joint.kind == "screw": self.lead.setValue(joint.lead * 1e3)
            if joint.motor: self._load_motor(joint)
        self._refresh()

    def _rot(self): return self.kind.currentText() != "prismatic"

    def _refresh(self):
        kd = self.kind.currentText(); can = kd in MOTOR_JOINTS; self.help.setText(HELP[kd])
        for w in (self.axis2, self.axis2_l): w.setVisible(kd in ("universal", "perpendicular"))
        for w in (self.lead, self.lead_l): w.setVisible(kd == "screw")
        for w in self.bush.findChildren(W.QWidget): w.setVisible(self.bush.isChecked())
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
        a = 180 / math.pi if joint.kind != "prismatic" else 1e3
        if m.kind == "constant": self.p_speed.setValue(p["speed"] * (60 / (2 * math.pi) if joint.kind != "prismatic" else 1e3))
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
                        (np.array(self.point.get()) * 1e-3).tolist(), (ax / np.linalg.norm(ax)).tolist() if np.linalg.norm(ax) else [0, 0, 1], motor,
                        self.axis2.get() if self.kind.currentText() in ("universal", "perpendicular") else None,
                        self.lead.value() * 1e-3 if self.kind.currentText() == "screw" else 0.0, self.bush.get() if self.bush.isChecked() else None)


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


class ContactDialog(W.QDialog):
    """Solid-body contact between all ticked parts."""
    def __init__(self, parent, part_names, force: ForceDef | None = None, next_name="Contact1"):
        super().__init__(parent); self.setWindowTitle("Contact"); self.setObjectName("ContactDialog")
        f = W.QFormLayout(self)
        self.name = W.QLineEdit(force.name if force else next_name)
        box = W.QWidget(); bl = W.QVBoxLayout(box); bl.setContentsMargins(4, 4, 4, 4)
        self.checks = {}; self.err = W.QLabel()
        for n in part_names:
            c = W.QCheckBox(n); c.setObjectName(f"contact_part_{n}"); c.toggled.connect(lambda _: self.err.clear()); bl.addWidget(c); self.checks[n] = c
        sa = W.QScrollArea(); sa.setWidget(box); sa.setWidgetResizable(True); sa.setMinimumHeight(110)
        self.model = W.QComboBox(); self.model.setObjectName("contact_model"); self.model.addItems(["Rigid (no penetration)", "Elastic (stiffness and damping)"])
        self.rest = _spin(0, 1, 0.0, 3); self.rest.setObjectName("contact_e"); self.vimp = _spin(0.01, 1e6, 10.0, 3, " mm/s")
        self.k = _spin(1e-6, 1e12, 3000.0, 3); self.e = _spin(1.0, 5.0, 1.5, 2)
        self.c = _spin(0, 1e9, 0.5, 4, " N·s/mm"); self.dmax = _spin(1e-5, 1e3, 0.01, 5, " mm")
        self.fric = W.QCheckBox("Friction"); self.fric.setChecked(True); self.fric.setObjectName("contact_friction")
        self.mus = _spin(0, 10, 0.3, 3); self.mud = _spin(0, 10, 0.25, 3)
        self.vs = _spin(1e-4, 1e6, 0.1, 4, " mm/s"); self.vd = _spin(2e-4, 1e6, 10.16, 4, " mm/s")
        for w, o in ((self.k, "k"), (self.e, "e"), (self.c, "c"), (self.mus, "mus"), (self.mud, "mud")): w.setObjectName(f"contact_{o}")
        for lab, w in (("Name", self.name), ("Parts that can touch", sa), ("Contact model", self.model), ("Bounce (restitution, 0 to 1)", self.rest), ("Impact if faster than", self.vimp), ("Stiffness k (N/mm^e)", self.k), ("Exponent e", self.e),
                       ("Max damping", self.c), ("Penetration at max damping", self.dmax), ("", self.fric), ("Static coefficient", self.mus),
                       ("at slip speed", self.vs), ("Dynamic coefficient", self.mud), ("from slip speed", self.vd)): f.addRow(lab, w)
        for w in (self.mus, self.mud, self.vs, self.vd): self.fric.toggled.connect(w.setEnabled)
        self.form = f; self.model.currentIndexChanged.connect(self._model)
        self.note = note = W.QLabel("Impact force depends strongly on stiffness and damping. The stiffness and damping defaults are starting values, not material data. Friction defaults: dry steel, from the SolidWorks help."); note.setWordWrap(True); f.addRow(note)
        self.err.setObjectName("contact_error"); self.err.setStyleSheet("color:#ff8080"); f.addRow(self.err)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); bb.accepted.connect(self._ok); bb.rejected.connect(self.reject); f.addRow(bb)
        self._model()
        if force:
            p = force.params
            for n in p["parts"]:
                if n in self.checks: self.checks[n].setChecked(True)
            if p.get("model", "elastic") == "rigid":
                self.rest.setValue(p["e"]); self.vimp.setValue(p["v_impact"] * 1e3); self.mus.setValue(p["mu_s"]); self.mud.setValue(p["mu_d"])
                self.fric.setChecked(p["mu_s"] > 0 or p["mu_d"] > 0); return
            self.model.setCurrentIndex(1); e = p["exp"]
            self.k.setValue(p["k"] / 1e3 ** e); self.e.setValue(e); self.c.setValue(p["cmax"] * 1e-3); self.dmax.setValue(p["dmax"] * 1e3)
            self.fric.setChecked(p["mu_s"] > 0 or p["mu_d"] > 0)
            self.mus.setValue(p["mu_s"]); self.mud.setValue(p["mu_d"]); self.vs.setValue(p["v_s"] * 1e3); self.vd.setValue(p["v_d"] * 1e3)

    def _model(self):
        rigid = self.model.currentIndex() == 0
        for w in (self.rest, self.vimp): self.form.setRowVisible(w, rigid)
        for w in (self.k, self.e, self.c, self.dmax, self.vs, self.vd): self.form.setRowVisible(w, not rigid)
        self.note.setText("Parts never overlap. An impact is reported as an impulse (N·s), because a rigid impact has no peak force. Friction defaults: dry steel, from the SolidWorks help." if rigid else
                          "Impact force depends strongly on stiffness and damping. Their defaults are starting values, not material data. Friction defaults: dry steel, from the SolidWorks help.")
        self.adjustSize()

    def _ok(self):
        if sum(c.isChecked() for c in self.checks.values()) < 2: self.err.setText("Tick at least two parts."); return
        if self.fric.isChecked() and self.mud.value() > self.mus.value(): self.err.setText("The dynamic coefficient must not be above the static one."); return
        if self.model.currentIndex() == 1 and self.vd.value() <= self.vs.value(): self.err.setText("The dynamic slip speed must be above the static one."); return
        self.accept()

    def result(self) -> ForceDef:
        e = self.e.value(); fr = self.fric.isChecked()
        if self.model.currentIndex() == 0:
            return ForceDef(self.name.text() or "Contact", "contact", dict(model="rigid", parts=[n for n, c in self.checks.items() if c.isChecked()], e=self.rest.value(),
                            mu_s=self.mus.value() if fr else 0.0, mu_d=self.mud.value() if fr else 0.0, v_impact=self.vimp.value() * 1e-3))
        return ForceDef(self.name.text() or "Contact", "contact", dict(model="elastic",
            parts=[n for n, c in self.checks.items() if c.isChecked()], k=self.k.value() * 1e3 ** e, exp=e, cmax=self.c.value() * 1e3,
            dmax=self.dmax.value() * 1e-3, mu_s=self.mus.value() if fr else 0.0, mu_d=self.mud.value() if fr else 0.0,
            v_s=self.vs.value() * 1e-3, v_d=self.vd.value() * 1e-3))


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
