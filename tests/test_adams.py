"""Export to Adams. Adams is not available here, so a separate small reader of the file (this test) checks it against the solved motion:
the solution must satisfy every joint, motor and coupling written in the file, and the forces written in the file must equal those of the solver.
This proves that the file says the same as the study under the meaning of the statements in docs/ADAMS.md; it does not prove that Adams accepts it."""
import math, re
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from motion.adams import angles, export_adams
from motion.core import quat_to_mat
from motion.engine import NativeEngine
from motion.scene import CouplingDef, ForceDef, GROUND, JointDef, MotorDef, PartDef, Scene
import test_balance as B

ROWS = dict(REVOLUTE=5, TRANSLATIONAL=5, CYLINDRICAL=4, SPHERICAL=3, FIXED=6, PLANAR=3, UNIVERSAL=4, SCREW=1, INPLANE=1, INLINE=2, PARALLEL_AXES=2, PERPENDICULAR=1)


def read(path):
    """Statements as (type, id, {argument: text}, set of words). A comma in column one continues the statement and separates the arguments; inside
    open brackets it only continues, because the comma of the function stands at the end of the line before."""
    text = open(path, encoding="ascii").read().split("\n"); assert text[-2] == "END" and max(map(len, text[1:])) <= 80; st = []
    for l in text[1:-2]:
        if l.startswith("!"): continue
        if not l.startswith(","): st.append(l + "\x00"); continue
        s = st[-1]; last = s.split("\x00")[-1]; deep = last.count("(") - last.count(")") > 0
        if deep: st[-1] += l[1:]
        else: assert not s.endswith(","), s; st[-1] += ("\x00" if s.endswith("\\") or re.match(r", ([A-Z_]+ = |[A-Z_]+$)", l) or s.endswith("\x00") else "," if re.match(r", -?[\d.]", l) and "FUNCTION" not in last else " ") + l[1:].strip()
    assert not re.search(r"E[-+]?\d+D", "".join(st))                  # an exponent and the D for degrees together could be misread
    out = []
    for s in st:
        head, _, rest = s.partition("/"); n, *rows = rest.split("\x00"); a, words = {}, set()
        for p in filter(None, (r.strip().rstrip("\\") for r in rows)):
            k, eq, v = p.partition(" = ")
            if eq: a[k] = v
            else: words.add(p)
        out.append((head, int(n) if n else 0, a, words))
    return out


def bistop(x, v, lo, hi, k, e, c, d):
    """As defined in the help of MotionSolve."""
    def step(x, x0, h0, x1, h1): s = min(max((x - x0) / (x1 - x0), 0), 1); return h0 + (h1 - h0) * s * s * (3 - 2 * s)
    return max(k * (lo - x)**e - step(x, lo - d, c, lo, 0) * v, 0) if x < lo else min(-k * (x - hi)**e - step(x, hi, 0, hi + d, c) * v, 0) if x > hi else 0.0


class File:
    def __init__(self, path, res):
        self.st, self.res = read(path), res; self.M = {n: a for k, n, a, _ in self.st if k == "MARKER"}; self.word = {n: w for k, n, _, w in self.st if k == "MARKER"}; self.part = {}
        names = [re.sub(r"\W", "_", p.name) for p in res.solved.parts]; self.G = {n: a for k, n, a, _ in self.st if k == "PART"}; self.S = {n: CubicSpline(*(np.array(a[q].split(","), float) for q in "XY")) for k, n, a, _ in self.st if k == "SPLINE"}
        for n, a in self.G.items():                            # which part: by the centre of mass and the mass
            if n > 1: c = np.array(self.M[int(a["CM"])]["QP"].split(","), float); self.part[n] = next(p for p in res.solved.parts if not p.fixed and np.allclose(p.com, c, atol=1e-12) and math.isclose(p.mass, float(a["MASS"]), rel_tol=1e-12))
        assert len(names) == len(set(names))

    def local(self, m):
        a = self.M[m]; x, y, z = (math.radians(float(v.strip().rstrip("D"))) for v in a["REULER"].split(",")); r = lambda t, k: quat_to_mat(np.r_[math.cos(t / 2), np.eye(3)[k] * math.sin(t / 2)]); return np.array(a["QP"].split(","), float), r(x, 2) @ r(y, 0) @ r(z, 2)

    def at(self, m, k):
        """place, axes, speed, turning speed of a marker at output step k."""
        p, R = self.local(m); n = int(self.M[m]["PART"])
        if n == 1: return p, R, np.zeros(3), np.zeros(3)
        i = self.res.body(self.part[n].name); A = quat_to_mat(self.res.q[k, i]); d = A @ (p - self.part[n].com); w = self.res.w[k, i]; return self.res.r[k, i] + d, A @ R, self.res.v[k, i] + np.cross(w, d), w

    def az(self, i, j, k):
        """Turning of I against J about Z of J, full turns counted."""
        a = []
        for q in range(k + 1): R = self.at(j, q)[1].T @ self.at(i, q)[1]; a.append(math.atan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1]))
        return np.unwrap(a)[-1]

    def load(self, i, j, k):
        """Force and torque of the joint alone on marker i, world axes; the friction is a force of its own in the file."""
        r = self.res; p = self.local(i)[0]; part = lambda m: self.part[int(self.M[m]["PART"])].name if int(self.M[m]["PART"]) > 1 else None; free = {q.name for q in self.part.values()}
        n = next(q.name for q in r.solved.joints if np.allclose(q.point, p, atol=1e-12) and part(i) == (q.b if q.b in free else None) and part(j) == (q.a if q.a in free else None)); a = r.joint_names.index(n)
        return r.joint_force[k, a] - r.friction_force.get(n, np.zeros((k + 1, 3)))[k], r.joint_moment[k, a] - r.friction_moment.get(n, np.zeros((k + 1, 3)))[k]

    def value(self, text, k):
        ax = {}
        for c, x in enumerate("XYZ"):
            ax["F" + x] = lambda i, j, m, c=c: float(self.load(i, j, k)[0] @ self.at(m, k)[1][:, c]); ax["T" + x] = lambda i, j, m, c=c: float(self.load(i, j, k)[1] @ self.at(m, k)[1][:, c]); ax["W" + x] = lambda i, j, m, c=c: float((self.at(i, k)[3] - self.at(j, k)[3]) @ self.at(m, k)[1][:, c])
            def vel(i, j, m, l, c=c): a, b = self.at(i, k), self.at(j, k); return float((a[2] - b[2] - np.cross(self.at(l, k)[3], a[0] - b[0])) @ self.at(m, k)[1][:, c])
            ax["V" + x] = vel
        ax.update(SQRT=math.sqrt, FM=lambda i, j: float(np.linalg.norm(self.load(i, j, k)[0])), TM=lambda i, j: float(np.linalg.norm(self.load(i, j, k)[1])), DZ=lambda i, j, m: float((self.at(i, k)[0] - self.at(j, k)[0]) @ self.at(m, k)[1][:, 2]), BISTOP=bistop)
        P = lambda i, j: (self.at(i, k), self.at(j, k)); dm = lambda i, j: float(np.linalg.norm(np.subtract(*(x[0] for x in P(i, j)))))
        def vr(i, j): a, b = P(i, j); return float((a[2] - b[2]) @ (a[0] - b[0]) / dm(i, j))
        def step(x, x0, h0, x1, h1): s = min(max((x - x0) / (x1 - x0), 0), 1); return h0 + (h1 - h0) * s * s * (3 - 2 * s)
        return float(eval(text, {"__builtins__": {}}, dict(TIME=self.res.t[k], SIN=math.sin, ABS=abs, MIN=min, MAX=max, SIGN=lambda a, b: math.copysign(abs(a), b), STEP=step, CUBSPL=lambda x, z, n: float(self.S[n](x)), DM=dm, VR=vr, **ax, AZ=lambda i, j: self.az(i, j, k))))


def check(sc, tmp_path, T=.2, tol=1e-6, tamper=None):
    out = export_adams(str(tmp_path / "m.adm"), sc)
    if tamper: x = open(tmp_path / "m.adm").read(); y = re.sub(*tamper, x, count=1); assert x != y; open(tmp_path / "m.adm", "w").write(y)
    eng = NativeEngine(); r = eng.run(sc, T, .01); s = r.solved; X = File(tmp_path / "m.adm", r); K = (0, 7, len(r.t) - 1); rows = 0; J = {}; W = {k: {p.name: np.zeros(6) for p in s.parts} for k in K}
    U = next(a for k, _, a, _ in X.st if k == "UNITS"); assert U == dict(FORCE="NEWTON", MASS="KILOGRAM", LENGTH="METER", TIME="SECOND")
    for n, p in X.part.items():                                        # inertia, initial speeds
        a = X.G[n]; R = X.local(int(a["CM"]))[1]; assert int(X.M[int(a["CM"])]["PART"]) == n and np.allclose(R @ np.diag(np.array(a["IP"].split(","), float)) @ R.T, p.inertia, atol=1e-12)
        for q, v in (("V", p.initial_velocity), ("W", p.initial_angular_velocity)): assert np.allclose([float(a.get(q + c, 0)) for c in "XYZ"], v) and (not any(v) or np.allclose(X.local(int(a[q + "M"]))[1], np.eye(3)))
    assert len(X.part) == sum(not p.fixed for p in s.parts)
    def push(k, n, p, f, t):
        if n > 1: q = X.part[n]; W[k][q.name] += np.r_[f, t + np.cross(p - r.r[k, r.body(q.name)], f)]
    for kind, n, a, w in X.st:
        I, J_ = (int(a[q]) if q in a else 0 for q in "IJ"); near = lambda x: np.abs(x).max() < tol
        if kind in ("JOINT", "JPRIM"):
            t = next(iter(w)); rows += ROWS[t]; J[n] = (t, I, J_) if kind == "JOINT" else J.get(n)
            for k in K:
                (p, A, *_), (q, C, *_) = X.at(I, k), X.at(J_, k); d = C.T @ (p - q); R = C.T @ A
                if t in ("REVOLUTE", "SPHERICAL", "FIXED", "UNIVERSAL"): assert near(d)
                if t in ("CYLINDRICAL", "TRANSLATIONAL", "INLINE"): assert near(d[:2])
                if t in ("PLANAR", "INPLANE"): assert near(d[2])
                if t in ("REVOLUTE", "CYLINDRICAL", "TRANSLATIONAL", "PLANAR", "PARALLEL_AXES", "FIXED"): assert near(R[:2, 2]) and R[2, 2] > 0
                if t in ("TRANSLATIONAL", "FIXED"): assert near(R - np.eye(3))
                if t in ("UNIVERSAL", "PERPENDICULAR"): assert near(R[2, 2])
                if t == "SCREW": assert near(d[2] - float(a["PITCH"]) * X.az(I, J_, k) / (2 * math.pi))
        elif kind == "MOTION":
            rows += 1; t, i, j = J[int(a["JOINT"])]
            for k in K: m = X.az(i, j, k) if "ROTATION" in w else X.at(j, k)[1][:, 2] @ (X.at(i, k)[0] - X.at(j, k)[0]); assert abs(m - X.value(a["FUNCTION"], k)) < tol
        elif kind in ("COUPLER", "GEAR"):
            rows += 1; js = [J[int(x)] for x in a["JOINTS"].split(",")]; rot = [t != "TRANSLATIONAL" for t, *_ in js]
            for k in K:
                if kind == "COUPLER":
                    assert a["TYPE"] == ":".join("R" if x else "T" for x in rot); m = [X.az(i, j, k) if x else X.at(j, k)[1][:, 2] @ (X.at(i, k)[0] - X.at(j, k)[0]) for x, (_, i, j) in zip(rot, js)]; assert abs(np.dot(m, np.array(a["SCALES"].split(","), float))) < tol
                else:                                                  # both parts have the same speed at CV along its Z, seen from the carrier
                    p, C, v0, w0 = X.at(int(a["CV"]), k); v = [(X.at(i, k)[2] + np.cross(X.at(i, k)[3], p - X.at(i, k)[0]) - v0) @ C[:, 2] for _, i, _ in js]; assert abs(v[0] - v[1]) < tol and (k == 0 or abs(v[0]) > 1e-4)
                    assert all(int(X.M[j]["PART"]) == int(X.M[int(a["CV"])]["PART"]) for _, _, j in js)
        elif kind == "SFORCE":
            for k in K:
                f = X.value(a["FUNCTION"], k); (p, *_), (q, C, *_) = X.at(I, k), X.at(J_, k); u = C[:, 2] if "ROTATION" in w else (p - q) / np.linalg.norm(p - q); F, T_ = (0 * u, f * u) if "ROTATION" in w else (f * u, 0 * u)
                push(k, int(X.M[I]["PART"]), p, F, T_); push(k, int(X.M[J_]["PART"]), q, -F, -T_)
        elif kind == "GFORCE":
            assert "FLOATING" in X.word[int(a["JFLOAT"])]
            if any("BISTOP" in v for v in a.values()): continue             # a rigid stop in this study, a spring in the file: see test_stop_bounces_as_in_the_study
            for k in K: C = X.at(int(a["RM"]), k)[1]; v = [X.value(a[q], k) for q in ("FX", "FY", "FZ", "TX", "TY", "TZ")]; p = X.at(I, k)[0]; F, T_ = C @ v[:3], C @ v[3:]; push(k, int(X.M[I]["PART"]), p, F, T_); push(k, int(X.M[int(a["JFLOAT"])]["PART"]), p, -F, -T_)
        elif kind == "ACCGRAV": assert np.allclose([float(a[q + "GRAV"]) for q in "IJK"], r.gravity)
        else: assert kind in ("UNITS", "PART", "MARKER", "SPLINE", "OUTPUT", "RESULTS", "BUSHING"), kind
    names = {f.name for f in s.forces if not any(f"force '{f.name}' LEFT OUT" in x for x in out)}
    for k in K:
        for p in s.parts:
            if p.fixed: continue
            want = np.zeros(6)
            for l in r.loads:
                if l["part"] == p.name and l["source"] in names: f = l["force"][k]; want += np.r_[f, l["moment"][k] + np.cross(l["point"][k] - r.r[k, r.body(p.name)], f)]
            for j in s.joints:
                if j.name in r.friction_force and p.name in (j.a, j.b):
                    b = next(q for q in s.parts if q.name == j.b) if j.b != GROUND else None; P = np.array(j.point) if b is None else r.r[k, r.body(b.name)] + quat_to_mat(r.q[k, r.body(b.name)]) @ (np.array(j.point) - b.com); f = r.friction_force[j.name][k]
                    want += (1 if p.name == j.b else -1) * np.r_[f, r.friction_moment[j.name][k] + np.cross(P - r.r[k, r.body(p.name)], f)]
            assert np.allclose(W[k][p.name], want, atol=1e-5 * (1 + np.abs(want).max())), (p.name, k, W[k][p.name], want)
    M = NativeEngine().build_model(sc); M._layout()
    if not any(k == "BUSHING" for k, *_ in X.st): assert rows == M.m, (rows, M.m)
    acf = open(tmp_path / "m.acf").read().split("\n"); assert acf[:2] == ["m", "m"] and ("SIMULATE/KINEMATICS" in " ".join(acf)) == (r.dof == 0); return out, X


GOOD = [n for n in B.CASES if not re.search(r"follows|contact|group|event|servo|path|curve|cam|angle|distance|bushing|flex", n)]
@pytest.mark.parametrize("name", GOOD)
def test_file_agrees_with_the_solved_motion(name, tmp_path):
    sc = B.CASES[name](); out, _ = check(sc, tmp_path); assert not [x for x in out if "LEFT OUT" in x and "expression uses results" not in x], out


def test_everything_that_is_left_out_is_named(tmp_path):
    for n in B.CASES:
        sc = B.CASES[n](); out = export_adams(str(tmp_path / "x.adm"), sc); text = open(tmp_path / "x.adm").read(); flat = re.sub(r"\n!\s+", " ", text); assert all(" ".join(x.encode("ascii", "replace").decode().split()) in flat for x in out)
        want = [j.name for j in sc.joints if j.kind in ("path", "curve", "angle", "distance") or j.limits] + [f.name for f in sc.forces if f.kind == "contact"] + [e.name for e in sc.events] + [c.name for c in sc.couplings if c.kind == "cam"]
        if not sc.groups: assert all(any(w in x for x in out) for w in want), (n, want, out)


@pytest.mark.parametrize("kind", ["revolute", "cylindrical", "prismatic", "spherical", "planar", "universal"])
def test_friction_of_every_joint_type(kind, tmp_path):
    sc = B.one(kind, friction=dict(mu=.15, radius=.012, length=.05, width=.03, thrust_radius=.02), **(dict(ax=(1, 0, 0), axis2=[1, .3, 0]) if kind == "universal" else {})); sc.parts[-1].initial_angular_velocity = [1.0, .5, 2.0]; out, X = check(sc, tmp_path); assert not [x for x in out if "friction" in x]
    assert sum(k == "GFORCE" for k, *_ in X.st) >= 1 + (kind == "universal"); assert np.abs(X.res.friction_moment["j2"]).max() + np.abs(X.res.friction_force["j2"]).max() > 1e-3


@pytest.mark.parametrize("e", [0.0, .4, .9])
def test_stop_bounces_as_in_the_study(e, tmp_path):
    """The spring in the file, solved here for the pendulum alone, gives back the speed that the study asks for."""
    sc = B.arm(); sc.parts = sc.parts[:]; sc.joints = sc.joints[:1]; a = next(p for p in sc.parts if p.name == sc.joints[0].b); sc.parts = [p for p in sc.parts if p.fixed or p is a]; sc.forces = [f for f in sc.forces if f.kind == "gravity"]; sc.couplings = []; j = sc.joints[0]; j.motor = None; j.limits = {"turn": [-.1, .15], "e": e}
    export_adams(str(tmp_path / "s.adm"), sc); t = next(v for k, _, x, _ in read(tmp_path / "s.adm") if k == "GFORCE" for v in x.values() if "BISTOP" in v); lo, hi, k, ex, c, d = (float(x) for x in t[:-1].split(",")[-6:]); assert (lo, hi, ex) == (-.1, .15, 1)
    h = np.array(j.axis) / np.linalg.norm(j.axis); r = np.array(a.com) - j.point; r = r - (r @ h) * h; J = h @ np.array(a.inertia) @ h + a.mass * r @ r; assert k == pytest.approx(J * (2 * math.pi / 1e-3)**2, rel=1e-9)
    from scipy.integrate import solve_ivp
    for v0 in (-2.0, 2.0):
        x0 = lo if v0 < 0 else hi; s = solve_ivp(lambda t, y: [y[1], bistop(y[0], y[1], lo, hi, k, ex, c, d) / J], (0, 2e-3), [x0, v0], rtol=1e-9, atol=1e-13, max_step=2e-6); assert lo < s.y[0, -1] < hi and -s.y[1, -1] / v0 == pytest.approx(max(e, .02), abs=2e-3)


def test_spline_motor_long_lines_and_screw_motor(tmp_path):
    sc = B.arm(); sc.joints[0].motor = MotorDef("segments", dict(rows=[[.1, .5, "Cubic"], [.25, .2, "Cycloidal"]], quantity="displacement")); sc.joints[1].motor = MotorDef("oscillating", dict(amplitude=.3, freq_hz=2.0, phase=0.0, offset=0.0)); out, X = check(sc, tmp_path); assert len(X.S) == 1
    sc = B.arm(); sc.joints[1] = B.J("j2", "screw", "a", "b", (.2, 0, 0), (0, 1, 0), lead=-.02, motor=MotorDef("constant", dict(speed=9.0))); check(sc, tmp_path)


@pytest.mark.parametrize("case,tamper", [("screw", (r"PITCH = ", "PITCH = -")), ("gear", (r"CV = \d+", "CV = 1")), ("spring", (r"FUNCTION = -", "FUNCTION = ")), ("hinges", (r", REVOLUTE", ", CYLINDRICAL")), ("hinges", (r"IP = ", "IP = 1")), ("universal joint friction", (r"TZ = -0", "TZ = 0")), ("joint friction", (r"/0.05", "/0.06"))])
def test_the_check_notices_a_wrong_file(case, tamper, tmp_path):
    n = next(n for n in GOOD if case in n); check(B.CASES[n](), tmp_path)
    with pytest.raises(AssertionError): check(B.CASES[n](), tmp_path, tamper=tamper)


def test_bushing_values(tmp_path):
    sc = B.arm(); sc.joints[0].bushing = dict(kt=1e6, ct=100., kr=[1e3, 2e3, 3e3], cr=5.0); export_adams(str(tmp_path / "b.adm"), sc); a = next(a for k, _, a, _ in read(tmp_path / "b.adm") if k == "BUSHING"); v = lambda q: [float(x) for x in a[q].split(",")]
    assert v("K") == [1e6] * 3 and v("KT") == [1e3, 2e3, 0] and v("C") == [100.] * 3 and v("CT") == [5, 5, 0]


def test_angles():
    for R in [np.eye(3), np.diag([1., -1, -1]), np.diag([-1., 1, -1]), np.diag([-1., -1, 1])] + [np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3)))[0] for k in range(20)]:
        R = R * np.linalg.det(R); a, b, c = angles(R); z = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]]); x = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]); assert np.allclose(z(a) @ x @ z(c), R, atol=1e-12)
