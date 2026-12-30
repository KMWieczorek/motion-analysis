"""Mathematical expressions for motors and forces, with the function names and definitions of the SolidWorks 2022 help
(c_Supported_Functions_SWMotion and the page of each function). Names in any case. Angles in radians, or a number followed by D for degrees: SIN(30D).

Variables: t or TIME (s), or CYCLE (cycle angle in deg) when the profile runs over a cycle. Forces may also use results in braces: {hinge.angle},
{rod.vx}, {rod.crank.distance}; see RESULTS. Accelerations and reaction loads depend on the force itself at the same moment; loop.py solves for them.

Differences from the help, where a page contradicts itself: CHEBY uses the standard recurrence T(j) = 2 x T(j-1) - T(j-2) (the page prints a product),
AINT(-6.5) is -6 as its formula says (its example says 0). ATAN2 uses the signs of both arguments.
"""
from __future__ import annotations

import ast
import math
import re

import sympy as sp

from .functions import Function

LOADS = ("force", "fx", "fy", "fz", "moment", "mx", "my", "mz"); ACC = ("ax", "ay", "az", "alx", "aly", "alz"); MOTION = ("acceleration", "motor", "power")
RESULTS = {"joint": ("angle", "speed"), "slide": ("travel", "speed"), "part": ("x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", *ACC), "pair": ("distance", "distance_speed")}
UNITS = "mm, mm/s, mm/s², deg, deg/s, deg/s², N, N·m and W; positions, distances and accelerations are of the centres of mass (al = angular acceleration); joint loads act on part B, world axes"


class _int(sp.Function):                                    # towards zero; slope 0 between the jumps
    nargs = 1
    def fdiff(self, argindex=1): return sp.Integer(0)


class _round(sp.Function):
    nargs = 1
    def fdiff(self, argindex=1): return sp.Integer(0)


def _pw(*rows): return sp.Piecewise(*rows, evaluate=False)
def _step(x, x0, h0, x1, h1): z = (x - x0) / (x1 - x0); return _pw((h0, x <= x0), (h0 + (h1 - h0) * z**2 * (3 - 2 * z), x < x1), (h1, True))
def _step5(x, x0, h0, x1, h1): z = (x - x0) / (x1 - x0); return _pw((h0, x <= x0), (h0 + (h1 - h0) * z**3 * (10 - 15 * z + 6 * z**2), x < x1), (h1, True))
def _havsin(x, x0, h0, x1, h1): return _pw((h0, x <= x0), ((h1 + h0) / 2 + (h1 - h0) / 2 * sp.sin(sp.pi * (x - x0) / (x1 - x0) - sp.pi / 2), x < x1), (h1, True))
def _max(a, b): return _pw((a, a >= b), (b, True))
def _min(a, b): return _pw((a, a <= b), (b, True))


def _gap(d): return _pw((d, d > 0), (0, True))


def _impact(x, v, x1, k, e, c, d):
    f = k * _gap(x1 - x)**e - _step(x, x1 - d, c, x1, 0) * v; return _pw((0, x >= x1), (0, f <= 0), (f, True))


def _bistop(x, v, x1, x2, k, e, c, d):
    a = k * _gap(x1 - x)**e - _step(x, x1 - d, c, x1, 0) * v; b = -k * _gap(x - x2)**e - _step(x, x2, 0, x2 + d, c) * v
    return _pw((_pw((0, a <= 0), (a, True)), x < x1), (_pw((0, b >= 0), (b, True)), x > x2), (0, True))


def _cheby(x, x0, a0, *a):
    y = x - x0; p, q = sp.Integer(1), y; s = a0
    for c in a: s += c * q; p, q = q, sp.expand(2 * y * q - p)
    return s


def _sweep(x, a, x0, f0, x1, f1, dx):                       # the help prints STEP5(x, 0, 0, dx, 1); its text says fully active at x0 + dx, which is used here
    fr = _pw((f0 * x, x <= x0), (f0 * (x - x0) + (f1 - f0) / (2 * (x1 - x0)) * (x - x0)**2 + f0 * x0, x < x1), (f1 * x - (f1 - f0) / 2 * (x1 + x0), True))
    return _step5(x, x0, 0, x0 + dx, 1) * a * sp.sin(2 * sp.pi * fr)


FUNCTIONS = {                                               # name: (function, smallest and largest number of arguments)
    "ABS": (lambda a: _pw((a, a >= 0), (-a, True)), 1, 1), "ACOS": (sp.acos, 1, 1), "AINT": (_int, 1, 1), "ANINT": (_round, 1, 1), "ASIN": (sp.asin, 1, 1), "ATAN": (sp.atan, 1, 1),
    "ATAN2": (sp.atan2, 2, 2), "BISTOP": (_bistop, 8, 8), "CHEBY": (_cheby, 3, 33), "COS": (sp.cos, 1, 1), "COSH": (sp.cosh, 1, 1),
    "DIM": (lambda a, b: _pw((a - b, a > b), (0, True)), 2, 2), "EXP": (sp.exp, 1, 1),
    "FORCOS": (lambda x, x0, w, a0, *a: a0 + sum(c * sp.cos(j * w * (x - x0)) for j, c in enumerate(a, 1)), 4, 34),
    "FORSIN": (lambda x, x0, w, a0, *a: a0 + sum(c * sp.sin(j * w * (x - x0)) for j, c in enumerate(a, 1)), 4, 34), "HAVSIN": (_havsin, 5, 5),
    "IF": (lambda a, x, y, z: _pw((x, a < 0), (y, sp.Eq(a, 0)), (z, True)), 4, 4), "IMPACT": (_impact, 7, 7), "LOG": (sp.log, 1, 1), "LOG10": (lambda a: sp.log(a) / sp.log(10), 1, 1),
    "MAX": (_max, 2, 2), "MIN": (_min, 2, 2), "MOD": (lambda a, b: a - _int(a / b) * b, 2, 2),
    "POLY": (lambda x, x0, a0, *a: a0 + sum(c * (x - x0)**j for j, c in enumerate(a, 1)), 3, 33), "SHF": (lambda x, x0, a, w, ph, b: a * sp.sin(w * (x - x0) - ph) + b, 6, 6),
    "SIGN": (lambda a, b: _pw((_pw((a, a >= 0), (-a, True)), b >= 0), (-_pw((a, a >= 0), (-a, True)), True)), 2, 2), "SIN": (sp.sin, 1, 1), "SINH": (sp.sinh, 1, 1), "SQRT": (sp.sqrt, 1, 1),
    "STEP": (_step, 5, 5), "STEP5": (_step5, 5, 5), "SWEEP": (_sweep, 7, 7), "TAN": (sp.tan, 1, 1), "TANH": (sp.tanh, 1, 1)}
CONSTANTS = {"PI": sp.pi, "DTOR": sp.pi / 180, "RTOD": 180 / sp.pi, "E": sp.E}
_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a**b}


LIB = [{"_int": math.trunc, "_round": lambda x: math.trunc(x + math.copysign(0.5, x))}, "math"]


def clean(s):
    """Python spelling of the operators, and 30D as degrees."""
    return re.sub(r"(?<![\w.])(\d+\.?\d*|\.\d+)[dD]\b", r"(\1*DTOR)", s.replace("^", "**").replace(":", ",")).strip()


class Expression(Function):
    """f(t) with exact first and second derivatives. refs: names of the results it uses; those must be set as numbers with bind()."""

    def __init__(self, text, variable="t"):
        self.text, self.refs = text, []; self.var = sp.Symbol("t", real=True); self.names = ("CYCLE",) if variable == "cycle" else ("T", "TIME"); self.local = {}
        def ref(m):
            n = m.group(1).strip()
            if n not in self.refs: self.refs.append(n)
            return f" REF_{self.refs.index(n)}_ "
        s = clean(re.sub(r"\{([^{}]*)\}", ref, text))
        if not s: raise ValueError("the expression is empty")
        try: tree = ast.parse(s, mode="eval").body
        except SyntaxError as ex: raise ValueError(f"the expression cannot be read near '{(ex.text or s)[max((ex.offset or 1) - 1, 0):][:15].strip()}'") from None
        self.sym = [sp.Symbol(f"r{k}", real=True) for k in range(len(self.refs))]; e = sp.sympify(self._tree(tree)); self.values = lambda S: ()
        lib = LIB; a = [self.var, *self.sym]
        self._f = sp.lambdify(a, e, lib); self._d1, self._d2 = (sp.lambdify(a, sp.diff(e, self.var, n), lib) for n in (1, 2))

    def _tree(self, n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float): return sp.Integer(n.value) if isinstance(n.value, int) else sp.Float(repr(n.value), 17)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS: return _OPS[type(n.op)](self._tree(n.left), self._tree(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)): v = self._tree(n.operand); return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Name):
            k = n.id.upper()
            if n.id.lower() in self.local: return self.local[n.id.lower()]
            if n.id.startswith("REF_"): return self.sym[int(n.id[4:-1])]
            if k in self.names: return self.var
            if k in CONSTANTS: return CONSTANTS[k]
            if k in FUNCTIONS: raise ValueError(f"{k} needs arguments in brackets")
            raise ValueError(f"unknown name '{n.id}'. The variable is {' or '.join(self.names)}")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            k = n.func.id.upper()
            if k not in FUNCTIONS: raise ValueError(f"unknown function '{n.func.id}'")
            f, lo, hi = FUNCTIONS[k]
            if not lo <= len(n.args) <= hi: raise ValueError(f"{k} takes {lo if lo == hi else f'{lo} to {hi}'} arguments, {len(n.args)} are given")
            return f(*(self._tree(a) for a in n.args))
        raise ValueError("only numbers, + - * / **, brackets and the listed functions can be used")

    def bind(self, get):
        """get(name) -> function of the state that returns the number for {name}."""
        fs = [get(n) for n in self.refs]; self.values = lambda S: [f(S) for f in fs]

    def _num(self, f, t, S=None):
        try: v = f(float(t), *(self.values(S) if S is not None else [1.0] * len(self.refs)))
        except (ZeroDivisionError, OverflowError, ValueError) as ex: raise ValueError(f"'{self.text}' has no value at {self.names[-1].lower()} = {float(t):.6g} ({ex})") from None
        if isinstance(v, complex) or not math.isfinite(v): raise ValueError(f"'{self.text}' has no real value at {self.names[-1].lower()} = {float(t):.6g}")
        return float(v)

    def value(self, t): return self._num(self._f, t)
    def d1(self, t): return self._num(self._d1, t)
    def d2(self, t): return self._num(self._d2, t)
    def at(self, t, S): return self._num(self._f, t, S)


def split(name, joints, parts):
    """'{a.b.quantity}' -> (kind, names, quantity). joints: name -> kind of joint. Names may contain points."""
    head, _, q = name.rpartition("."); pick = [("part", (p,)) for p in parts if p == head] + [("joint", (j,)) for j in joints if j == head] + [("pair", (a, b)) for a in parts for b in parts if a != b and f"{a}.{b}" == head]
    for kind, names in pick:
        if q in RESULTS[kind] or (kind == "joint" and (q in LOADS or (joints[names[0]] and q in RESULTS["slide"] + MOTION))): return kind, names, q
    raise ValueError(f"unknown result '{{{name}}}'" + ("" if pick else f": there is no part or joint with motion named '{head}'"))


def offered(scene, motor_joints, linear):
    """All results that a force can use in this study."""
    parts = [p.name for p in scene.parts if not p.fixed]; al = [p.name for p in scene.parts]
    return [f"{j.name}.{q}" for j in scene.joints if j.kind in motor_joints for q in RESULTS["slide" if j.kind in linear else "joint"] + MOTION[:3 if j.motor else 1]] + [f"{j.name}.{q}" for j in scene.joints for q in LOADS] + [f"{p}.{q}" for p in parts for q in RESULTS["part"]] + \
           [f"{a}.{b}.{q}" for n, a in enumerate(al) for b in al[n + 1:] if a in parts or b in parts for q in RESULTS["pair"]]


def reader(name, model, joint_map, body, linear):
    """Function of the state for one result name (window units: mm, deg)."""
    from .loop import Loop, meter
    kinds = {n: j.kind if j.coord is not None or j.kind in ("revolute", "prismatic", "cylindrical", "screw") else "" for n, j in joint_map.items() if j.kind not in ("gear", "rack", "coupler")}
    kind, names, q = split(name, kinds, [b.name for b in model.bodies]); deg = 180 / math.pi
    if q in ACC or (kind == "joint" and q in LOADS + MOTION):
        if q in ("motor", "power") and joint_map[names[0]].driver is None and names[0] not in model.driven: raise ValueError(f"'{{{name}}}': this joint has no motor")
        if model.loop is None: model.loop = Loop(model)
        return model.loop.add(name, meter(model, joint_map, kind, names, q, [body(n).index for n in names] if kind == "part" else [], kind == "joint" and joint_map[names[0]].kind in linear))
    if kind == "joint":
        jt = joint_map[names[0]]; lin = jt.kind in linear; x = jt.coord or (model.trans_coord(jt) if lin else model.rot_coord(jt)); u = 1e3 if lin else deg
        if q != "speed" and (q == "travel") != lin: raise ValueError(f"'{{{name}}}': this joint has {'travel' if lin else 'angle'}")
        return (lambda S: u * x.rate(S)) if q == "speed" else (lambda S: u * x.value(S))
    i = body(names[0]).index
    if kind == "part":
        c = "xyz".index(q[-1])
        return (lambda S: 1e3 * S.r[i][c]) if len(q) == 1 else (lambda S: 1e3 * S.v[i][c]) if q[0] == "v" else (lambda S: deg * S.w[i][c])
    k = body(names[1]).index
    def dist(S): d = S.r[k] - S.r[i]; return 1e3 * math.sqrt(d @ d)
    def rate(S): d = S.r[k] - S.r[i]; L = math.sqrt(d @ d); return 1e3 * float(d @ (S.v[k] - S.v[i])) / L if L > 0 else 0.0
    return dist if q == "distance" else rate
