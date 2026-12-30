"""Own segment shapes, written as in SegmentTypes.txt of SolidWorks (2022 help, t_defining_custom_segment_types, Segment Type Syntax):

    ' comment
    SegmentType("Name", x, x1, y1, x2, y2)
         xbar = (x-x1)/(x2-x1);
         y = y1+(y2-y1)*xbar;
         return y;
    endSegmentType

The help allows any number of parameters, but its segment table has only an end and a value; so the five of the example are required here. Of the
"basic programming commands" the help shows only assignments and return; those are read, with every function of the expressions. Angles in radians.
x and y are in the units of the table (s or cycle angle in deg; mm, deg, N ...). A study keeps the text of the shapes it uses."""
from __future__ import annotations

import ast
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import sympy as sp


USER = " (User)"
EXAMPLE = '''SegmentType("My rise", x, x1, y1, x2, y2)
     xbar = (x-x1)/(x2-x1);
     ybar = xbar - sin(2*PI*xbar)/(2*PI);
     y = y1+(y2-y1)*ybar;
     return y;
endSegmentType
'''


def file(): return Path(os.environ.get("MOTION_SEGMENTS") or Path.home() / ".motion-analysis" / "SegmentTypes.txt")
def load(): f = file(); return f.read_text(encoding="utf-8-sig", errors="replace") if f.exists() else ""


def save(text):
    definitions(text); f = file()
    if not text.strip():
        if f.exists(): f.unlink()
        return
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(text, encoding="utf-8"); t.replace(f)


def definitions(text):
    """{name: text of its definition}; ValueError with the line number if one cannot be used."""
    out = {}; name = None; lines = text.splitlines()
    for n, raw in enumerate(lines, 1):
        s = _bare(raw).strip()
        if not s: continue
        if re.match(r"segmenttype\b", s, re.I):
            if name is not None: raise ValueError(f"line {n}: endSegmentType is missing before this definition")
            m = re.match(r'segmenttype\s*\(\s*"([^"]+)"', s, re.I)
            if not m: raise ValueError(f'line {n}: expected SegmentType("Name", x, x1, y1, x2, y2)')
            name, first = m.group(1).strip(), n
            if name in out: raise ValueError(f"line {n}: '{name}' is defined twice")
        elif name is None: raise ValueError(f"line {n}: '{s[:30]}' stands outside a segment type")
        if re.match(r"endsegmenttype\b", s, re.I): out[name] = "\n".join(lines[first - 1:n]); shape(out[name], first); name = None
    if name is not None: raise ValueError(f"'{name}': endSegmentType is missing")
    return out


def _bare(line):
    """Without the comment; a quote inside "..." is part of the name."""
    return re.sub(r'("[^"]*")|\'.*', lambda m: m.group(1) or "", line)


@lru_cache(maxsize=256)
def shape(text, first=1):
    """Three functions of (x, x1, y1, x2, y2): value, first and second derivative by x."""
    from .expressions import FUNCTIONS, LIB, Expression, clean
    lines = [_bare(l) for l in text.splitlines()]; m = re.match(r'\s*segmenttype\s*\(\s*"([^"]+)"\s*,([^()]*)\)\s*;?(.*)$', lines[0], re.I)
    if not m: raise ValueError(f'line {first}: expected SegmentType("Name", x, x1, y1, x2, y2)')
    args = [a.strip() for a in m.group(2).split(",")]; keys = [a.lower() for a in args]; sym = sp.symbols("x x1 y1 x2 y2", real=True); lines[0] = m.group(3)
    if len(args) != 5 or len(set(keys)) != 5 or not all(re.fullmatch(r"[a-z_]\w*", k) for k in keys): raise ValueError(f"line {first}: '{m.group(1)}' needs five parameters in this order: x, start x, start value, end x, end value")
    E = Expression.__new__(Expression); E.sym, E.names, E.var, E.local = [], (), sym[0], dict(zip(keys, sym)); body = "\n".join(lines); result = None; at = 0
    body = body[:re.search(r"endsegmenttype", body, re.I).start()] if re.search(r"endsegmenttype", body, re.I) else body
    for part in body.split(";"):
        n = first + body[:at + len(part) - len(part.lstrip())].count("\n"); at += len(part) + 1; s = " ".join(part.split())
        if not s: continue
        if result is not None: raise ValueError(f"line {n}: nothing may follow the return")
        a = re.match(r"([A-Za-z_]\w*)\s*=(?!=)(.*)$", s); r = re.match(r"return\b(.*)$", s, re.I)
        if not a and not r: raise ValueError(f"line {n}: only assignments 'name = ...;' and 'return ...;' can be used, not '{s[:30]}'")
        e = (r or a).group(1 if r else 2)
        if a and re.search(r"(?<![<>=!])=|\breturn\b", e, re.I): raise ValueError(f"line {n}: a ';' is missing")
        try: v = sp.sympify(E._tree(ast.parse(clean(e), mode="eval").body))
        except SyntaxError: raise ValueError(f"line {n}: '{e.strip()[:40]}' cannot be read") from None
        except ValueError as ex: raise ValueError(f"line {n}: {str(ex).split('. The variable')[0]}") from None
        if r: result = v
        else: E.local[a.group(1).lower()] = v
    if result is None: raise ValueError(f"line {first}: '{m.group(1)}' has no return")
    return tuple(sp.lambdify(sym, sp.diff(result, sym[0], n) if n else result, LIB) for n in range(3))


class UserShape:
    """One row of a segment table; unit: table unit in the unit of the function (for example mm in m)."""
    def __init__(self, name, text, x1, y1, x2, y2, unit):
        self.name, self.f, self.unit, self.a = name, shape(text), unit, (x1, y1 / unit, x2, y2 / unit); size = max(abs(self.a[1]), abs(self.a[3]), 1e-3)
        for x, y, w in ((x1, self.a[1], "starts"), (x2, self.a[3], "ends")):
            got = self.at(x, 0) / unit
            if abs(got - y) > 1e-6 * size: raise ValueError(f"segment type '{name}' {w} at {got:.6g} instead of {y:.6g}")

    def at(self, x, n):
        try: v = self.f[n](float(x), *self.a)
        except (ZeroDivisionError, OverflowError, ValueError) as ex: raise ValueError(f"segment type '{self.name}' has no value at {x:.6g} ({ex})") from None
        if isinstance(v, complex) or not math.isfinite(v): raise ValueError(f"segment type '{self.name}' has no real value at {x:.6g}")
        return self.unit * float(v)


