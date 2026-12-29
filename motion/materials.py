"""Table of material pairs for contact and joint friction. The table is the user's: it is kept in one file for all studies and can be changed in the
window. The order of the two materials does not matter. Values that are empty (None) leave the setting as it is.

The SolidWorks help describes such a table but does not print its values, apart from dry steel on dry steel. The other rows that come with the
program are friction coefficients of dry and clean surfaces from the sources named in the row. Published friction values differ widely."""
from __future__ import annotations

import json
import os
from pathlib import Path

FIELDS = ("mu_s", "mu_d", "e", "k", "exp", "cmax", "dmax")          # static and dynamic friction, bounce; elastic contact in SI units
_w, _t = "Wikipedia, Friction (dry, clean)", "engineeringtoolbox.com, friction coefficients (clean, dry)"
DEFAULT = [dict(a=a, b=b, mu_s=s, mu_d=d, source=q) for a, b, s, d, q in (
    ("Steel (dry)", "Steel (dry)", 0.30, 0.25, "SolidWorks 2022 help, friction overview"), ("Aluminium", "Steel (dry)", 0.61, 0.47, _w), ("Brass", "Steel (dry)", 0.51, 0.44, _t),
    ("Copper", "Steel (dry)", 0.53, 0.36, _w), ("Cast iron", "Copper", 1.05, 0.29, _w), ("Cast iron", "Zinc", 0.85, 0.21, _w), ("Copper", "Glass", 0.68, 0.53, _w))]


def file(): return Path(os.environ.get("MOTION_MATERIALS") or Path.home() / ".motion-analysis" / "materials.json")


def check(rows):
    """Clean copy of the rows; ValueError with the reason if one is not usable."""
    out, seen = [], set()
    for r in rows:
        a, b = str(r.get("a", "")).strip(), str(r.get("b", "")).strip(); n = f"{a} - {b}"
        if not a or not b: raise ValueError("every row needs two material names")
        if frozenset((a.lower(), b.lower())) in seen: raise ValueError(f"{n} is listed twice")
        seen.add(frozenset((a.lower(), b.lower()))); v = {k: None if r.get(k) in (None, "") else float(r[k]) for k in FIELDS}
        if any(x is not None and (x < 0 or x != x) for x in v.values()): raise ValueError(f"{n}: a value is below 0")
        if (v["mu_s"] is None) != (v["mu_d"] is None): raise ValueError(f"{n}: enter both friction coefficients or none")
        if v["mu_s"] is not None and v["mu_d"] > v["mu_s"]: raise ValueError(f"{n}: the dynamic coefficient must not be above the static one")
        if v["e"] is not None and v["e"] > 1: raise ValueError(f"{n}: the bounce must be between 0 and 1")
        if any(v[k] == 0 for k in ("k", "exp", "dmax")): raise ValueError(f"{n}: stiffness, exponent and penetration must be above 0")
        out.append(dict(a=a, b=b, **v, source=str(r.get("source", "")).strip()))
    return out


def load():
    f = file()
    if not f.exists(): return check(DEFAULT)
    try: return check(json.loads(f.read_text(encoding="utf-8")))
    except (ValueError, TypeError, KeyError, AttributeError) as ex: raise ValueError(f"the material table {f} cannot be read: {ex}") from None


def save(rows):
    rows = check(rows); f = file(); f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8"); t.replace(f); return rows


def find(rows, a, b): return next((r for r in rows if {r["a"].lower(), r["b"].lower()} == {a.lower(), b.lower()}), None)
