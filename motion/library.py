"""Saved motion elements (motors, springs, forces, gravity, contact laws) for use in other studies, one JSON file each.
Folder: ~/.motion-analysis/library, or the environment variable MOTION_LIBRARY."""
import copy, json, os, re
from dataclasses import asdict
from .scene import ForceDef, GROUND, LINEAR, MotorDef

FORMAT = "motion-element"
def folder(): return os.environ.get("MOTION_LIBRARY") or os.path.join(os.path.expanduser("~"), ".motion-analysis", "library")


def element(x, joint_kind=""):
    """Saved form of a ForceDef, or of a MotorDef on a joint of the kind given."""
    if isinstance(x, MotorDef): return dict(format=FORMAT, version=1, type="motor", moves="slide" if joint_kind in LINEAR else "turn", data=asdict(x))
    d = copy.deepcopy(asdict(x))
    for k in ("curves", "parts", "group_a", "group_b"):              # a contact is saved as its law: the parts and curves belong to one model
        if x.kind == "contact": d["params"].pop(k, None)
    return dict(format=FORMAT, version=1, type="force", data=d)


def label(e):
    d = e["data"]
    if e["type"] == "motor": return f"motor, {d['kind']}, {'for sliding joints' if e['moves'] == 'slide' else 'for turning joints'}"
    return {"torsion": "torsional spring / damper", "spring": "spring / damper", "applied": "torque" if d["params"].get("torque") else "force"}.get(d["kind"], d["kind"])


def save(name, e, replace=False):
    name = name.strip()
    if not name or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith("."): raise ValueError('the name must not be empty, end with a dot or contain < > : " / \\ | ? *')
    os.makedirs(folder(), exist_ok=True); p = os.path.join(folder(), name + ".json")
    if os.path.exists(p) and not replace: raise FileExistsError(f"'{name}' is in the library already")
    with open(p, "w", encoding="utf-8") as f: json.dump(e, f, indent=1)
    return p


def load():
    """(name -> element, list of messages about unusable files)."""
    out, bad = {}, []
    if not os.path.isdir(folder()): return out, bad
    for n in sorted(os.listdir(folder()), key=str.lower):
        if not n.lower().endswith(".json"): continue
        try:
            with open(os.path.join(folder(), n), encoding="utf-8") as f: e = json.load(f)
            if e.get("format") != FORMAT or e.get("version") != 1 or e.get("type") not in ("motor", "force"): raise ValueError("not a saved motion element")
            (MotorDef if e["type"] == "motor" else ForceDef)(**e["data"]); label(e); out[n[:-5]] = e
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex: bad.append(f"{n}: {ex}")
    return out, bad


def remove(name): os.remove(os.path.join(folder(), name + ".json"))


def place(e, scene, name):
    """ForceDef for this study. Parts that the study does not have are replaced by the first moving part (its centre of mass becomes the point);
    returns (force, list of the parts that were missing)."""
    f = ForceDef(**copy.deepcopy(e["data"])); f.name = name; p = f.params; have = {x.name: x for x in scene.parts}; gone = []
    free = next((x for x in scene.parts if not x.fixed), scene.parts[0])
    for k, pt in dict(a="point_a", b="point_b", part="point", reaction="reaction_point", frame_part=None).items():
        if not p.get(k) or p[k] == GROUND or p[k] in have: continue
        gone.append(p[k]); p[k] = GROUND if k in ("a", "reaction") else free.name
        if pt in p and k in ("b", "part"): p[pt] = list(free.com)
    if gone and f.kind == "spring": p["point_a"] = list(p["point_a"])
    return f, list(dict.fromkeys(gone))
