"""Project = scene + imported geometry; save and load as .motion (JSON + STEP path)."""
from __future__ import annotations

import numpy as np

from .scene import Scene, PartDef, GROUND
from .step_import import import_step, PartGeom


class Project:
    def __init__(self, scene: Scene | None = None, geoms: list[PartGeom] | None = None):
        self.scene = scene or Scene()
        self.geoms = geoms or []
        self.result = None
        self.path = None

    @staticmethod
    def from_step(path: str, density: float = 7850.0):
        geoms = import_step(path)
        names, seen = [], {}
        for g in geoms:                      # unique names
            n = g.name; seen[n] = seen.get(n, 0) + 1
            if seen[n] > 1: n = f"{n}_{seen[n]}"
            if n == GROUND: n = "ground_part"   # 'ground' is the program's own fixed reference
            names.append(n)
        sc = Scene(step_path=path)
        for n, g in zip(names, geoms):
            g.name = n
            p = PartDef(n, density, fixed=("ground" in n.lower()))
            sc.parts.append(p)
        pr = Project(sc, geoms)
        pr.update_mass_properties()
        return pr

    def update_mass_properties(self):
        for p, g in zip(self.scene.parts, self.geoms):
            p.mass = p.density * g.volume
            p.com = g.com.tolist()
            p.inertia = (g.inertia_unit_density * p.density).tolist()

    def prepare_collision(self, extra=()):
        """Fill scene.collision for every part used in a contact or an event, and for the parts named in extra."""
        sc = self.scene; need = set()
        for f in sc.forces:
            if f.kind == "contact":
                for key in ("parts", "group_a", "group_b"): need.update(f.params.get(key) or [])
        for e in sc.events:
            if e.trigger["kind"] == "line": need.add(e.trigger["part"])
            elif e.trigger["kind"] == "interference": need.update((e.trigger["part_a"], e.trigger["part_b"]))
        for n in (need | set(extra)) - set(sc.collision):
            g = self.geom(n); v, t = g.collision_mesh(sc.settings.get("mesh_tol", 0.02))
            sc.collision[n] = {"v": v - g.com, "f": t, "shapes": [g.shape]}

    def geom(self, name): return next(g for g in self.geoms if g.name == name)

    def save(self, path):
        open(path, "w", encoding="utf-8").write(self.scene.to_json())
        self.path = path

    @staticmethod
    def load(path):
        sc = Scene.from_json(open(path, encoding="utf-8").read())
        geoms = import_step(sc.step_path)
        pr = Project(sc, geoms)
        for p, g in zip(sc.parts, geoms):
            g.name = p.name
        pr.update_mass_properties()
        pr.path = path
        return pr
