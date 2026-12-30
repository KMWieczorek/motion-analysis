"""CAD edges for the display, and closed meshes for contact, from exported STEP files."""
import cadquery as cq
import numpy as np
import pytest
from motion.contact import CollisionShape
from motion.step_import import import_step


def load(tmp_path, **shapes):
    a = cq.Assembly()
    for n, (s, loc) in shapes.items(): a.add(s, name=n, loc=cq.Location(cq.Vector(*loc), cq.Vector(1, 2, 0), 30))
    a.export(str(tmp_path / "a.step")); return {g.name: g for g in import_step(str(tmp_path / "a.step"))}


def length(e): return np.linalg.norm(np.diff(e, axis=0), axis=1).sum()


def test_edges_of_simple_parts(tmp_path):
    two = cq.Workplane().circle(10).extrude(20).union(cq.Workplane().workplane(offset=20).circle(10).extrude(15), clean=False)
    G = load(tmp_path, box=(cq.Workplane().box(10, 20, 30), (5, 0, 0)), can=(cq.Workplane().circle(10).extrude(20), (80, 0, 7)), ball=(cq.Workplane().sphere(9), (0, 90, 0)), split=(two, (0, 0, 120)))
    assert len(G["box"].edges) == 12 and sum(map(length, G["box"].edges)) == pytest.approx(.24, abs=1e-9)
    assert len(G["can"].edges) == 2 and all(length(e) == pytest.approx(2 * np.pi * .01, rel=.02) for e in G["can"].edges)      # two rims, no seam
    assert not G["ball"].edges and len(G["split"].edges) == 2                                                                    # the line where a cylinder is divided is not shown
    for g in G.values():                                                     # in place, on the corners of the shown triangles
        for e in g.edges: assert max(np.abs(g.verts - p).max(axis=1).min() for p in e) < 1e-12


def test_small_gaps_are_closed_and_large_ones_are_not(tmp_path):
    from dataclasses import replace
    g = load(tmp_path, box=(cq.Workplane().box(10, 20, 30), (0, 0, 0)))["box"]; v, f = g.collision_mesh()
    def torn(gap): w = np.vstack([v, v[f[0]] + gap * np.array([.6, 0, .8])]); h = f.copy(); h[0] = np.arange(3) + len(v); return w, h      # one triangle comes loose
    with pytest.raises(ValueError): CollisionShape(*torn(5e-5))
    a, b = g._closed(*torn(5e-5)); assert CollisionShape(a, b).solid.volume() == pytest.approx(g.volume, rel=.01)
    with pytest.raises(ValueError): CollisionShape(*g._closed(*torn(1e-3)))
    with pytest.raises(ValueError): CollisionShape(*replace(g, volume=2 * g.volume)._closed(*torn(5e-5)))


def test_display_triangles_do_not_spoil_the_mesh_for_contact(tmp_path):
    pin = cq.Workplane().circle(4.5).extrude(65).cut(cq.Workplane("XZ", origin=(0, 20, 6)).circle(1.5).extrude(40)).cut(cq.Workplane("XZ", origin=(0, 20, 59)).circle(1.5).extrude(40))
    g = load(tmp_path, pin=(pin, (1, 2, 3)))["pin"]; v, f = g.collision_mesh(); s = CollisionShape(v - g.com, f, "pin"); assert s.solid.volume() == pytest.approx(g.volume, rel=2e-3)


def test_a_part_with_two_contact_partners_is_prepared_once_for_each(monkeypatch):
    import trimesh
    from motion import rigid
    m = trimesh.creation.box((1, 1, 1)); s = CollisionShape(np.array(m.vertices), np.array(m.faces), "cube")
    a, b = rigid.inflate(s, 1e-3), rigid.inflate(s, 2e-3)
    assert a.volume() == pytest.approx(1.002**3, rel=1e-12) and b.volume() == pytest.approx(1.004**3, rel=1e-12)
    assert rigid.inflate(s, 1e-3) is a and rigid.inflate(s, 2e-3) is b
