"""Writes samples/slider_crank.step: ground rail, crank, connecting rod, piston (mm), assembled at crank angle 0.5 rad."""
import math, cadquery as cq
r, l, th0 = 100.0, 300.0, 0.5      # mm
x0 = r*math.cos(th0) + math.sqrt(l*l - (r*math.sin(th0))**2)
Bx, By = r*math.cos(th0), r*math.sin(th0)
psi = math.atan2(-r*math.sin(th0), x0 - Bx)
def bar(length, w=20.0, t=10.0):         # bar along +x from origin, holes at both ends axis z
    b = cq.Workplane("XY").box(length, w, t, centered=(False, True, True))
    return b.faces(">Z").workplane().pushPoints([(w/2 if False else 0, 0)]).hole(1) if False else b
def link(length, d=8.0):
    b = cq.Workplane("XY").box(length, 20, 10, centered=(False, True, True))
    b = b.cut(cq.Workplane("XY").cylinder(40, d/2, direct=(0,0,1)).translate((0, 0, 0)))
    b = b.cut(cq.Workplane("XY").cylinder(40, d/2, direct=(0,0,1)).translate((length, 0, 0)))
    return b
rail = cq.Workplane("XY").box(600, 40, 10, centered=(False, True, True)).translate((-100, 0, -30))
crank = link(r); rod = link(l)
piston = cq.Workplane("XY").box(60, 40, 30, centered=True)
piston = piston.cut(cq.Workplane("XY").box(47, 24, 23, centered=(False, True, False)).translate((-35, 0, -8)))   # slot open to the top
piston = piston.union(cq.Workplane("XY").circle(4.0).extrude(23).translate((0, 0, -8)))                           # pin
a = cq.Assembly(name="slider_crank")
a.add(rail, name="ground_rail", color=cq.Color(0.5, 0.5, 0.55))
a.add(crank, name="crank", loc=cq.Location(cq.Vector(0,0,0), cq.Vector(0,0,1), math.degrees(th0)), color=cq.Color(0.2, 0.5, 0.9))
a.add(rod, name="rod", loc=cq.Location(cq.Vector(Bx,By,0), cq.Vector(0,0,1), math.degrees(psi)), color=cq.Color(0.9, 0.6, 0.2))
a.add(piston, name="piston", loc=cq.Location(cq.Vector(x0,0,0)), color=cq.Color(0.3, 0.8, 0.4))
a.export("samples/slider_crank.step")
print("ok", x0)
