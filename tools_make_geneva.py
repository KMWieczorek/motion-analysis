"""Writes samples/geneva.step: 4-slot Geneva drive (mm). The pin and the locking disc drive a non-convex wheel by contact only."""
import math
import cadquery as cq
A = 50.0; D = A * math.sqrt(2)          # crank radius, centre distance (pin enters the slot along its axis)
PIN, SLOT = 5.0, 5.05                   # radii
LOCK, GAP = 32.0, 0.1                   # locking disc radius, clearance
def cyl(r, h, x=0.0, y=0.0, z=0.0): return cq.Workplane("XY", origin=(x, y, z)).circle(r).extrude(h)
wheel = cyl(A, 8)
for k in range(4):
    s = cq.Workplane("XY").center((D - A + 60) / 2, 0).box(60 - (D - A), 2 * SLOT, 40).union(cyl(SLOT, 40, D - A, 0, -20))
    wheel = wheel.cut(s.rotate((0, 0, 0), (0, 0, 1), 45 + 90 * k))
    wheel = wheel.cut(cyl(LOCK + GAP, 40, D * math.cos(math.pi / 2 * k), D * math.sin(math.pi / 2 * k), -20))
wheel = wheel.cut(cyl(4, 40, 0, 0, -20))
# crank at the origin, pin at 180 deg (away from the wheel, which sits at x = D)
lock = cyl(LOCK, 8).cut(cyl(A + 3.4, 40, -D, 0, -20))      # horns 45 deg from the pin: clear of the wheel tips while indexing
crank = lock.union(cq.Workplane("XY", origin=(-A / 2, 0, -8)).box(A + 16, 16, 6, centered=(True, True, False)))
crank = crank.union(cyl(8, 10, 0, 0, -8)).union(cyl(PIN, 16, -A, 0, -8)).cut(cyl(4, 40, 0, 0, -20))
base = cq.Workplane("XY", origin=(D / 2, 0, -20)).box(200, 120, 8, centered=(True, True, False))
base = base.union(cyl(3.9, 34, 0, 0, -14)).union(cyl(3.9, 34, D, 0, -14))
a = cq.Assembly(name="geneva")
a.add(base, name="ground_base", color=cq.Color(0.5, 0.5, 0.55))
a.add(crank, name="crank", color=cq.Color(0.2, 0.5, 0.9))
a.add(wheel, name="wheel", loc=cq.Location(cq.Vector(D, 0, 0)), color=cq.Color(0.9, 0.6, 0.2))
a.export("samples/geneva.step")
print("solids", [len(x.Solids()) for x in (wheel.val(), crank.val(), base.val())])
