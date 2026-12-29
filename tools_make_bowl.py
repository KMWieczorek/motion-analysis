"""Generates the closed mesh of a non-convex bowl for tests/test_contact.py (axis z, outer radius 100 mm)."""
import numpy as np, trimesh
prof = [(0.0, -0.10), (0.04, -0.0955), (0.07, -0.0714), (0.09, -0.0436), (0.10, 0.0),
        (0.09, 0.0), (0.08, -0.0436), (0.06, -0.0614), (0.04, -0.0855), (0.0, -0.09)]
bowl = trimesh.creation.revolve(np.array(prof), sections=24)
assert bowl.is_watertight
np.save("tests/data/bowl_mesh_v.npy", bowl.vertices); np.save("tests/data/bowl_mesh_f.npy", bowl.faces)
