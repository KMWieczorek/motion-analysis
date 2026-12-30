"""Shape of springs for the 3D view: a wire tube along a helix (linear) or a flat spiral (torsional). For looks only, no effect on the forces."""
import numpy as np

SIDES = 8
def sizes(length, display=None):
    """coil diameter, number of coils, wire diameter; without values: 0.2 x length, 8, a tenth of the coil (own choice)."""
    d = display or {}; D = d.get("coil_d") or 0.2 * max(length, 1e-3); return D, d.get("coils") or 8.0, d.get("wire_d") or 0.1 * D


def _frame(axis):
    z = axis / np.linalg.norm(axis); x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.8 else [0, 1.0, 0]); x /= np.linalg.norm(x); return x, np.cross(z, x), z


def tube(C, d):
    """Points of a tube of diameter d along the centre line C (n, 3)."""
    T = np.gradient(C, axis=0); n = np.linalg.norm(T, axis=1, keepdims=True); T = T / np.where(n == 0, 1, n)
    k = np.argmin(np.abs(T).max(0)); up = np.eye(3)[k]; N = np.empty_like(C); u = up
    for i, t in enumerate(T): u = u - (u @ t) * t; m = np.linalg.norm(u); u = u / m if m > 1e-9 else _frame(t)[0]; N[i] = u     # carried along: no twist
    a = np.linspace(0, 2 * np.pi, SIDES + 1)[:-1]; return (C[:, None] + d / 2 * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * np.cross(T, N)[:, None])).reshape(-1, 3)


def faces(n):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(SIDES), indexing="ij"); a, b = i * SIDES + j, i * SIDES + (j + 1) % SIDES
    return np.column_stack([np.full(a.size, 4), a.ravel(), b.ravel(), (b + SIDES).ravel(), (a + SIDES).ravel()]).ravel()


def helix(p, q, D, coils, per=20):
    """Centre line from p to q: a straight end of a tenth of the length on each side, coils between them."""
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p)
    x, y, z = _frame(q - p) if L > 1e-12 else np.eye(3); s = np.linspace(0, 1, int(coils * per) + 1); a = 2 * np.pi * coils * s; r = D / 2 * np.minimum(1, np.minimum(s, 1 - s) * coils * 4)
    body = p + np.outer(L * (0.1 + 0.8 * s), z) + np.outer(r * np.cos(a), x) + np.outer(r * np.sin(a), y); return np.vstack([p, body, q])


def spiral(point, axis, D, coils, turn, per=24):
    """Flat spiral about the axis; its inner end turns by `turn` (rad) against the outer end."""
    x, y, _ = _frame(np.asarray(axis, float)); s = np.linspace(0, 1, int(coils * per) + 1); a = (2 * np.pi * coils - turn) * s + turn; r = D / 2 * (0.2 + 0.8 * s)
    return np.asarray(point, float) + np.outer(r * np.cos(a), x) + np.outer(r * np.sin(a), y)
