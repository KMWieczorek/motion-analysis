"""Compiled versions of the joint equations in core.py (Spherical, Dot1, Dot2, RevoluteDriver) and of the linear solve.
The classes in core.py stay the reference; tests/test_fast.py compares both. Numba caches the compiled code beside this file."""
import math

import numpy as np
from numba import njit

J = dict(cache=True, error_model="numpy")


@njit(**J)
def cr(a, b): return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(**J)
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(**J)
def mv(A, x): return np.array([A[0, 0] * x[0] + A[0, 1] * x[1] + A[0, 2] * x[2], A[1, 0] * x[0] + A[1, 1] * x[1] + A[1, 2] * x[2], A[2, 0] * x[0] + A[2, 1] * x[1] + A[2, 2] * x[2]])


@njit(**J)
def joints(kind, bi, bj, row, X, f, r, A, v, w, m):
    """kind 0 spherical (si, sj), 1 dot1 (a, b; f0 = c), 2 dot2 (a, si, sj; f = value, d1, d2), 3 revolute driver (f, g, fj; f = value, d1, d2).
    Returns phi, Bi, Bj (rows x 6, on body i and j), velocity right side, acceleration right side."""
    phi = np.zeros(m); Bi = np.zeros((m, 6)); Bj = np.zeros((m, 6)); vel = np.zeros(m); acc = np.zeros(m)
    for n in range(len(kind)):
        k, i, j, o = kind[n], bi[n], bj[n], row[n]; wi, wj = w[i], w[j]
        if k == 0:
            a = mv(A[i], X[n, 0]); b = mv(A[j], X[n, 1]); g = cr(wi, cr(wi, a)) - cr(wj, cr(wj, b))
            for q in range(3): phi[o + q] = r[i, q] + a[q] - r[j, q] - b[q]; Bi[o + q, q] = 1.0; Bj[o + q, q] = -1.0; acc[o + q] = -g[q]
            Bi[o, 4], Bi[o, 5], Bi[o + 1, 3], Bi[o + 1, 5], Bi[o + 2, 3], Bi[o + 2, 4] = a[2], -a[1], -a[2], a[0], a[1], -a[0]
            Bj[o, 4], Bj[o, 5], Bj[o + 1, 3], Bj[o + 1, 5], Bj[o + 2, 3], Bj[o + 2, 4] = -b[2], b[1], b[2], -b[0], -b[1], b[0]
        elif k == 1:
            a = mv(A[i], X[n, 0]); b = mv(A[j], X[n, 1]); c = cr(a, b); phi[o] = dot(a, b) - f[n, 0]; Bi[o, 3:] = c; Bj[o, 3:] = -c
            acc[o] = -(dot(cr(wi, cr(wi, a)), b) + 2 * dot(cr(wi, a), cr(wj, b)) + dot(a, cr(wj, cr(wj, b))))
        elif k == 2:
            a = mv(A[i], X[n, 0]); si = mv(A[i], X[n, 1]); sj = mv(A[j], X[n, 2]); d = r[j] + sj - r[i] - si
            phi[o] = dot(a, d) - f[n, 0]; Bi[o, :3] = -a; Bi[o, 3:] = cr(a, d + si); Bj[o, :3] = a; Bj[o, 3:] = cr(sj, a); vel[o] = f[n, 1]
            dv = v[j] + cr(wj, sj) - v[i] - cr(wi, si)
            acc[o] = f[n, 2] - (dot(cr(wi, cr(wi, a)), d) + 2 * dot(cr(wi, a), dv) + dot(a, cr(wj, cr(wj, sj)) - cr(wi, cr(wi, si))))
        else:
            F = mv(A[i], X[n, 0]); G = mv(A[i], X[n, 1]); b = mv(A[j], X[n, 2]); s, c = math.sin(f[n, 0]), math.cos(f[n, 0]); p1, p2 = f[n, 1], f[n, 2]
            e = -s * F + c * G; u = c * F + s * G; x = cr(e, b); phi[o] = dot(b, e); Bi[o, 3:] = x; Bj[o, 3:] = -x; vel[o] = p1 * dot(b, u)
            ed = cr(wi, e) - p1 * u; edd = cr(wi, cr(wi, e)) - 2 * p1 * cr(wi, u) - p2 * u - p1 ** 2 * e
            acc[o] = -(dot(cr(wj, cr(wj, b)), e) + 2 * dot(cr(wj, b), ed) + dot(b, edd))
    return phi, Bi, Bj, vel, acc


@njit(**J)
def scatter(kind, bi, bj, row, col, Bi, Bj, G):
    for n in range(len(kind)):
        for o in range(row[n], row[n] + (3 if kind[n] == 0 else 1)):
            for b, B in ((bi[n], Bi), (bj[n], Bj)):
                if col[b] >= 0:
                    for q in range(6): G[o, col[b] + q] += B[o, q]


@njit(**J)
def bushing(kind, bi, bj, row, Bi, Bj, phi, phi0, kk, cc, v, w, F, T):
    """Adds the bushing loads -B^T (k (phi - phi0) + c dphi/dt) to F and T."""
    for n in range(len(kind)):
        i, j = bi[n], bj[n]
        for o in range(row[n], row[n] + (3 if kind[n] == 0 else 1)):
            s = 0.0
            for q in range(3): s += Bi[o, q] * v[i, q] + Bi[o, 3 + q] * w[i, q] + Bj[o, q] * v[j, q] + Bj[o, 3 + q] * w[j, q]
            l = kk[o] * (phi[o] - phi0[o]) + cc[o] * s
            for q in range(3): F[i, q] -= Bi[o, q] * l; T[i, q] -= Bi[o, 3 + q] * l; F[j, q] -= Bj[o, q] * l; T[j, q] -= Bj[o, 3 + q] * l


@njit(**J)
def independent_rows(G, tol):
    """See Model._independent_rows."""
    m, n = G.shape; Q = np.zeros((min(m, n), n)); keep = np.zeros(m, np.int64); k = 0
    for i in range(m):
        g = G[i].copy(); s = math.sqrt((g * g).sum())
        if s < 1e-14: continue
        for _ in range(2):
            c = np.zeros(k)
            for a in range(k): c[a] = (Q[a] * g).sum()
            for a in range(k): g -= c[a] * Q[a]
        x = math.sqrt((g * g).sum())
        if x > tol * s and k < n: Q[k] = g / x; keep[k] = i; k += 1
    return keep[:k]


@njit(**J)
def solve(mass, inertia, idx, A, w, F, T, G, acc, tol, Q):
    """Accelerations and multipliers from M a + G^T lam = f, G a = acc, using the independent rows of G. Column 0; the further
    columns are the answers to the extra loads Q (nd x n) alone."""
    nd = 6 * len(idx); keep = independent_rows(G, tol); k = len(keep); K = np.zeros((nd + k, nd + k)); y = np.zeros((nd + k, 1 + Q.shape[1])); y[:nd, 1:] = Q
    for n in range(len(idx)):
        b = idx[n]; c = 6 * n; I = A[b] @ (inertia[b] @ A[b].T); g = cr(w[b], mv(I, w[b]))
        for q in range(3): K[c + q, c + q] = mass[b]; y[c + q, 0] = F[b, q]; y[c + 3 + q, 0] = T[b, q] - g[q]
        K[c + 3:c + 6, c + 3:c + 6] = I
    for a in range(k): K[:nd, nd + a] = G[keep[a]]; K[nd + a, :nd] = G[keep[a]]; y[nd + a, 0] = acc[keep[a]]
    return np.linalg.solve(K, y), keep
