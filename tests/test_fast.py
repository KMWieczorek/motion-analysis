"""The compiled joint equations against the reference classes, at random poses and speeds."""
import numpy as np
import pytest
from motion import fast
from motion.core import Compiled, Dot1, Dot2, FlexibleJoint, RevoluteDriver, Spherical, State
from motion.functions import Harmonic


def setup(seed):
    R = np.random.default_rng(seed); x = lambda: R.normal(size=3); q = R.normal(size=(4, 4)); q /= np.linalg.norm(q, axis=1)[:, None]; S = State(R.normal(size=(4, 3)), q, R.normal(size=(4, 3)), R.normal(size=(4, 3)))
    u = lambda: (lambda a: a / np.linalg.norm(a))(x()); F = Harmonic(0.7, 1.3, 0.2, 0.1)
    return S, [Spherical(0, x(), 1, x()), Dot1(1, u(), 2, u(), 0.3), Dot2(2, u(), x(), 3, x()), Dot2(0, u(), x(), 3, x(), F), RevoluteDriver(1, u(), u(), 3, u(), F), Spherical(3, x(), 2, x())]


@pytest.mark.parametrize("seed", range(20))
def test_same_as_reference(seed):
    S, cs = setup(seed); rows = np.cumsum([0] + [c.rows for c in cs])[:-1]; C = Compiled(cs, rows); phi, Bi, Bj, vel, acc = C.eval(S, 0.37)
    for c, o in zip(cs, rows):
        s = slice(o, o + c.rows); (_, a), (_, b) = c.blocks(S, 0.37)
        for new, ref in ((phi, c.phi(S, 0.37)), (Bi, a), (Bj, b), (vel, c.vel_rhs(S, 0.37)), (acc, c.acc_rhs(S, 0.37))): assert np.allclose(new[s], ref, rtol=1e-12, atol=1e-12)
    fl = FlexibleJoint(cs, 1e4, 20.0, 300.0, 2.0); F, T, F2, T2 = np.zeros((4, 4, 3)); fl.apply(S, 0.37, F, T, None); fl.fc.rest = [1]; fl.apply(S, 0.37, F2, T2, None)
    assert np.allclose(F, F2, rtol=1e-10) and np.allclose(T, T2, rtol=1e-10) and np.abs(F).max() > 1


def test_independent_rows_keep_the_first_of_a_dependent_set():
    R = np.random.default_rng(3); A = R.normal(size=(4, 12)); G = np.vstack([A[0], A[1], np.zeros(12), A[0] - 2 * A[1], A[2], A[2] * 1e-6, A[3]])
    assert fast.independent_rows(G, 1e-7).tolist() == [0, 1, 4, 6] and fast.independent_rows(np.zeros((0, 12)), 1e-7).tolist() == []
