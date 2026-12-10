import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import schrodinger as sch


def test_box_energies():
    _, E, _ = sch.solve(sch.infinite_well, 0, 1, n_points=2000, n_states=4)
    exact = sch.box_energy(np.arange(1, 5), 1.0)
    assert np.allclose(E, exact, rtol=1e-4)


def test_harmonic_energies():
    _, E, _ = sch.solve(sch.harmonic(1.0), -8, 8, n_points=2000, n_states=4)
    assert np.allclose(E, sch.ho_energy(np.arange(4)), rtol=1e-4)


def test_normalised_and_orthogonal():
    x, _, psi = sch.solve(sch.harmonic(1.0), -8, 8, n_points=1000, n_states=3)
    dx = x[1] - x[0]
    overlap = psi.T @ psi * dx
    assert np.allclose(overlap, np.eye(3), atol=1e-8)


def test_node_count():
    # state n should have n nodes
    _, _, psi = sch.solve(sch.harmonic(1.0), -8, 8, n_points=1000, n_states=4)
    for n in range(4):
        p = psi[:, n]
        p = p[np.abs(p) > 1e-6 * np.abs(p).max()]
        assert np.sum(np.diff(np.sign(p)) != 0) == n


def test_finite_well_bound_states_below_zero():
    _, E, _ = sch.solve(sch.finite_well(10, 2), -6, 6, n_points=1500, n_states=3)
    assert np.all(E < 0) and np.all(E > -10)
