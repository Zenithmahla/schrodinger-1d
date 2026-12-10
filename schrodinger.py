"""
Finite-difference solver for the 1D time-independent Schrodinger equation.

Units: hbar = m = 1 (atomic-style units), so the equation is
    -1/2 psi''(x) + V(x) psi(x) = E psi(x)

The second derivative is replaced by the 3-point stencil
    psi''(x_i) ~ (psi_{i-1} - 2 psi_i + psi_{i+1}) / dx^2
which turns the ODE into a symmetric tridiagonal eigenvalue problem.
psi = 0 is imposed at both ends of the grid (hard walls).
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal


def solve(V, x_min, x_max, n_points=2000, n_states=6):
    """Return (x, energies, wavefunctions) for potential V(x).

    wavefunctions[:, k] is the k-th eigenstate, normalised so that
    sum(|psi|^2) * dx = 1.
    """
    # interior points only, the two boundary points are fixed at zero
    x = np.linspace(x_min, x_max, n_points + 2)[1:-1]
    dx = x[1] - x[0]

    diag = 1.0 / dx**2 + V(x)
    off = np.full(n_points - 1, -0.5 / dx**2)

    E, psi = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))

    psi = psi / np.sqrt(dx)  # eigh gives unit vectors; rescale to integral norm
    # fix the sign so every state starts positive (makes plots consistent)
    for k in range(psi.shape[1]):
        first = np.argmax(np.abs(psi[:, k]) > 1e-3 * np.abs(psi[:, k]).max())
        if psi[first, k] < 0:
            psi[:, k] *= -1
    return x, E, psi


# ---- potentials ---------------------------------------------------------

def infinite_well(x):
    # the walls come from the boundary condition, inside the box V = 0
    return np.zeros_like(x)


def harmonic(omega=1.0):
    return lambda x: 0.5 * omega**2 * x**2


def finite_well(depth=10.0, width=2.0):
    return lambda x: np.where(np.abs(x) < width / 2, -depth, 0.0)


def double_well(a=1.0, b=4.0):
    """V = b (x^2 - a^2)^2 / a^4 ; two minima at x = +-a, barrier height b."""
    return lambda x: b * (x**2 - a**2) ** 2 / a**4


# ---- analytical results used for checking --------------------------------

def box_energy(n, L):
    return (n * np.pi) ** 2 / (2 * L**2)


def ho_energy(n, omega=1.0):
    return omega * (n + 0.5)
