# schrodinger-1d

Numerical solutions of the 1D time-independent Schrödinger equation using finite differences.

I wrote this while taking Quantum Physics (FCPH0114) at IIT Delhi. In class we solve the particle in a box and the harmonic oscillator by hand, but most potentials that matter in chemistry (a double-well for ammonia inversion, a finite well for a quantum dot) have no closed-form answer. I wanted a small solver that I could check against the textbook cases and then use on potentials I can't solve analytically.

![states](figures/states.png)

## Method

With ħ = m = 1 the equation is

    -½ ψ''(x) + V(x) ψ(x) = E ψ(x)

On a uniform grid, ψ'' is replaced by the three-point formula (ψᵢ₋₁ − 2ψᵢ + ψᵢ₊₁)/Δx². The Hamiltonian becomes a symmetric tridiagonal matrix:

- diagonal: 1/Δx² + V(xᵢ)
- off-diagonal: −1/(2Δx²)

Its eigenvalues are the energies and its eigenvectors are ψ on the grid. I use `scipy.linalg.eigh_tridiagonal`, which only computes the lowest few states, so a 2000-point grid solves in a few milliseconds. ψ = 0 at both ends of the grid, which is exact for the infinite well and a good approximation for the others as long as the box is wide enough for ψ to decay.

## Checks against analytical results

Particle in a box, L = 1, 2000 grid points (exact: Eₙ = n²π²/2L²):

| n | numerical | exact | relative error |
|---|-----------|-------|----------------|
| 1 | 4.93480 | 4.93480 | 2.1e-07 |
| 2 | 19.73919 | 19.73921 | 8.2e-07 |
| 3 | 44.41314 | 44.41322 | 1.8e-06 |
| 4 | 78.95658 | 78.95684 | 3.3e-06 |
| 5 | 123.36942 | 123.37006 | 5.1e-06 |

Harmonic oscillator, ω = 1 (exact: Eₙ = n + ½): 0.50000, 1.49999, 2.49997, 3.49995, 4.49992.

The error grows with n because higher states oscillate faster and the grid resolves them less well.

Error in the box ground state against grid size falls with a slope of −1.99 on a log-log plot, which matches the O(Δx²) error of the three-point stencil:

<img src="figures/convergence.png" width="380">

## Double well and tunnelling

For V(x) = b(x² − 1)², the two lowest states sit below the barrier and come as a nearly degenerate pair: one symmetric, one antisymmetric. Their gap is the tunnelling splitting. With b = 8 the gap is 0.19. Raising the barrier shrinks it roughly exponentially, as WKB predicts:

<img src="figures/splitting.png" width="380">

This is the same physics behind the inversion doubling in NH₃.

## Running it

```
pip install numpy scipy matplotlib pytest
python run_examples.py     # prints the tables above, writes figures/
pytest tests               # energies, normalisation, orthogonality, node count
```

To try your own potential:

```python
import numpy as np
import schrodinger as sch

V = lambda x: 0.1 * x**4            # quartic oscillator
x, E, psi = sch.solve(V, -6, 6, n_states=4)
print(E)
```

## Limitations and next steps

- Hard-wall boundaries: an unbound or very wide state will feel the edge of the grid.
- 1D only. A 2D version (e.g. particle in a 2D box, degeneracies) would need sparse matrices.
- Next I'd like to add the Morse potential and compare its vibrational levels with the harmonic approximation for a real diatomic like HCl.
