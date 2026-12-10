"""Makes the figures and the numbers quoted in the README."""

import numpy as np
import matplotlib.pyplot as plt

import schrodinger as sch

plt.rcParams.update({"font.size": 10, "figure.dpi": 130})


def plot_states(ax, x, V, E, psi, title, scale=0.4, vmax=None):
    ax.plot(x, V, color="k", lw=1.2)
    for k, e in enumerate(E):
        ax.axhline(e, color="0.8", lw=0.6, zorder=0)
        ax.plot(x, e + scale * psi[:, k], lw=1.3, label=f"n={k}")
    ax.set_title(title)
    ax.set_xlabel("x")
    if vmax is not None:
        ax.set_ylim(V.min() - 0.5, vmax)


def main():
    # 1. particle in a box, L = 1
    L = 1.0
    x, E, psi = sch.solve(sch.infinite_well, 0, L, n_points=2000, n_states=5)
    print("Particle in a box (L = 1)")
    print(" n   numerical     exact       rel. error")
    for n, e in enumerate(E, start=1):
        ex = sch.box_energy(n, L)
        print(f" {n}  {e:10.5f}  {ex:10.5f}  {abs(e-ex)/ex:.1e}")

    # 2. harmonic oscillator
    xh, Eh, psih = sch.solve(sch.harmonic(1.0), -8, 8, n_points=2000, n_states=5)
    print("\nHarmonic oscillator (omega = 1)")
    for n, e in enumerate(Eh):
        print(f" n={n}  E={e:.5f}  exact={sch.ho_energy(n):.5f}")

    # 3. double well -> tunnelling splitting
    xd, Ed, psid = sch.solve(sch.double_well(1.0, 8.0), -2.5, 2.5, n_points=2000, n_states=4)
    print("\nDouble well (a=1, barrier=8)")
    print(f" E0={Ed[0]:.4f}  E1={Ed[1]:.4f}  splitting={Ed[1]-Ed[0]:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    plot_states(axes[0], x, np.zeros_like(x), E[:4], psi[:, :4], "Infinite well", scale=8)
    plot_states(axes[1], xh, sch.harmonic(1.0)(xh), Eh[:4], psih[:, :4],
                "Harmonic oscillator", scale=0.8, vmax=5)
    axes[1].set_xlim(-5, 5)
    plot_states(axes[2], xd, sch.double_well(1.0, 8.0)(xd), Ed[:3], psid[:, :3],
                "Double well (barrier = 8)", scale=0.6, vmax=11)
    axes[0].set_ylabel("Energy  /  psi (shifted)")
    fig.tight_layout()
    fig.savefig("figures/states.png")

    # 4. convergence: error in box ground state vs grid size
    Ns = [50, 100, 200, 400, 800, 1600, 3200]
    errs = []
    for N in Ns:
        _, e, _ = sch.solve(sch.infinite_well, 0, L, n_points=N, n_states=1)
        errs.append(abs(e[0] - sch.box_energy(1, L)) / sch.box_energy(1, L))
    slope = np.polyfit(np.log(Ns), np.log(errs), 1)[0]
    print(f"\nConvergence slope (log err vs log N): {slope:.2f}  (expected -2)")

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.loglog(Ns, errs, "o-")
    ax.set_xlabel("grid points N")
    ax.set_ylabel("relative error in E1")
    ax.set_title(f"Box ground state, slope = {slope:.2f}")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/convergence.png")

    # 5. double well: how splitting changes with barrier height
    barriers = np.linspace(1, 10, 19)
    split = []
    for b in barriers:
        _, e, _ = sch.solve(sch.double_well(1.0, b), -2.5, 2.5, n_points=1500, n_states=2)
        split.append(e[1] - e[0])
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.semilogy(barriers, split, "o-")
    ax.set_xlabel("barrier height b")
    ax.set_ylabel("E1 - E0")
    ax.set_title("Tunnelling splitting")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/splitting.png")


if __name__ == "__main__":
    main()
