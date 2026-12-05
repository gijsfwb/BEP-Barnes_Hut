"""Evaluate relative force and potential energy error as a function of opening angle theta."""

import numpy as np
import matplotlib.pyplot as plt

from nbody.constants import BLACK_HOLE_MASS, G, SOFTENING, FIGURES_OUT_DIR
from nbody.forces import get_accelerations_and_pe_bf, get_accelerations_and_pe_preorder
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds
from nbody.sfc import argsort_and_permute, compute_morton_codes
from nbody.trees import create_quadtree_sfc

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
NUM_BODIES = 1000
THETA_VALUES = np.linspace(0.05, 1.5, 30)


if __name__ == "__main__":
    pos, vel, masses = generate_initial_state(NUM_BODIES, black_hole_mass=BLACK_HOLE_MASS, g_const=G)
    min_x, min_y, size = compute_bounds(pos)

    codes = compute_morton_codes(pos, min_x, min_y, size)
    pos_s, _, masses_s, codes_s, _ = argsort_and_permute(pos, vel, masses, codes)

    a_exact, pe_exact = get_accelerations_and_pe_bf(pos_s, masses_s, G, SOFTENING)
    a_exact_norm = np.linalg.norm(a_exact, axis=1)

    rms_rel_err = []
    max_rel_err = []
    pe_rel_err = []

    for theta in THETA_VALUES:
        tree = create_quadtree_sfc(pos_s, masses_s, codes_s, size, float(theta))
        a_bh, pe_bh = get_accelerations_and_pe_preorder(tree, pos_s, masses_s, G, SOFTENING)
        rel = np.linalg.norm(a_bh - a_exact, axis=1) / a_exact_norm
        rms_rel_err.append(np.sqrt(np.mean(rel ** 2)))
        max_rel_err.append(np.max(rel))
        pe_rel_err.append(abs(pe_bh - pe_exact) / abs(pe_exact))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.semilogy(THETA_VALUES, rms_rel_err, "o-", color="C0", label=r"RMS relative force error")
    ax1.semilogy(THETA_VALUES, max_rel_err, "s--", color="crimson", label=r"Max relative force error")
    ax1.set_xlabel(r"Opening angle $\theta$", fontsize=12)
    ax1.set_ylabel(r"Relative acceleration error", fontsize=12)
    ax1.set_title(rf"Monopole Force Error vs. $\theta$ ($N={NUM_BODIES:,}$)", fontsize=13)
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    ax2.semilogy(THETA_VALUES, pe_rel_err, "^-", color="seagreen", label=r"$|U_{\mathrm{BH}} - U_{\mathrm{exact}}| / |U_{\mathrm{exact}}|$")
    ax2.set_xlabel(r"Opening angle $\theta$", fontsize=12)
    ax2.set_ylabel(r"Relative potential energy error", fontsize=12)
    ax2.set_title(rf"Potential Energy Error vs. $\theta$ ($N={NUM_BODIES:,}$)", fontsize=13)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(FIGURES_OUT_DIR / "benchmark_force_error.pdf", bbox_inches="tight")
    plt.show()
