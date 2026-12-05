"""3D accuracy surface: RMS relative total energy drift over (theta, dt) using exact BF potential energy."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

from nbody.constants import G, SOFTENING, FIGURES_OUT_DIR
from nbody.forces import (
    get_accelerations_and_pe_bf,
    get_accelerations_and_pe_bh2,
    get_accelerations_and_pe_preorder,
)
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, compute_kinetic_energy, step_symplectic_euler
from nbody.sfc import argsort_and_permute, compute_morton_codes, sort_bodies_by_morton
from nbody.trees import create_quadtree_bh2, create_quadtree_sfc

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
NUM_BODIES = 500
K_DIAG = 10
DIAG_INTERVAL = 0.05  # Total duration T = K_DIAG * DIAG_INTERVAL = 0.50
SUBSTEPS_PER_DIAG = np.array([2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 60, 90], dtype=np.int64)
DT_VALUES = DIAG_INTERVAL / SUBSTEPS_PER_DIAG
THETA_VALUES = np.linspace(0.05, 1.0, 12)


def measure_rms_energy_drift(base_pos, base_vel, base_masses, theta, substeps):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    dt = DIAG_INTERVAL / substeps

    ke0 = compute_kinetic_energy(vel, masses)
    _, pe0 = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
    e0 = ke0 + pe0

    rel_drifts = np.empty(K_DIAG, dtype=np.float64)
    for k in range(K_DIAG):
        for _ in range(substeps):
            min_x, min_y, size = compute_bounds(pos)
            pos, vel, masses, codes = sort_bodies_by_morton(pos, vel, masses, min_x, min_y, size)
            tree = create_quadtree_sfc(pos, masses, codes, size, float(theta))
            accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
            step_symplectic_euler(pos, vel, accel, dt)

        ke = compute_kinetic_energy(vel, masses)
        _, pe = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
        rel_drifts[k] = abs((ke + pe) - e0) / abs(e0)

    return float(np.sqrt(np.mean(rel_drifts ** 2)))


if __name__ == "__main__":
    base_pos, base_vel, base_masses = generate_initial_state(NUM_BODIES)

    min_x, min_y, size = compute_bounds(base_pos)
    t_bh2 = create_quadtree_bh2(base_pos, base_masses, min_x, min_y, size)
    a_bh2, pe_bh2 = get_accelerations_and_pe_bh2(t_bh2, base_pos, base_masses, size, 0.5, G, SOFTENING)

    codes = compute_morton_codes(base_pos, min_x, min_y, size)
    p_m, _, m_m, c_m, order = argsort_and_permute(base_pos, base_vel, base_masses, codes)
    t_m = create_quadtree_sfc(p_m, m_m, c_m, size, 0.5)
    a_m_s, pe_m = get_accelerations_and_pe_preorder(t_m, p_m, m_m, G, SOFTENING)
    a_m = np.empty_like(a_m_s)
    a_m[order] = a_m_s

    rel_a = np.max(np.linalg.norm(a_m - a_bh2, axis=1) / np.linalg.norm(a_bh2, axis=1))
    rel_pe = abs(pe_m - pe_bh2) / abs(pe_bh2)
    print(f"BH2 vs Morton-Optimized check: max rel dA={rel_a:.2e}, rel dU={rel_pe:.2e}")

    Z = np.empty((len(DT_VALUES), len(THETA_VALUES)), dtype=np.float64)
    for i, m_sub in enumerate(SUBSTEPS_PER_DIAG):
        for j, th in enumerate(THETA_VALUES):
            Z[i, j] = measure_rms_energy_drift(base_pos, base_vel, base_masses, th, int(m_sub))
        print(f"Completed dt={DT_VALUES[i]:.5f} (substeps={m_sub})")

    log_Z = np.log10(np.maximum(Z, 1e-16))
    TH, LOG_DT = np.meshgrid(THETA_VALUES, np.log10(DT_VALUES))

    fig = plt.figure(figsize=(13, 5.5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(TH, LOG_DT, log_Z, cmap=cm.viridis, edgecolor="none", alpha=0.92)
    ax1.set_xlabel(r"Opening angle $\theta$", fontsize=11)
    ax1.set_ylabel(r"$\log_{10}(\Delta t)$", fontsize=11)
    ax1.set_zlabel(r"$\log_{10}(\epsilon_{E,\mathrm{rms}})$", fontsize=11)
    ax1.set_title(rf"Energy Drift Surface ($N={NUM_BODIES}$)", fontsize=12)

    ax2 = fig.add_subplot(1, 2, 2)
    cf = ax2.contourf(TH, LOG_DT, log_Z, levels=18, cmap=cm.viridis)
    cs = ax2.contour(TH, LOG_DT, log_Z, levels=10, colors="white", linewidths=0.7, alpha=0.8)
    ax2.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    fig.colorbar(cf, ax=ax2, label=r"$\log_{10}(\epsilon_{E,\mathrm{rms}})$")
    ax2.set_xlabel(r"Opening angle $\theta$", fontsize=11)
    ax2.set_ylabel(r"$\log_{10}(\Delta t)$", fontsize=11)
    ax2.set_title(r"Iso-Error Contours", fontsize=12)

    plt.tight_layout()
    plt.savefig(FIGURES_OUT_DIR / "benchmark_accuracy_3d.pdf", bbox_inches="tight")
    plt.show()
