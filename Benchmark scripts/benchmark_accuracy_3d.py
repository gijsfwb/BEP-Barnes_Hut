import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# Ensure 'Simulation scripts' is on sys.path regardless of working directory
_current_dir = os.path.dirname(os.path.abspath(__file__))
_sim_dir = os.path.join(os.path.dirname(_current_dir), "Simulation scripts")
if os.path.isdir(_sim_dir) and _sim_dir not in sys.path:
    sys.path.insert(0, _sim_dir)
elif os.path.isdir("Simulation scripts") and os.path.abspath("Simulation scripts") not in sys.path:
    sys.path.insert(0, os.path.abspath("Simulation scripts"))

# Import Morton-Optimized Barnes-Hut functions
from barnes_hut_morton_optimized import (
     compute_morton_codes as mo_compute_codes,
    create_quadtree_morton as mo_create_quadtree_morton,
    get_accelerations_and_pe as mo_get_accel_and_pe
)

# Import Original Barnes-Hut (for the startup equivalence check)
from barnes_hut_2 import (
    create_quadtree as bh2_create_quadtree,
    get_accelerations_and_pe as bh2_get_accel_and_pe
)

# Import Brute-Force O(N^2) solver for the exact potential energy diagnostic
from brute_force_1 import (
    get_accelerations_and_pe as bf_get_accel_and_pe
)

# Match thesis figure typography
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'

# Physical & Simulation Parameters
NUM_BODIES = 1000
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0

# Fixed physical time horizon T_TOTAL = NUM_CHECKPOINTS * DIAG_INTERVAL = 0.50 time units
DIAG_INTERVAL = 0.05
NUM_CHECKPOINTS = 10
T_TOTAL = DIAG_INTERVAL * NUM_CHECKPOINTS

# Parameter Grid:
# 1. Opening angle theta (16 values from 0.05 to 1.00)
THETA_VALUES = np.linspace(0.05, 1.00, 16)

# 2. Timestep dt defined via integer substeps per diagnostic interval (DIAG_INTERVAL / m)
#    so every dt lands on the exact same physical checkpoint times t_k.
SUBSTEPS_PER_DIAG = np.array([2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 60, 90], dtype=np.int64)
DT_VALUES = DIAG_INTERVAL / SUBSTEPS_PER_DIAG


def generate_initial_state(num_bodies, seed=42):
    """Generates the central black hole and orbiting stars setup for a given N."""
    np.random.seed(seed)
    positions = np.zeros((num_bodies, 2), dtype=np.float64)
    velocities = np.zeros((num_bodies, 2), dtype=np.float64)
    masses = np.zeros(num_bodies, dtype=np.float64)

    # 1. Central Black Hole
    positions[0] = [50.0, 50.0]
    velocities[0] = [0.0, 0.0]
    masses[0] = BLACK_HOLE_MASS

    # 2. Orbiting Stars
    angles = np.random.uniform(0, 2 * np.pi, num_bodies - 1)
    dists = np.random.uniform(10, 45, num_bodies - 1)

    positions[1:, 0] = 50.0 + np.cos(angles) * dists
    positions[1:, 1] = 50.0 + np.sin(angles) * dists
    masses[1:] = np.random.uniform(0.1, 2.0, num_bodies - 1)

    v_mag = np.sqrt(G * BLACK_HOLE_MASS / dists)
    velocities[1:, 0] = -np.sin(angles) * v_mag
    velocities[1:, 1] = np.cos(angles) * v_mag

    # Balance the Black Hole's initial velocity so net system momentum starts at 0.0
    total_p = np.sum(masses[1:, np.newaxis] * velocities[1:], axis=0)
    velocities[0] = -total_p / BLACK_HOLE_MASS

    return positions, velocities, masses


def compute_exact_energy(positions, velocities, masses):
    """
    Computes exact total mechanical energy E = K + U_exact using the O(N^2)
    direct summation kernel so the energy diagnostic is independent of theta.
    """
    ke = 0.5 * np.sum(masses * np.sum(velocities**2, axis=1))
    _, pe_exact = bf_get_accel_and_pe(positions, masses, G, SOFTENING)
    return ke + pe_exact


def verify_bh2_morton_equivalence(num_bodies=500, theta=0.5):
    """
    Compares barnes_hut_morton_optimized against barnes_hut_2 body-by-body
    using the exact Morton sort permutation.
    """
    pos, vel, masses = generate_initial_state(num_bodies)
    min_x, min_y = np.min(pos, axis=0)
    max_x, max_y = np.max(pos, axis=0)
    size = max(max_x - min_x, max_y - min_y) + 1.0

    # 1. Original barnes_hut_2
    tree_bh2 = bh2_create_quadtree(pos, masses, min_x, min_y, size)
    acc_bh2, pe_bh2 = bh2_get_accel_and_pe(tree_bh2, pos, masses, size, theta, G, SOFTENING)

    # 2. Morton-optimized with explicit permutation tracking
    codes = mo_compute_codes(pos, min_x, min_y, size)
    order = np.argsort(codes)
    pos_m = pos[order]
    masses_m = masses[order]
    codes_m = codes[order]

    tree_mo = mo_create_quadtree_morton(pos_m, masses_m, codes_m, size, theta)
    acc_mo_sorted, pe_mo = mo_get_accel_and_pe(tree_mo, pos_m, masses_m, size, theta, G, SOFTENING)

    # Inverse-permute accelerations back to the original body order
    acc_mo = np.empty_like(acc_mo_sorted)
    acc_mo[order] = acc_mo_sorted

    rel_pe_diff = abs(pe_mo - pe_bh2) / abs(pe_bh2)
    rel_acc_err = np.linalg.norm(acc_mo - acc_bh2, axis=1) / np.linalg.norm(acc_bh2, axis=1)

    print(f"Equivalence check (N={num_bodies}, theta={theta}):")
    print(f"  Relative PE difference            : {rel_pe_diff:.3e}")
    print(f"  Black Hole rel. accel difference  : {rel_acc_err[0]:.3e}")
    print(f"  Median star rel. accel difference : {np.median(rel_acc_err[1:]):.3e}")
    print(f"  Max star rel. accel difference    : {np.max(rel_acc_err[1:]):.3e}\n")


def measure_rms_energy_error(init_pos, init_vel, init_masses, E0, theta, substeps_per_diag):
    """
    Runs barnes_hut_morton_optimized for T_TOTAL physical time and returns the
    RMS relative energy error sampled across NUM_CHECKPOINTS checkpoints.
    """
    pos = init_pos.copy()
    vel = init_vel.copy()
    masses = init_masses.copy()

    dt = DIAG_INTERVAL / substeps_per_diag
    safe_theta = max(theta, 1e-12)
    sq_rel_errors = np.empty(NUM_CHECKPOINTS, dtype=np.float64)

    for k in range(NUM_CHECKPOINTS):
        for _ in range(substeps_per_diag):
            min_x, min_y = np.min(pos, axis=0)
            max_x, max_y = np.max(pos, axis=0)
            size = max(max_x - min_x, max_y - min_y) + 1.0

            codes = mo_compute_codes(pos, min_x, min_y, size)
            order = np.argsort(codes)
            pos = pos[order]
            vel = vel[order]
            masses = masses[order]
            codes = codes[order]

            tree = mo_create_quadtree_morton(pos, masses, codes, size, safe_theta)
            accel, _ = mo_get_accel_and_pe(tree, pos, masses, size, safe_theta, G, SOFTENING)

            # Semi-implicit (symplectic) Euler step
            vel += accel * dt
            pos += vel * dt

        # Evaluate exact energy at physical checkpoint t_k = (k + 1) * DIAG_INTERVAL
        E_k = compute_exact_energy(pos, vel, masses)
        rel_err = (E_k - E0) / E0
        sq_rel_errors[k] = rel_err * rel_err

    return np.sqrt(np.mean(sq_rel_errors))


if __name__ == "__main__":
    # 1. Warm up Numba JIT compilers and run equivalence diagnostics
    print("Warming up Numba JIT functions...")
    verify_bh2_morton_equivalence(num_bodies=64, theta=0.5)
    verify_bh2_morton_equivalence(num_bodies=NUM_BODIES, theta=0.5)

    # 2. Generate reference initial state and compute exact initial energy E(0) once
    init_pos, init_vel, init_masses = generate_initial_state(NUM_BODIES)
    E0 = compute_exact_energy(init_pos, init_vel, init_masses)
    print(f"Initial exact total energy E(0) = {E0:.6e} (N = {NUM_BODIES}, T = {T_TOTAL})")

    # 3. Sweep (theta, dt) parameter grid
    n_theta = len(THETA_VALUES)
    n_dt = len(DT_VALUES)
    error_grid = np.zeros((n_dt, n_theta), dtype=np.float64)

    total_runs = n_theta * n_dt
    t_sweep_start = time.perf_counter()

    print(f"\nRunning 2D accuracy sweep ({n_theta} theta values x {n_dt} dt values = {total_runs} runs)...")
    for i_dt, (dt, m_sub) in enumerate(zip(DT_VALUES, SUBSTEPS_PER_DIAG)):
        t_row_start = time.perf_counter()
        for j_th, theta in enumerate(THETA_VALUES):
            error_grid[i_dt, j_th] = measure_rms_energy_error(
                init_pos, init_vel, init_masses, E0, theta, m_sub
            )

        row_time = time.perf_counter() - t_row_start
        print(
            f"  Completed dt = {dt:.5f} ({m_sub * NUM_CHECKPOINTS:4d} steps) | "
            f"err(theta={THETA_VALUES[0]:.2f}) = {error_grid[i_dt, 0]:.2e}, "
            f"err(theta={THETA_VALUES[-1]:.2f}) = {error_grid[i_dt, -1]:.2e} | "
            f"{row_time:.2f} s"
        )

    print(f"\nSweep finished in {time.perf_counter() - t_sweep_start:.1f} s.")

    # 4. Prepare Meshgrid for 3D Surface and 2D Contour Plots
    THETA_MESH, LOG_DT_MESH = np.meshgrid(THETA_VALUES, np.log10(DT_VALUES))
    LOG_ERR_MESH = np.log10(np.maximum(error_grid, 1e-16))

    fig = plt.figure(figsize=(14.5, 6.0))

    # =========================================================================
    # Left Subplot: 3D Surface Plot of log10(RMS Relative Energy Error)
    # =========================================================================
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')

    surf = ax1.plot_surface(
        THETA_MESH, LOG_DT_MESH, LOG_ERR_MESH,
        cmap=cm.viridis, edgecolor='k', linewidth=0.3, alpha=0.92, antialiased=True
    )

    # Project iso-error contours onto the bottom floor of the 3D plot
    z_min = np.min(LOG_ERR_MESH)
    z_max = np.max(LOG_ERR_MESH)
    z_floor = z_min - 0.15 * (z_max - z_min)
    ax1.contourf(
        THETA_MESH, LOG_DT_MESH, LOG_ERR_MESH,
        zdir='z', offset=z_floor, cmap=cm.viridis, alpha=0.55, levels=14
    )
    ax1.set_zlim(z_floor, z_max)

    ax1.set_xlabel(r'Opening angle $\theta$', fontsize=11, labelpad=8)
    ax1.set_ylabel(r'$\log_{10}(\Delta t)$', fontsize=11, labelpad=8)
    ax1.set_zlabel(r'$\log_{10}(\epsilon_{E,\mathrm{rms}})$', fontsize=11, labelpad=10)
    ax1.set_title(
        rf'3D Physical Accuracy Surface ($N={NUM_BODIES}$, $T={T_TOTAL}$)',
        fontsize=12.5, pad=12
    )
    ax1.view_init(elev=25, azim=-132)
    ax1.set_box_aspect((1.0, 1.0, 0.78))

    # =========================================================================
    # Right Subplot: 2D Contour Map with Iso-Error Lines & MAC Limit
    # =========================================================================
    ax2 = fig.add_subplot(1, 2, 2)

    cf = ax2.contourf(
        THETA_MESH, LOG_DT_MESH, LOG_ERR_MESH,
        levels=18, cmap=cm.viridis
    )
    cs = ax2.contour(
        THETA_MESH, LOG_DT_MESH, LOG_ERR_MESH,
        levels=8, colors='white', linewidths=0.85, alpha=0.9
    )
    # Format contour labels as clean log10 values (e.g. -4.80, -4.20) to avoid superscript crowding
    ax2.clabel(cs, inline=True, fontsize=9, fmt='%.2f')

    # Mark the Salmon & Warren (1994) 2D corner-CoM divergence boundary theta = 1/sqrt(2)
    theta_crit = 1.0 / np.sqrt(2.0)
    ax2.axvline(
        theta_crit, color='crimson', linestyle='--', linewidth=1.5,
        label=r'Self-acceptance limit $\theta = 1/\sqrt{2} \approx 0.71$'
    )

    cbar = fig.colorbar(cf, ax=ax2, pad=0.03)
    cbar.set_label(r'RMS Relative Energy Error $\log_{10}(\epsilon_{E,\mathrm{rms}})$', fontsize=11)

    ax2.set_xlabel(r'Opening angle $\theta$', fontsize=12)
    ax2.set_ylabel(r'Timestep $\log_{10}(\Delta t)$', fontsize=12)
    ax2.set_title(r'Iso-Error Contours in $(\theta, \Delta t)$ Space', fontsize=12.5)
    ax2.grid(True, linestyle='--', alpha=0.35, color='white')
    ax2.legend(loc='lower left', fontsize=9.5, framealpha=0.88)

    plt.tight_layout()
    # pad_inches=0.25 prevents bbox_inches='tight' from clipping the 3D z-axis label
    plt.savefig('benchmark_accuracy_3d.pdf', bbox_inches='tight', pad_inches=0.25)
    plt.show()