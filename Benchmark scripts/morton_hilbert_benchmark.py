import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

# Ensure 'Simulation scripts' is on sys.path regardless of working directory
_current_dir = os.path.dirname(os.path.abspath(__file__))
_candidate_sim_dirs = [
    os.path.join(os.path.dirname(_current_dir), "Simulation scripts"),
    os.path.join(_current_dir, "Simulation scripts"),
    os.path.abspath("Simulation scripts"),
]
for _sim_dir in _candidate_sim_dirs:
    if os.path.isdir(_sim_dir) and _sim_dir not in sys.path:
        sys.path.insert(0, _sim_dir)
        break

# 1. Baseline: Original Flat-Array Barnes-Hut (no space-filling curve)
from barnes_hut_2 import (
    create_quadtree as bh2_create_quadtree,
    get_accelerations_and_pe as bh2_get_accel_and_pe,
)

# 2. Morton-Optimized Barnes-Hut (Z-order pre-order tree + skip-pointer traversal)
from barnes_hut_morton_optimized import (
    compute_morton_codes as mo_compute_codes,
    sort_bodies_by_morton as mo_sort_bodies,
    create_quadtree_morton as mo_create_quadtree,
    get_accelerations_and_pe as mo_get_accel_and_pe,
)

# 3. Hilbert-Optimized Barnes-Hut (Hilbert pre-order tree + skip-pointer traversal)
from barnes_hut_hilbert_optimized import (
    compute_hilbert_codes as ho_compute_codes,
    sort_bodies_by_hilbert as ho_sort_bodies,
    create_quadtree_hilbert as ho_create_quadtree,
    get_accelerations_and_pe as ho_get_accel_and_pe,
)

# Match thesis figure typography (Computer Modern serif)
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"

# Benchmark Parameters
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 25000, 50000, 100000]
STEPS_PER_N = 5
THETA = 0.5
DT = 0.01
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0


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

    # Zero net system momentum
    total_p = np.sum(masses[1:, np.newaxis] * velocities[1:], axis=0)
    velocities[0] = -total_p / BLACK_HOLE_MASS

    return positions, velocities, masses


def verify_physical_equivalence(num_bodies=500, theta=THETA):
    """
    Verifies that barnes_hut_morton_optimized and barnes_hut_hilbert_optimized
    produce accelerations and potential energies identical to barnes_hut_2
    (up to floating-point associativity ~1e-15).
    """
    pos, _, masses = generate_initial_state(num_bodies)
    min_x, min_y = np.min(pos, axis=0)
    max_x, max_y = np.max(pos, axis=0)
    size = max(max_x - min_x, max_y - min_y) + 1.0

    # Baseline (barnes_hut_2)
    tree_bh2 = bh2_create_quadtree(pos, masses, min_x, min_y, size)
    acc_bh2, pe_bh2 = bh2_get_accel_and_pe(tree_bh2, pos, masses, size, theta, G, SOFTENING)
    acc_mag = np.linalg.norm(acc_bh2, axis=1)

    # Morton-optimized (un-permuted back to original body order)
    m_codes = mo_compute_codes(pos, min_x, min_y, size)
    m_order = np.argsort(m_codes)
    tree_mo = mo_create_quadtree(pos[m_order], masses[m_order], m_codes[m_order], size, theta)
    acc_mo_s, pe_mo = mo_get_accel_and_pe(
        tree_mo, pos[m_order], masses[m_order], size, theta, G, SOFTENING
    )
    acc_mo = np.empty_like(acc_mo_s)
    acc_mo[m_order] = acc_mo_s

    # Hilbert-optimized (un-permuted back to original body order)
    h_codes = ho_compute_codes(pos, min_x, min_y, size)
    h_order = np.argsort(h_codes)
    tree_ho = ho_create_quadtree(pos[h_order], masses[h_order], h_codes[h_order], size, theta)
    acc_ho_s, pe_ho = ho_get_accel_and_pe(
        tree_ho, pos[h_order], masses[h_order], size, theta, G, SOFTENING
    )
    acc_ho = np.empty_like(acc_ho_s)
    acc_ho[h_order] = acc_ho_s

    max_rel_mo = np.max(np.linalg.norm(acc_mo - acc_bh2, axis=1) / acc_mag)
    max_rel_ho = np.max(np.linalg.norm(acc_ho - acc_bh2, axis=1) / acc_mag)
    max_rel_mh = np.max(np.linalg.norm(acc_ho - acc_mo, axis=1) / acc_mag)
    pe_rel_mo = abs(pe_mo - pe_bh2) / abs(pe_bh2)
    pe_rel_ho = abs(pe_ho - pe_bh2) / abs(pe_bh2)

    print(f"Equivalence check (N = {num_bodies}, theta = {theta}):")
    print(f"  Morton  vs BH2     -> max rel accel diff: {max_rel_mo:.3e} | rel PE diff: {pe_rel_mo:.3e}")
    print(f"  Hilbert vs BH2     -> max rel accel diff: {max_rel_ho:.3e} | rel PE diff: {pe_rel_ho:.3e}")
    print(f"  Hilbert vs Morton  -> max rel accel diff: {max_rel_mh:.3e}")


def benchmark_bh2_original(num_bodies, steps):
    """Baseline: barnes_hut_2.py (no space-filling curve sorting)."""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        tree = bh2_create_quadtree(pos, masses, min_x, min_y, size)
        accel, _ = bh2_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


def benchmark_morton_optimized(num_bodies, steps):
    """Morton Z-order: barnes_hut_morton_optimized.py."""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        pos, vel, masses, codes = mo_sort_bodies(pos, vel, masses, min_x, min_y, size)
        tree = mo_create_quadtree(pos, masses, codes, size, THETA)
        accel, _ = mo_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


def benchmark_hilbert_optimized(num_bodies, steps):
    """Hilbert curve: barnes_hut_hilbert_optimized.py."""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        pos, vel, masses, codes = ho_sort_bodies(pos, vel, masses, min_x, min_y, size)
        tree = ho_create_quadtree(pos, masses, codes, size, THETA)
        accel, _ = ho_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


if __name__ == "__main__":
    # 1. Warm up all Numba JIT compilers so compilation time is excluded
    print("Warming up Numba JIT functions across all 3 implementations...")
    _ = benchmark_bh2_original(16, steps=1)
    _ = benchmark_morton_optimized(16, steps=1)
    _ = benchmark_hilbert_optimized(16, steps=1)

    # 2. Verify all three implementations compute the same physics
    verify_physical_equivalence(num_bodies=500, theta=THETA)

    bh2_times = []
    mo_times = []
    ho_times = []

    print(f"\nRunning benchmark ({STEPS_PER_N} steps per N, theta={THETA}):")
    header = (
        f"{'N':>7} | {'BH2 Orig (ms)':>13} | {'Morton Opt (ms)':>15} | "
        f"{'Hilbert Opt (ms)':>16} | {'Morton / BH2':>12} | "
        f"{'Hilbert / BH2':>13} | {'Hilbert / Morton':>16}"
    )
    print(header)
    print("-" * len(header))

    for n in N_VALUES:
        t_bh2 = benchmark_bh2_original(n, STEPS_PER_N) * 1e3
        t_mo = benchmark_morton_optimized(n, STEPS_PER_N) * 1e3
        t_ho = benchmark_hilbert_optimized(n, STEPS_PER_N) * 1e3

        bh2_times.append(t_bh2)
        mo_times.append(t_mo)
        ho_times.append(t_ho)

        speedup_mo = t_bh2 / t_mo
        speedup_ho = t_bh2 / t_ho
        ratio_hm = t_ho / t_mo

        print(
            f"{n:7d} | {t_bh2:13.3f} | {t_mo:15.3f} | "
            f"{t_ho:16.3f} | {speedup_mo:11.2f}x | "
            f"{speedup_ho:12.2f}x | {ratio_hm:15.3f}x"
        )

    N_arr = np.array(N_VALUES, dtype=np.float64)
    bh2_arr = np.array(bh2_times)
    mo_arr = np.array(mo_times)
    ho_arr = np.array(ho_times)

    # =========================================================================
    # FIGURE 1: Execution Time Scaling (Linear and Log-Log)
    # =========================================================================
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Left Subplot: Linear Scale
    ax1.plot(N_arr, bh2_arr, "o-", color="crimson", label=rf"Original Barnes-Hut ($\theta={THETA}$)")
    ax1.plot(N_arr, mo_arr, "s-", color="C0", label=r"Morton Z-Order Pre-Order + Skip")
    ax1.plot(N_arr, ho_arr, "^-", color="seagreen", label=r"Hilbert Curve Pre-Order + Skip")
    ax1.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax1.set_ylabel(r"Average time per step (ms)", fontsize=12)
    ax1.set_title(r"Execution Time per Timestep (Linear Scale)", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    # Right Subplot: Log-Log Scale with Asymptotic Reference Slope
    ax2.loglog(N_arr, bh2_arr, "o-", color="crimson", label=r"Original Barnes-Hut")
    ax2.loglog(N_arr, mo_arr, "s-", color="C0", label=r"Morton Z-Order Pre-Order + Skip")
    ax2.loglog(N_arr, ho_arr, "^-", color="seagreen", label=r"Hilbert Curve Pre-Order + Skip")

    ref_nlogn = bh2_arr[-1] * (N_arr * np.log2(N_arr)) / (N_arr[-1] * np.log2(N_arr[-1]))
    ax2.loglog(N_arr, ref_nlogn, "--", color="black", alpha=0.5, label=r"$\propto N \log N$ reference")

    ax2.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax2.set_ylabel(r"Average time per step (ms)", fontsize=12)
    ax2.set_title(r"Asymptotic Scaling (Log-Log Scale)", fontsize=13)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    fig1.savefig("morton_hilbert_scaling.pdf", bbox_inches="tight")

    # =========================================================================
    # FIGURE 2: Speedup over Original BH2 & Direct Morton vs. Hilbert Ratio
    # =========================================================================
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left Subplot: Speedup relative to barnes_hut_2
    ax3.semilogx(N_arr, bh2_arr / mo_arr, "s-", color="C0", label=r"Morton Optimized vs. Original BH2")
    ax3.semilogx(N_arr, bh2_arr / ho_arr, "^-", color="seagreen", label=r"Hilbert Optimized vs. Original BH2")
    ax3.axhline(1.0, color="crimson", linestyle="--", alpha=0.6, label=r"Original BH2 baseline ($1.0\times$)")
    ax3.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax3.set_ylabel(r"Speedup ($T_{\mathrm{BH2}} / T_{\mathrm{SFC}}$)", fontsize=12)
    ax3.set_title(rf"Speedup Over Original Barnes-Hut ($\theta={THETA}$)", fontsize=13)
    ax3.grid(True, which="both", linestyle="--", alpha=0.5)
    ax3.legend(fontsize=10)

    # Right Subplot: Direct Speedup of Hilbert relative to Morton (T_Morton / T_Hilbert)
    rel_speedup = mo_arr / ho_arr
    ax4.semilogx(N_arr, rel_speedup, "D-", color="purple", label=r"$T_{\mathrm{Morton}} / T_{\mathrm{Hilbert}}$")
    ax4.axhline(1.0, color="black", linestyle="--", alpha=0.6, label=r"Parity ($1.0\times$)")
    ax4.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax4.set_ylabel(r"Relative Speedup ($T_{\mathrm{Morton}} / T_{\mathrm{Hilbert}}$)", fontsize=12)
    ax4.set_title(r"Direct Comparison: Hilbert vs. Morton ($>1$: Hilbert faster)", fontsize=13)
    ax4.grid(True, which="both", linestyle="--", alpha=0.5)
    ax4.legend(fontsize=10)

    plt.tight_layout()
    fig2.savefig("morton_hilbert_speedup.pdf", bbox_inches="tight")

    plt.show()