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
NUM_TRIALS = 60              # Multiple of 6 visits every execution-order permutation equally
TARGET_TRIAL_TIME_S = 0.2  # Target duration per trial per solver (controls dynamic steps)
MIN_STEPS = 5
MAX_STEPS = 200

THETA = 0.5
DT = 0.01
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0

# All 6 execution orders so thermal / Turbo-Boost drift is balanced across solvers
TRIAL_ORDERS = [
    ("bh2", "morton", "hilbert"),
    ("morton", "hilbert", "bh2"),
    ("hilbert", "bh2", "morton"),
    ("bh2", "hilbert", "morton"),
    ("hilbert", "morton", "bh2"),
    ("morton", "bh2", "hilbert"),
]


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


def benchmark_bh2_original(base_pos, base_vel, base_masses, steps):
    """Baseline: barnes_hut_2.py. Returns (total_s_per_step, traversal_s_per_step)."""
    pos = base_pos.copy()
    vel = base_vel.copy()
    masses = base_masses.copy()

    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        tree = bh2_create_quadtree(pos, masses, min_x, min_y, size)

        t_tr0 = time.perf_counter()
        accel, _ = bh2_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0

        vel += accel * DT
        pos += vel * DT
    t_total = time.perf_counter() - t_start

    return t_total / steps, t_trav / steps


def benchmark_morton_optimized(base_pos, base_vel, base_masses, steps):
    """Morton Z-order: barnes_hut_morton_optimized.py. Returns (total_s, trav_s) per step."""
    pos = base_pos.copy()
    vel = base_vel.copy()
    masses = base_masses.copy()

    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        pos, vel, masses, codes = mo_sort_bodies(pos, vel, masses, min_x, min_y, size)
        tree = mo_create_quadtree(pos, masses, codes, size, THETA)

        t_tr0 = time.perf_counter()
        accel, _ = mo_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0

        vel += accel * DT
        pos += vel * DT
    t_total = time.perf_counter() - t_start

    return t_total / steps, t_trav / steps


def benchmark_hilbert_optimized(base_pos, base_vel, base_masses, steps):
    """Hilbert curve: barnes_hut_hilbert_optimized.py. Returns (total_s, trav_s) per step."""
    pos = base_pos.copy()
    vel = base_vel.copy()
    masses = base_masses.copy()

    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        pos, vel, masses, codes = ho_sort_bodies(pos, vel, masses, min_x, min_y, size)
        tree = ho_create_quadtree(pos, masses, codes, size, THETA)

        t_tr0 = time.perf_counter()
        accel, _ = ho_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0

        vel += accel * DT
        pos += vel * DT
    t_total = time.perf_counter() - t_start

    return t_total / steps, t_trav / steps


def choose_dynamic_steps(base_pos, base_vel, base_masses):
    """
    Estimates per-step runtime using a single pilot step of Morton-optimized BH
    and scales the step count so each trial lasts ~TARGET_TRIAL_TIME_S.
    """
    t_pilot, _ = benchmark_morton_optimized(base_pos, base_vel, base_masses, steps=1)
    est_steps = int(round(TARGET_TRIAL_TIME_S / max(t_pilot, 1e-9)))
    return int(np.clip(est_steps, MIN_STEPS, MAX_STEPS))


def median_and_iqr(arr, axis=1):
    """Returns (median, q25, q75) along the given axis."""
    q25, med, q75 = np.percentile(arr, [25, 50, 75], axis=axis)
    return med, q25, q75


if __name__ == "__main__":
    # 1. Warm up all Numba JIT compilers so compilation time is excluded
    print("Warming up Numba JIT functions across all 3 implementations...")
    w_pos, w_vel, w_masses = generate_initial_state(16)
    _ = benchmark_bh2_original(w_pos, w_vel, w_masses, steps=1)
    _ = benchmark_morton_optimized(w_pos, w_vel, w_masses, steps=1)
    _ = benchmark_hilbert_optimized(w_pos, w_vel, w_masses, steps=1)

    # 2. Verify all three implementations compute the same physics
    verify_physical_equivalence(num_bodies=500, theta=THETA)

    solvers = {
        "bh2": benchmark_bh2_original,
        "morton": benchmark_morton_optimized,
        "hilbert": benchmark_hilbert_optimized,
    }

    n_count = len(N_VALUES)
    tot_ms = {k: np.empty((n_count, NUM_TRIALS), dtype=np.float64) for k in solvers}
    trav_ms = {k: np.empty((n_count, NUM_TRIALS), dtype=np.float64) for k in solvers}
    steps_used = np.empty(n_count, dtype=np.int64)

    print(
        f"\nRunning benchmark ({NUM_TRIALS} interleaved trials per N, "
        f"target={TARGET_TRIAL_TIME_S * 1e3:.0f} ms/trial, theta={THETA}):"
    )
    header = (
        f"{'N':>7} | {'Steps':>5} | {'BH2 Med (ms)':>12} | {'Morton Med (ms)':>15} | "
        f"{'Hilbert Med (ms)':>16} | {'M/H Total':>9} | {'M/H Trav':>8}"
    )
    print(header)
    print("-" * len(header))

    for i, n in enumerate(N_VALUES):
        base_pos, base_vel, base_masses = generate_initial_state(n)
        steps = choose_dynamic_steps(base_pos, base_vel, base_masses)
        steps_used[i] = steps

        for trial in range(NUM_TRIALS):
            order = TRIAL_ORDERS[trial % len(TRIAL_ORDERS)]
            for key in order:
                t_tot, t_tr = solvers[key](base_pos, base_vel, base_masses, steps)
                tot_ms[key][i, trial] = t_tot * 1e3
                trav_ms[key][i, trial] = t_tr * 1e3

        med_bh2 = np.median(tot_ms["bh2"][i])
        med_mo = np.median(tot_ms["morton"][i])
        med_ho = np.median(tot_ms["hilbert"][i])
        med_ratio_tot = np.median(tot_ms["morton"][i] / tot_ms["hilbert"][i])
        med_ratio_trav = np.median(trav_ms["morton"][i] / trav_ms["hilbert"][i])

        print(
            f"{n:7d} | {steps:5d} | {med_bh2:12.3f} | {med_mo:15.3f} | "
            f"{med_ho:16.3f} | {med_ratio_tot:8.3f}x | {med_ratio_trav:7.3f}x"
        )

    N_arr = np.array(N_VALUES, dtype=np.float64)

    bh2_med, bh2_q25, bh2_q75 = median_and_iqr(tot_ms["bh2"])
    mo_med, mo_q25, mo_q75 = median_and_iqr(tot_ms["morton"])
    ho_med, ho_q25, ho_q75 = median_and_iqr(tot_ms["hilbert"])

    # Paired per-trial speedup distributions
    sp_mo_med, sp_mo_q25, sp_mo_q75 = median_and_iqr(tot_ms["bh2"] / tot_ms["morton"])
    sp_ho_med, sp_ho_q25, sp_ho_q75 = median_and_iqr(tot_ms["bh2"] / tot_ms["hilbert"])

    hm_tot_med, hm_tot_q25, hm_tot_q75 = median_and_iqr(tot_ms["morton"] / tot_ms["hilbert"])
    hm_tr_med, hm_tr_q25, hm_tr_q75 = median_and_iqr(trav_ms["morton"] / trav_ms["hilbert"])

    # =========================================================================
    # FIGURE 1: Execution Time Scaling (Linear and Log-Log, Median + IQR)
    # =========================================================================
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Left Subplot: Linear Scale
    ax1.plot(N_arr, bh2_med, "o-", color="crimson", label=rf"Original Barnes-Hut ($\theta={THETA}$)")
    ax1.fill_between(N_arr, bh2_q25, bh2_q75, color="crimson", alpha=0.18)

    ax1.plot(N_arr, mo_med, "s-", color="C0", label=r"Morton Z-Order Pre-Order + Skip")
    ax1.fill_between(N_arr, mo_q25, mo_q75, color="C0", alpha=0.18)

    ax1.plot(N_arr, ho_med, "^-", color="seagreen", label=r"Hilbert Curve Pre-Order + Skip")
    ax1.fill_between(N_arr, ho_q25, ho_q75, color="seagreen", alpha=0.18)

    ax1.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax1.set_ylabel(r"Median time per step (ms)", fontsize=12)
    ax1.set_title(rf"Execution Time per Timestep (Linear, {NUM_TRIALS} trials, IQR)", fontsize=12.5)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    # Right Subplot: Log-Log Scale with Asymptotic Reference Slope
    ax2.loglog(N_arr, bh2_med, "o-", color="crimson", label=r"Original Barnes-Hut")
    ax2.fill_between(N_arr, bh2_q25, bh2_q75, color="crimson", alpha=0.18)

    ax2.loglog(N_arr, mo_med, "s-", color="C0", label=r"Morton Z-Order Pre-Order + Skip")
    ax2.fill_between(N_arr, mo_q25, mo_q75, color="C0", alpha=0.18)

    ax2.loglog(N_arr, ho_med, "^-", color="seagreen", label=r"Hilbert Curve Pre-Order + Skip")
    ax2.fill_between(N_arr, ho_q25, ho_q75, color="seagreen", alpha=0.18)

    ref_nlogn = bh2_med[-1] * (N_arr * np.log2(N_arr)) / (N_arr[-1] * np.log2(N_arr[-1]))
    ax2.loglog(N_arr, ref_nlogn, "--", color="black", alpha=0.5, label=r"$\propto N \log N$ reference")

    ax2.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax2.set_ylabel(r"Median time per step (ms)", fontsize=12)
    ax2.set_title(r"Asymptotic Scaling (Log-Log Scale)", fontsize=12.5)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    fig1.savefig("morton_hilbert_scaling.pdf", bbox_inches="tight")

    # =========================================================================
    # FIGURE 2: Speedup over Original BH2 & Direct Morton vs. Hilbert Ratio
    # =========================================================================
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left Subplot: Speedup relative to barnes_hut_2 (paired median + IQR)
    ax3.semilogx(N_arr, sp_mo_med, "s-", color="C0", label=r"Morton Optimized vs. Original BH2")
    ax3.fill_between(N_arr, sp_mo_q25, sp_mo_q75, color="C0", alpha=0.18)

    ax3.semilogx(N_arr, sp_ho_med, "^-", color="seagreen", label=r"Hilbert Optimized vs. Original BH2")
    ax3.fill_between(N_arr, sp_ho_q25, sp_ho_q75, color="seagreen", alpha=0.18)

    ax3.axhline(1.0, color="crimson", linestyle="--", alpha=0.6, label=r"Original BH2 baseline ($1.0\times$)")
    ax3.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax3.set_ylabel(r"Speedup ($T_{\mathrm{BH2}} / T_{\mathrm{SFC}}$)", fontsize=12)
    ax3.set_title(rf"Speedup Over Original Barnes-Hut ($\theta={THETA}$, IQR)", fontsize=12.5)
    ax3.grid(True, which="both", linestyle="--", alpha=0.5)
    ax3.legend(fontsize=10)

    # Right Subplot: Direct Morton / Hilbert ratio (Full Step vs. Traversal Only)
    ax4.semilogx(N_arr, hm_tot_med, "D-", color="purple", label=r"Full timestep ($T_{\mathrm{Morton}} / T_{\mathrm{Hilbert}}$)")
    ax4.fill_between(N_arr, hm_tot_q25, hm_tot_q75, color="purple", alpha=0.16)

    ax4.semilogx(N_arr, hm_tr_med, "o--", color="darkorange", label=r"Traversal only ($T_{\mathrm{Morton}} / T_{\mathrm{Hilbert}}$)")
    ax4.fill_between(N_arr, hm_tr_q25, hm_tr_q75, color="darkorange", alpha=0.16)

    ax4.axhline(1.0, color="black", linestyle="--", alpha=0.6, label=r"Parity ($1.0\times$)")
    ax4.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax4.set_ylabel(r"Relative Speedup ($T_{\mathrm{Morton}} / T_{\mathrm{Hilbert}}$)", fontsize=12)
    ax4.set_title(r"Direct Comparison: Hilbert vs. Morton ($>1$: Hilbert faster)", fontsize=12.5)
    ax4.grid(True, which="both", linestyle="--", alpha=0.5)
    ax4.legend(fontsize=9.5)

    plt.tight_layout()
    fig2.savefig("morton_hilbert_speedup.pdf", bbox_inches="tight")

    plt.show()