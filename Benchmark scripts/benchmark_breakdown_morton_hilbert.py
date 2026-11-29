import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from numba import njit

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
    create_quadtree_morton as mo_create_quadtree,
    get_accelerations_and_pe as mo_get_accel_and_pe,
)

# 3. Hilbert-Optimized Barnes-Hut (Hilbert pre-order tree + skip-pointer traversal)
from barnes_hut_hilbert_optimized import (
    compute_hilbert_codes as ho_compute_codes,
    create_quadtree_hilbert as ho_create_quadtree,
    get_accelerations_and_pe as ho_get_accel_and_pe,
)

# Match thesis figure typography (Computer Modern serif)
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"

# Benchmark Parameters
N_VALUES = [1000, 10000, 50000, 100000]
NUM_TRIALS = 6              # Multiple of 6 balances all 3! execution orders
TARGET_TRIAL_TIME_S = 0.2   # Target duration per trial per solver (dynamic steps)
MIN_STEPS = 5
MAX_STEPS = 200

THETA = 0.5
DT = 0.01
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0

# All 6 execution orders so thermal / Turbo-Boost drift is balanced across solvers
TRIAL_ORDERS = [
    ("original", "morton", "hilbert"),
    ("morton", "hilbert", "original"),
    ("hilbert", "original", "morton"),
    ("original", "hilbert", "morton"),
    ("hilbert", "morton", "original"),
    ("morton", "original", "hilbert"),
]


@njit
def argsort_and_permute(positions, velocities, masses, codes):
    """
    Separates sorting + memory permutation from SFC code computation
    so indexing and sorting can be timed independently.
    """
    order = np.argsort(codes)
    return positions[order], velocities[order], masses[order], codes[order]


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


def profile_original(base_pos, base_vel, base_masses, steps):
    """Profiles barnes_hut_2.py into [sfc_idx, sort, tree_build, traversal, other] in ms."""
    pos = base_pos.copy()
    vel = base_vel.copy()
    masses = base_masses.copy()

    t_sfc = 0.0
    t_sort = 0.0
    t_build = 0.0
    t_trav = 0.0
    t_other = 0.0

    for _ in range(steps):
        t0 = time.perf_counter()
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0
        t1 = time.perf_counter()
        t_other += t1 - t0

        tree = bh2_create_quadtree(pos, masses, min_x, min_y, size)
        t2 = time.perf_counter()
        t_build += t2 - t1

        accel, _ = bh2_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t3 = time.perf_counter()
        t_trav += t3 - t2

        vel += accel * DT
        pos += vel * DT
        t4 = time.perf_counter()
        t_other += t4 - t3

    scale = 1e3 / steps
    return np.array([t_sfc, t_sort, t_build, t_trav, t_other]) * scale


def profile_morton_optimized(base_pos, base_vel, base_masses, steps):
    """Profiles barnes_hut_morton_optimized.py into [sfc_idx, sort, tree_build, traversal, other] in ms."""
    pos = base_pos.copy()
    vel = base_vel.copy()
    masses = base_masses.copy()

    t_sfc = 0.0
    t_sort = 0.0
    t_build = 0.0
    t_trav = 0.0
    t_other = 0.0

    for _ in range(steps):
        t0 = time.perf_counter()
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0
        t1 = time.perf_counter()
        t_other += t1 - t0

        codes = mo_compute_codes(pos, min_x, min_y, size)
        t2 = time.perf_counter()
        t_sfc += t2 - t1

        pos, vel, masses, codes = argsort_and_permute(pos, vel, masses, codes)
        t3 = time.perf_counter()
        t_sort += t3 - t2

        tree = mo_create_quadtree(pos, masses, codes, size, THETA)
        t4 = time.perf_counter()
        t_build += t4 - t3

        accel, _ = mo_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t5 = time.perf_counter()
        t_trav += t5 - t4

        vel += accel * DT
        pos += vel * DT
        t6 = time.perf_counter()
        t_other += t6 - t5

    scale = 1e3 / steps
    return np.array([t_sfc, t_sort, t_build, t_trav, t_other]) * scale


def profile_hilbert_optimized(base_pos, base_vel, base_masses, steps):
    """Profiles barnes_hut_hilbert_optimized.py into [sfc_idx, sort, tree_build, traversal, other] in ms."""
    pos = base_pos.copy()
    vel = base_vel.copy()
    masses = base_masses.copy()

    t_sfc = 0.0
    t_sort = 0.0
    t_build = 0.0
    t_trav = 0.0
    t_other = 0.0

    for _ in range(steps):
        t0 = time.perf_counter()
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0
        t1 = time.perf_counter()
        t_other += t1 - t0

        codes = ho_compute_codes(pos, min_x, min_y, size)
        t2 = time.perf_counter()
        t_sfc += t2 - t1

        pos, vel, masses, codes = argsort_and_permute(pos, vel, masses, codes)
        t3 = time.perf_counter()
        t_sort += t3 - t2

        tree = ho_create_quadtree(pos, masses, codes, size, THETA)
        t4 = time.perf_counter()
        t_build += t4 - t3

        accel, _ = ho_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t5 = time.perf_counter()
        t_trav += t5 - t4

        vel += accel * DT
        pos += vel * DT
        t6 = time.perf_counter()
        t_other += t6 - t5

    scale = 1e3 / steps
    return np.array([t_sfc, t_sort, t_build, t_trav, t_other]) * scale


def choose_dynamic_steps(base_pos, base_vel, base_masses):
    """Scales step count so each trial of Morton-optimized lasts ~TARGET_TRIAL_TIME_S."""
    t_pilot_ms = np.sum(profile_morton_optimized(base_pos, base_vel, base_masses, steps=1))
    est_steps = int(round((TARGET_TRIAL_TIME_S * 1e3) / max(t_pilot_ms, 1e-6)))
    return int(np.clip(est_steps, MIN_STEPS, MAX_STEPS))


if __name__ == "__main__":
    print("Warming up Numba JIT functions across all 3 scripts...")
    w_pos, w_vel, w_masses = generate_initial_state(16)
    _ = profile_original(w_pos, w_vel, w_masses, steps=1)
    _ = profile_morton_optimized(w_pos, w_vel, w_masses, steps=1)
    _ = profile_hilbert_optimized(w_pos, w_vel, w_masses, steps=1)

    profilers = {
        "original": profile_original,
        "morton": profile_morton_optimized,
        "hilbert": profile_hilbert_optimized,
    }
    variant_keys = ["original", "morton", "hilbert"]
    variant_labels_plot = [
        "Original",
        "Morton\nOptimized",
        "Hilbert\nOptimized",
    ]
    variant_labels_table = [
        "Original",
        "Morton Optimized",
        "Hilbert Optimized",
    ]
    phase_labels = [
        "SFC Indexing",
        "Sorting & Permutation",
        "Tree Construction",
        "Tree Traversal (Forces)",
        "Bounds & Integration",
    ]
    phase_colors = ["#8e44ad", "#e67e22", "#2980b9", "#c0392b", "#7f8c8d"]

    # results[n] has shape (3 variants, 5 phases) using per-phase medians across trials
    results = {}

    for n in N_VALUES:
        base_pos, base_vel, base_masses = generate_initial_state(n)
        steps = choose_dynamic_steps(base_pos, base_vel, base_masses)
        print(f"\nProfiling N = {n:,} ({NUM_TRIALS} interleaved trials x {steps} steps)...")

        trial_data = {k: np.empty((NUM_TRIALS, 5), dtype=np.float64) for k in variant_keys}
        for trial in range(NUM_TRIALS):
            order = TRIAL_ORDERS[trial % len(TRIAL_ORDERS)]
            for key in order:
                trial_data[key][trial] = profilers[key](base_pos, base_vel, base_masses, steps)

        mat = np.vstack([np.median(trial_data[k], axis=0) for k in variant_keys])
        results[n] = mat

        print(
            f"{'Variant':<20} | {'SFC Idx':>8} | {'Sort':>8} | "
            f"{'Build':>9} | {'Traverse':>10} | {'Other':>7} | {'Total (ms)':>10} | {'Trav %':>7}"
        )
        print("-" * 96)
        for v_idx, v_name in enumerate(variant_labels_table):
            row = mat[v_idx]
            tot = np.sum(row)
            trav_pct = 100.0 * row[3] / tot
            print(
                f"{v_name:<20} | {row[0]:8.3f} | {row[1]:8.3f} | "
                f"{row[2]:9.3f} | {row[3]:10.3f} | {row[4]:7.3f} | {tot:10.3f} | {trav_pct:6.1f}%"
            )

    # =========================================================================
    # FIGURE 1: Full Timestep Breakdown (Including Tree Traversal)
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(13, 9.5))
    axes1 = axes1.flatten()
    x = np.arange(len(variant_labels_plot))
    bar_width = 0.50

    for idx, n in enumerate(N_VALUES):
        ax = axes1[idx]
        mat = results[n]
        bottoms = np.zeros(len(variant_labels_plot))

        for p_idx in range(len(phase_labels)):
            vals = mat[:, p_idx]
            ax.bar(
                x, vals, width=bar_width, bottom=bottoms,
                color=phase_colors[p_idx], edgecolor="black", linewidth=0.6,
                label=phase_labels[p_idx] if idx == 0 else None,
            )
            bottoms += vals

        # Annotate total time and traversal % above each bar
        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.18)
        for v_idx in range(len(variant_labels_plot)):
            tot = bottoms[v_idx]
            trav_pct = 100.0 * mat[v_idx, 3] / tot
            ax.text(
                x[v_idx], tot + 0.02 * max_h,
                f"{tot:.1f} ms\n({trav_pct:.0f}% trav)",
                ha="center", va="bottom", fontsize=9.0,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(variant_labels_plot, fontsize=10)
        ax.set_ylabel(r"Median time per step (ms)", fontsize=11)
        ax.set_title(rf"Full Timestep Breakdown ($N = {n:,}$, $\theta = {THETA}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig1.legend(
        loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=5, fontsize=10, frameon=True,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1.savefig("benchmark_phase_breakdown_morton_hilbert.pdf", bbox_inches="tight")

    # =========================================================================
    # FIGURE 2: Non-Traversal Overhead Breakdown (Excluding Force Traversal)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9.5))
    axes2 = axes2.flatten()
    overhead_indices = [0, 1, 2, 4]  # Exclude index 3 (Tree Traversal)

    for idx, n in enumerate(N_VALUES):
        ax = axes2[idx]
        mat = results[n]
        bottoms = np.zeros(len(variant_labels_plot))

        for p_idx in overhead_indices:
            vals = mat[:, p_idx]
            ax.bar(
                x, vals, width=bar_width, bottom=bottoms,
                color=phase_colors[p_idx], edgecolor="black", linewidth=0.6,
                label=phase_labels[p_idx] if idx == 0 else None,
            )
            bottoms += vals

        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.18)
        for v_idx in range(len(variant_labels_plot)):
            tot_ovh = bottoms[v_idx]
            idx_ms = mat[v_idx, 0]
            build_ms = mat[v_idx, 2]
            if v_idx == 0:
                sub_lbl = f"(build: {build_ms:.2f} ms)"
            else:
                sub_lbl = f"(idx: {idx_ms:.2f} | build: {build_ms:.2f})"
            ax.text(
                x[v_idx], tot_ovh + 0.02 * max_h,
                f"{tot_ovh:.2f} ms\n{sub_lbl}",
                ha="center", va="bottom", fontsize=8.5,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(variant_labels_plot, fontsize=10)
        ax.set_ylabel(r"Non-traversal overhead (ms)", fontsize=11)
        ax.set_title(rf"Tree & Sorting Overhead Only ($N = {n:,}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig2.legend(
        loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=4, fontsize=10, frameon=True,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig("benchmark_overhead_breakdown_morton_hilbert.pdf", bbox_inches="tight")

    plt.show()