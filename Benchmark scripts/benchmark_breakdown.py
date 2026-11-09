import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# Ensure 'Simulation scripts' is on sys.path regardless of working directory
_current_dir = os.path.dirname(os.path.abspath(__file__))
_sim_dir = os.path.join(os.path.dirname(_current_dir), "Simulation scripts")
if os.path.isdir(_sim_dir) and _sim_dir not in sys.path:
    sys.path.insert(0, _sim_dir)
elif os.path.isdir("Simulation scripts") and os.path.abspath("Simulation scripts") not in sys.path:
    sys.path.insert(0, os.path.abspath("Simulation scripts"))

# 1. Baseline: Original Flat-Array Barnes-Hut
from barnes_hut_2 import (
    create_quadtree as bh2_create_quadtree,
    get_accelerations_and_pe as bh2_get_accel_and_pe
)

# 2. Variant 1: Morton Curve Sorting + Original Quadtree Construction & Traversal
from barnes_hut_morton_curve import (
    compute_morton_codes as mc_compute_codes,
    create_quadtree as mc_create_quadtree,
    get_accelerations_and_pe as mc_get_accel_and_pe
)

# 3. Variant 2: Morton Curve + Prefix-Sum/Binary-Search Pre-Order Tree & Skip Traversal
from barnes_hut_morton_optimized import (
    compute_morton_codes as mo_compute_codes,
    create_quadtree_morton as mo_create_quadtree_morton,
    get_accelerations_and_pe as mo_get_accel_and_pe
)

# 4. Variant 3: Morton Pre-Order Tree + Temporal Coherence (Tree Refitting)
from bh_morton_temporal_coherence import (
    compute_morton_codes as mtc_compute_codes,
    create_quadtree_with_ranges as mtc_create_quadtree_with_ranges,
    refit_quadtree_morton as mtc_refit_quadtree,
    get_accelerations_and_pe as mtc_get_accel_and_pe
)

# Match thesis figure typography
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'

# Benchmark Parameters (STEPS_PER_N is a multiple of REBUILD_EVERY=5)
N_VALUES = [1000, 10000, 50000, 100000]
STEPS_PER_N = 10
REBUILD_EVERY = 5
THETA = 0.5
DT = 0.01
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0


@njit
def argsort_and_permute(positions, velocities, masses, codes):
    """
    Separates the sorting + memory permutation step from compute_morton_codes
    so Morton indexing and array sorting can be timed independently.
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


def profile_bh2_original(num_bodies, steps):
    """Profiles barnes_hut_2.py into [morton, sort, tree_build, traversal, other] in ms."""
    pos, vel, masses = generate_initial_state(num_bodies)
    t_morton = 0.0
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
        t_other += (t1 - t0)

        tree = bh2_create_quadtree(pos, masses, min_x, min_y, size)
        t2 = time.perf_counter()
        t_build += (t2 - t1)

        accel, _ = bh2_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t3 = time.perf_counter()
        t_trav += (t3 - t2)

        vel += accel * DT
        pos += vel * DT
        t4 = time.perf_counter()
        t_other += (t4 - t3)

    scale = 1e3 / steps
    return np.array([t_morton, t_sort, t_build, t_trav, t_other]) * scale


def profile_morton_curve(num_bodies, steps):
    """Profiles barnes_hut_morton_curve.py into [morton, sort, tree_build, traversal, other] in ms."""
    pos, vel, masses = generate_initial_state(num_bodies)
    t_morton = 0.0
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
        t_other += (t1 - t0)

        codes = mc_compute_codes(pos, min_x, min_y, size)
        t2 = time.perf_counter()
        t_morton += (t2 - t1)

        pos, vel, masses, _ = argsort_and_permute(pos, vel, masses, codes)
        t3 = time.perf_counter()
        t_sort += (t3 - t2)

        tree = mc_create_quadtree(pos, masses, min_x, min_y, size)
        t4 = time.perf_counter()
        t_build += (t4 - t3)

        accel, _ = mc_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t5 = time.perf_counter()
        t_trav += (t5 - t4)

        vel += accel * DT
        pos += vel * DT
        t6 = time.perf_counter()
        t_other += (t6 - t5)

    scale = 1e3 / steps
    return np.array([t_morton, t_sort, t_build, t_trav, t_other]) * scale


def profile_morton_optimized(num_bodies, steps):
    """Profiles barnes_hut_morton_optimized.py into [morton, sort, tree_build, traversal, other] in ms."""
    pos, vel, masses = generate_initial_state(num_bodies)
    t_morton = 0.0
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
        t_other += (t1 - t0)

        codes = mo_compute_codes(pos, min_x, min_y, size)
        t2 = time.perf_counter()
        t_morton += (t2 - t1)

        pos, vel, masses, codes = argsort_and_permute(pos, vel, masses, codes)
        t3 = time.perf_counter()
        t_sort += (t3 - t2)

        tree = mo_create_quadtree_morton(pos, masses, codes, size, THETA)
        t4 = time.perf_counter()
        t_build += (t4 - t3)

        accel, _ = mo_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)
        t5 = time.perf_counter()
        t_trav += (t5 - t4)

        vel += accel * DT
        pos += vel * DT
        t6 = time.perf_counter()
        t_other += (t6 - t5)

    scale = 1e3 / steps
    return np.array([t_morton, t_sort, t_build, t_trav, t_other]) * scale


def profile_morton_temporal(num_bodies, steps, rebuild_every=REBUILD_EVERY):
    """Profiles bh_morton_temporal_coherence.py into [morton, sort, tree_build, traversal, other] in ms."""
    pos, vel, masses = generate_initial_state(num_bodies)
    t_morton = 0.0
    t_sort = 0.0
    t_build = 0.0
    t_trav = 0.0
    t_other = 0.0

    t0 = time.perf_counter()
    min_x, min_y = np.min(pos, axis=0) - 5.0
    max_x, max_y = np.max(pos, axis=0) + 5.0
    box_size = max(max_x - min_x, max_y - min_y)
    t_other += (time.perf_counter() - t0)

    for step in range(steps):
        if step % rebuild_every == 0:
            t0 = time.perf_counter()
            cur_min_x, cur_min_y = np.min(pos, axis=0)
            cur_max_x, cur_max_y = np.max(pos, axis=0)
            if (cur_min_x < min_x + 1.0 or cur_min_y < min_y + 1.0 or
                cur_max_x > min_x + box_size - 1.0 or cur_max_y > min_y + box_size - 1.0):
                min_x, min_y = cur_min_x - 5.0, cur_min_y - 5.0
                box_size = max(cur_max_x - min_x, cur_max_y - min_y) + 5.0
            t1 = time.perf_counter()
            t_other += (t1 - t0)

            codes = mtc_compute_codes(pos, min_x, min_y, box_size)
            t2 = time.perf_counter()
            t_morton += (t2 - t1)

            pos, vel, masses, codes = argsort_and_permute(pos, vel, masses, codes)
            t3 = time.perf_counter()
            t_sort += (t3 - t2)

            tree, node_ranges = mtc_create_quadtree_with_ranges(pos, masses, codes, box_size, THETA)
            t4 = time.perf_counter()
            t_build += (t4 - t3)
        else:
            t0 = time.perf_counter()
            mtc_refit_quadtree(tree, node_ranges, pos, masses)
            t1 = time.perf_counter()
            t_build += (t1 - t0)

        t_tr0 = time.perf_counter()
        accel, _ = mtc_get_accel_and_pe(tree, pos, masses, box_size, THETA, G, SOFTENING)
        t_tr1 = time.perf_counter()
        t_trav += (t_tr1 - t_tr0)

        vel += accel * DT
        pos += vel * DT
        t_other += (time.perf_counter() - t_tr1)

    scale = 1e3 / steps
    return np.array([t_morton, t_sort, t_build, t_trav, t_other]) * scale


if __name__ == "__main__":
    print("Warming up Numba JIT functions across all 4 scripts...")
    _ = profile_bh2_original(16, steps=1)
    _ = profile_morton_curve(16, steps=1)
    _ = profile_morton_optimized(16, steps=1)
    _ = profile_morton_temporal(16, steps=2, rebuild_every=2)

    variant_names = [
        "Original\n(BH2)",
        "Morton\nSort Only",
        "Morton\nOptimized",
        f"Morton\nRefit (K={REBUILD_EVERY})"
    ]
    phase_labels = [
        "Morton Indexing",
        "Sorting & Permutation",
        "Tree Build / Refit",
        "Tree Traversal (Forces)",
        "Bounds & Integration"
    ]
    phase_colors = ["#8e44ad", "#e67e22", "#2980b9", "#c0392b", "#7f8c8d"]

    # results[n] has shape (4 variants, 5 phases)
    results = {}

    for n in N_VALUES:
        print(f"\nProfiling N = {n} ({STEPS_PER_N} steps)...")
        r_bh2 = profile_bh2_original(n, STEPS_PER_N)
        r_mc = profile_morton_curve(n, STEPS_PER_N)
        r_mo = profile_morton_optimized(n, STEPS_PER_N)
        r_mtc = profile_morton_temporal(n, STEPS_PER_N, REBUILD_EVERY)

        mat = np.vstack([r_bh2, r_mc, r_mo, r_mtc])
        results[n] = mat

        print(
            f"{'Variant':<22} | {'Morton':>8} | {'Sort':>8} | "
            f"{'Build':>9} | {'Traverse':>10} | {'Other':>7} | {'Total (ms)':>10} | {'Trav %':>7}"
        )
        print("-" * 98)
        for v_idx, v_name in enumerate(["Original (BH2)", "Morton Sort Only", "Morton Optimized", "Morton Refit"]):
            row = mat[v_idx]
            tot = np.sum(row)
            trav_pct = 100.0 * row[3] / tot
            print(
                f"{v_name:<22} | {row[0]:8.3f} | {row[1]:8.3f} | "
                f"{row[2]:9.3f} | {row[3]:10.3f} | {row[4]:7.3f} | {tot:10.3f} | {trav_pct:6.1f}%"
            )

    # =========================================================================
    # FIGURE 1: Full Timestep Breakdown (Including Tree Traversal)
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(13, 9.5))
    axes1 = axes1.flatten()
    x = np.arange(len(variant_names))
    bar_width = 0.55

    for idx, n in enumerate(N_VALUES):
        ax = axes1[idx]
        mat = results[n]
        bottoms = np.zeros(len(variant_names))

        for p_idx in range(len(phase_labels)):
            vals = mat[:, p_idx]
            ax.bar(
                x, vals, width=bar_width, bottom=bottoms,
                color=phase_colors[p_idx], edgecolor='black', linewidth=0.6,
                label=phase_labels[p_idx] if idx == 0 else None
            )
            bottoms += vals

        # Annotate total time and traversal % above each bar
        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.18)
        for v_idx in range(len(variant_names)):
            tot = bottoms[v_idx]
            trav_pct = 100.0 * mat[v_idx, 3] / tot
            ax.text(
                x[v_idx], tot + 0.02 * max_h,
                f"{tot:.1f} ms\n({trav_pct:.0f}% trav)",
                ha='center', va='bottom', fontsize=8.5
            )

        ax.set_xticks(x)
        ax.set_xticklabels(variant_names, fontsize=9.5)
        ax.set_ylabel(r"Time per step (ms)", fontsize=11)
        ax.set_title(rf"Full Timestep Breakdown ($N = {n:,}$, $\theta = {THETA}$)", fontsize=12)
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    fig1.legend(
        loc='upper center', bbox_to_anchor=(0.5, 0.99),
        ncol=5, fontsize=10, frameon=True
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1.savefig("benchmark_phase_breakdown.pdf", bbox_inches='tight')

    # =========================================================================
    # FIGURE 2: Non-Traversal Overhead Breakdown (Excluding Force Traversal)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9.5))
    axes2 = axes2.flatten()
    overhead_indices = [0, 1, 2, 4]  # Exclude index 3 (Tree Traversal)

    for idx, n in enumerate(N_VALUES):
        ax = axes2[idx]
        mat = results[n]
        bottoms = np.zeros(len(variant_names))

        for p_idx in overhead_indices:
            vals = mat[:, p_idx]
            ax.bar(
                x, vals, width=bar_width, bottom=bottoms,
                color=phase_colors[p_idx], edgecolor='black', linewidth=0.6,
                label=phase_labels[p_idx] if idx == 0 else None
            )
            bottoms += vals

        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.18)
        for v_idx in range(len(variant_names)):
            tot_ovh = bottoms[v_idx]
            build_ms = mat[v_idx, 2]
            ax.text(
                x[v_idx], tot_ovh + 0.02 * max_h,
                f"{tot_ovh:.2f} ms\n(build: {build_ms:.2f} ms)",
                ha='center', va='bottom', fontsize=8.5
            )

        ax.set_xticks(x)
        ax.set_xticklabels(variant_names, fontsize=9.5)
        ax.set_ylabel(r"Non-traversal overhead (ms)", fontsize=11)
        ax.set_title(rf"Tree & Sorting Overhead Only ($N = {n:,}$)", fontsize=12)
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    fig2.legend(
        loc='upper center', bbox_to_anchor=(0.5, 0.99),
        ncol=4, fontsize=10, frameon=True
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig("benchmark_overhead_breakdown.pdf", bbox_inches='tight')

    plt.show()