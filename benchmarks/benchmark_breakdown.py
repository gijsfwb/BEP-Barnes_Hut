"""Per-phase timing breakdown for Original BH2 and the three Morton variants."""

import time
import numpy as np
import matplotlib.pyplot as plt

from nbody.constants import DT, G, SOFTENING, THETA, FIGURES_OUT_DIR
from nbody.forces import get_accelerations_and_pe_bh2, get_accelerations_and_pe_preorder
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, compute_padded_bounds, step_symplectic_euler
from nbody.sfc import argsort_and_permute, compute_morton_codes
from nbody.trees import (
    create_quadtree_bh2,
    create_quadtree_sfc,
    create_quadtree_sfc_with_ranges,
    refit_quadtree,
)

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
N_VALUES = [1000, 10000, 50000, 100000]
STEPS_PER_N = 10
REBUILD_EVERY = 5


def profile_bh2_original(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t_idx = t_sort = t_build = t_trav = t_other = 0.0
    for _ in range(steps):
        t0 = time.perf_counter()
        min_x, min_y, size = compute_bounds(pos)
        t1 = time.perf_counter()
        tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
        t2 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_bh2(tree, pos, masses, size, THETA, G, SOFTENING)
        t3 = time.perf_counter()
        step_symplectic_euler(pos, vel, accel, DT)
        t4 = time.perf_counter()
        t_other += (t1 - t0) + (t4 - t3)
        t_build += t2 - t1
        t_trav += t3 - t2
    return np.array([t_idx, t_sort, t_build, t_trav, t_other]) * (1e3 / steps)


def profile_morton_curve(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t_idx = t_sort = t_build = t_trav = t_other = 0.0
    for _ in range(steps):
        t0 = time.perf_counter()
        min_x, min_y, size = compute_bounds(pos)
        t1 = time.perf_counter()
        codes = compute_morton_codes(pos, min_x, min_y, size)
        t2 = time.perf_counter()
        pos, vel, masses, codes, _ = argsort_and_permute(pos, vel, masses, codes)
        t3 = time.perf_counter()
        tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
        t4 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_bh2(tree, pos, masses, size, THETA, G, SOFTENING)
        t5 = time.perf_counter()
        step_symplectic_euler(pos, vel, accel, DT)
        t6 = time.perf_counter()
        t_other += (t1 - t0) + (t6 - t5)
        t_idx += t2 - t1
        t_sort += t3 - t2
        t_build += t4 - t3
        t_trav += t5 - t4
    return np.array([t_idx, t_sort, t_build, t_trav, t_other]) * (1e3 / steps)


def profile_morton_optimized(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t_idx = t_sort = t_build = t_trav = t_other = 0.0
    for _ in range(steps):
        t0 = time.perf_counter()
        min_x, min_y, size = compute_bounds(pos)
        t1 = time.perf_counter()
        codes = compute_morton_codes(pos, min_x, min_y, size)
        t2 = time.perf_counter()
        pos, vel, masses, codes, _ = argsort_and_permute(pos, vel, masses, codes)
        t3 = time.perf_counter()
        tree = create_quadtree_sfc(pos, masses, codes, size, THETA)
        t4 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        t5 = time.perf_counter()
        step_symplectic_euler(pos, vel, accel, DT)
        t6 = time.perf_counter()
        t_other += (t1 - t0) + (t6 - t5)
        t_idx += t2 - t1
        t_sort += t3 - t2
        t_build += t4 - t3
        t_trav += t5 - t4
    return np.array([t_idx, t_sort, t_build, t_trav, t_other]) * (1e3 / steps)


def profile_morton_temporal(num_bodies, steps, rebuild_every=REBUILD_EVERY):
    pos, vel, masses = generate_initial_state(num_bodies)
    t_idx = t_sort = t_build = t_trav = t_other = 0.0
    min_x, min_y, box_size = compute_padded_bounds(pos, pad=5.0)
    tree = None
    node_ranges = None

    for step in range(steps):
        if step % rebuild_every == 0:
            t0 = time.perf_counter()
            cur_min_x, cur_min_y = np.min(pos, axis=0)
            cur_max_x, cur_max_y = np.max(pos, axis=0)
            if (
                cur_min_x < min_x + 1.0
                or cur_min_y < min_y + 1.0
                or cur_max_x > min_x + box_size - 1.0
                or cur_max_y > min_y + box_size - 1.0
            ):
                min_x, min_y, box_size = compute_padded_bounds(pos, pad=5.0)
            t1 = time.perf_counter()
            codes = compute_morton_codes(pos, min_x, min_y, box_size)
            t2 = time.perf_counter()
            pos, vel, masses, codes, _ = argsort_and_permute(pos, vel, masses, codes)
            t3 = time.perf_counter()
            tree, node_ranges = create_quadtree_sfc_with_ranges(pos, masses, codes, box_size, THETA)
            t4 = time.perf_counter()
            t_other += t1 - t0
            t_idx += t2 - t1
            t_sort += t3 - t2
            t_build += t4 - t3
        else:
            t3 = time.perf_counter()
            refit_quadtree(tree, node_ranges, pos, masses)
            t4 = time.perf_counter()
            t_build += t4 - t3

        t4 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        t5 = time.perf_counter()
        step_symplectic_euler(pos, vel, accel, DT)
        t6 = time.perf_counter()
        t_trav += t5 - t4
        t_other += t6 - t5

    return np.array([t_idx, t_sort, t_build, t_trav, t_other]) * (1e3 / steps)


if __name__ == "__main__":
    print("Warming up Numba JIT functions across all 4 variants...")
    profile_bh2_original(16, steps=1)
    profile_morton_curve(16, steps=1)
    profile_morton_optimized(16, steps=1)
    profile_morton_temporal(16, steps=2, rebuild_every=2)

    variant_names = [
        "Original\n(BH2)",
        "Morton\nSort Only",
        "Morton\nOptimized",
        f"Morton\nRefit (K={REBUILD_EVERY})",
    ]
    phase_labels = [
        "Morton Indexing",
        "Sorting & Permutation",
        "Tree Build / Refit",
        "Tree Traversal (Forces)",
        "Bounds & Integration",
    ]
    phase_colors = ["#8e44ad", "#e67e22", "#2980b9", "#c0392b", "#7f8c8d"]

    results = {}
    for n in N_VALUES:
        print(f"\nProfiling N = {n} ({STEPS_PER_N} steps)...")
        mat = np.vstack([
            profile_bh2_original(n, STEPS_PER_N),
            profile_morton_curve(n, STEPS_PER_N),
            profile_morton_optimized(n, STEPS_PER_N),
            profile_morton_temporal(n, STEPS_PER_N, REBUILD_EVERY),
        ])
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

    x = np.arange(len(variant_names))
    bar_width = 0.55

    fig1, axes1 = plt.subplots(2, 2, figsize=(13, 9.5))
    for idx, n in enumerate(N_VALUES):
        ax = axes1.flatten()[idx]
        mat = results[n]
        bottoms = np.zeros(len(variant_names))
        for p_idx in range(len(phase_labels)):
            vals = mat[:, p_idx]
            ax.bar(
                x, vals, width=bar_width, bottom=bottoms,
                color=phase_colors[p_idx], edgecolor="black", linewidth=0.6,
                label=phase_labels[p_idx] if idx == 0 else None,
            )
            bottoms += vals
        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.18)
        for v_idx in range(len(variant_names)):
            tot = bottoms[v_idx]
            trav_pct = 100.0 * mat[v_idx, 3] / tot
            ax.text(x[v_idx], tot + 0.02 * max_h, f"{tot:.1f} ms\n({trav_pct:.0f}% trav)",
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(variant_names, fontsize=9.5)
        ax.set_ylabel(r"Time per step (ms)", fontsize=11)
        ax.set_title(rf"Full Timestep Breakdown ($N = {n:,}$, $\theta = {THETA}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1.savefig(FIGURES_OUT_DIR / "benchmark_phase_breakdown.pdf", bbox_inches="tight")

    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9.5))
    overhead_indices = [0, 1, 2, 4]
    for idx, n in enumerate(N_VALUES):
        ax = axes2.flatten()[idx]
        mat = results[n]
        bottoms = np.zeros(len(variant_names))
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
        for v_idx in range(len(variant_names)):
            tot_ovh = bottoms[v_idx]
            build_ms = mat[v_idx, 2]
            ax.text(x[v_idx], tot_ovh + 0.02 * max_h, f"{tot_ovh:.2f} ms\n(build: {build_ms:.2f} ms)",
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(variant_names, fontsize=9.5)
        ax.set_ylabel(r"Non-traversal overhead (ms)", fontsize=11)
        ax.set_title(rf"Tree & Sorting Overhead Only ($N = {n:,}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(FIGURES_OUT_DIR / "benchmark_overhead_breakdown.pdf", bbox_inches="tight")
    plt.show()
