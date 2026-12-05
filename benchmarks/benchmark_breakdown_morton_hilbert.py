"""Interleaved per-phase timing breakdown: Original BH2 vs Morton Optimized vs Hilbert Optimized."""

import itertools
import time
import numpy as np
import matplotlib.pyplot as plt

from nbody.constants import DT, G, SOFTENING, THETA, FIGURES_OUT_DIR
from nbody.forces import get_accelerations_and_pe_bh2, get_accelerations_and_pe_preorder
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, step_symplectic_euler
from nbody.sfc import argsort_and_permute, compute_hilbert_codes, compute_morton_codes
from nbody.trees import create_quadtree_bh2, create_quadtree_sfc

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
N_VALUES = [1000, 10000, 50000, 100000]
NUM_TRIALS = 6
TARGET_TRIAL_TIME_S = 0.2
MIN_STEPS = 5
MAX_STEPS = 200
TRIAL_ORDERS = list(itertools.permutations(["original", "morton", "hilbert"]))


def profile_original(base_pos, base_vel, base_masses, steps):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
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


def _profile_sfc(base_pos, base_vel, base_masses, steps, code_fn):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    t_idx = t_sort = t_build = t_trav = t_other = 0.0
    for _ in range(steps):
        t0 = time.perf_counter()
        min_x, min_y, size = compute_bounds(pos)
        t1 = time.perf_counter()
        codes = code_fn(pos, min_x, min_y, size)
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


def profile_morton_optimized(base_pos, base_vel, base_masses, steps):
    return _profile_sfc(base_pos, base_vel, base_masses, steps, compute_morton_codes)


def profile_hilbert_optimized(base_pos, base_vel, base_masses, steps):
    return _profile_sfc(base_pos, base_vel, base_masses, steps, compute_hilbert_codes)


def choose_dynamic_steps(base_pos, base_vel, base_masses):
    t_pilot_ms = np.sum(profile_morton_optimized(base_pos, base_vel, base_masses, steps=1))
    est_steps = int(round((TARGET_TRIAL_TIME_S * 1e3) / max(t_pilot_ms, 1e-6)))
    return int(np.clip(est_steps, MIN_STEPS, MAX_STEPS))


if __name__ == "__main__":
    print("Warming up Numba JIT functions across all 3 variants...")
    w_pos, w_vel, w_masses = generate_initial_state(16)
    profile_original(w_pos, w_vel, w_masses, steps=1)
    profile_morton_optimized(w_pos, w_vel, w_masses, steps=1)
    profile_hilbert_optimized(w_pos, w_vel, w_masses, steps=1)

    profilers = {
        "original": profile_original,
        "morton": profile_morton_optimized,
        "hilbert": profile_hilbert_optimized,
    }
    variant_keys = ["original", "morton", "hilbert"]
    variant_labels_plot = ["Original", "Morton\nOptimized", "Hilbert\nOptimized"]
    variant_labels_table = ["Original", "Morton Optimized", "Hilbert Optimized"]
    phase_labels = [
        "SFC Indexing",
        "Sorting & Permutation",
        "Tree Construction",
        "Tree Traversal (Forces)",
        "Bounds & Integration",
    ]
    phase_colors = ["#8e44ad", "#e67e22", "#2980b9", "#c0392b", "#7f8c8d"]

    results = {}
    for n in N_VALUES:
        base_pos, base_vel, base_masses = generate_initial_state(n)
        steps = choose_dynamic_steps(base_pos, base_vel, base_masses)
        print(f"\nProfiling N = {n:,} ({NUM_TRIALS} interleaved trials x {steps} steps)...")

        trial_data = {k: np.empty((NUM_TRIALS, 5), dtype=np.float64) for k in variant_keys}
        for trial in range(NUM_TRIALS):
            for key in TRIAL_ORDERS[trial % len(TRIAL_ORDERS)]:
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

    x = np.arange(len(variant_labels_plot))
    bar_width = 0.50

    fig1, axes1 = plt.subplots(2, 2, figsize=(13, 9.5))
    for idx, n in enumerate(N_VALUES):
        ax = axes1.flatten()[idx]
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
        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.18)
        for v_idx in range(len(variant_labels_plot)):
            tot = bottoms[v_idx]
            trav_pct = 100.0 * mat[v_idx, 3] / tot
            ax.text(x[v_idx], tot + 0.02 * max_h, f"{tot:.1f} ms\n({trav_pct:.0f}% trav)",
                    ha="center", va="bottom", fontsize=9.0)
        ax.set_xticks(x)
        ax.set_xticklabels(variant_labels_plot, fontsize=10)
        ax.set_ylabel(r"Median time per step (ms)", fontsize=11)
        ax.set_title(rf"Full Timestep Breakdown ($N = {n:,}$, $\theta = {THETA}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1.savefig(FIGURES_OUT_DIR / "benchmark_phase_breakdown_morton_hilbert.pdf", bbox_inches="tight")

    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9.5))
    overhead_indices = [0, 1, 2, 4]
    for idx, n in enumerate(N_VALUES):
        ax = axes2.flatten()[idx]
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
            sub_lbl = f"(build: {build_ms:.2f} ms)" if v_idx == 0 else f"(idx: {idx_ms:.2f} | build: {build_ms:.2f})"
            ax.text(x[v_idx], tot_ovh + 0.02 * max_h, f"{tot_ovh:.2f} ms\n{sub_lbl}",
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(variant_labels_plot, fontsize=10)
        ax.set_ylabel(r"Non-traversal overhead (ms)", fontsize=11)
        ax.set_title(rf"Tree & Sorting Overhead Only ($N = {n:,}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(FIGURES_OUT_DIR / "benchmark_overhead_breakdown_morton_hilbert.pdf", bbox_inches="tight")
    plt.show()
