"""Interleaved per-phase timing breakdown and traversal-work diagnostics:
Morton QT vs Hilbert QT vs Hilbert Quartile BVH vs Hilbert 1D-SAH BVH."""

import time
import numpy as np
import matplotlib.pyplot as plt
from numba import njit

from nbody.constants import (
    COM_X_IDX,
    COM_Y_IDX,
    CRIT_R2_IDX,
    DT,
    FIGURES_OUT_DIR,
    G,
    SKIP_IDX,
    SOFTENING,
    THETA,
)
from nbody.forces import get_accelerations_and_pe_preorder
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, step_symplectic_euler
from nbody.sfc import argsort_and_permute, compute_hilbert_codes, compute_morton_codes
from nbody.trees import (
    create_bvh_quartile_4ary,
    create_bvh_sah_4ary,
    create_quadtree_sfc,
)

# Match thesis figure typography
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)

N_VALUES = [1000, 10000, 50000, 100000]
NUM_TRIALS = 8              # Multiple of 4 for balanced Latin-square ordering
TARGET_TRIAL_TIME_S = 0.2
MIN_STEPS = 5
MAX_STEPS = 200

VARIANT_KEYS = ("morton_qt", "hilbert_qt", "hilbert_bvh_q", "hilbert_bvh_sah")
VARIANT_LABELS = [
    "Morton\nQuadtree",
    "Hilbert\nQuadtree",
    "Hilbert\nQuartile BVH",
    "Hilbert\n1D-SAH BVH",
]
VARIANT_SHORT = {
    "morton_qt": "Morton QT",
    "hilbert_qt": "Hilbert QT",
    "hilbert_bvh_q": "Hilbert Quart BVH",
    "hilbert_bvh_sah": "Hilbert SAH BVH",
}
PHASE_LABELS = [
    "SFC Indexing",
    "Sorting & Permutation",
    "Tree Construction",
    "Tree Traversal (Forces)",
    "Bounds & Integration",
]
PHASE_COLORS = ["#8e44ad", "#e67e22", "#2980b9", "#c0392b", "#7f8c8d"]

TRIAL_ORDERS = [
    ("morton_qt", "hilbert_qt", "hilbert_bvh_q", "hilbert_bvh_sah"),
    ("hilbert_qt", "hilbert_bvh_q", "hilbert_bvh_sah", "morton_qt"),
    ("hilbert_bvh_q", "hilbert_bvh_sah", "morton_qt", "hilbert_qt"),
    ("hilbert_bvh_sah", "morton_qt", "hilbert_qt", "hilbert_bvh_q"),
]

# Maps each variant to (SFC code function, tree builder kind)
VARIANT_SPECS = {
    "morton_qt": (compute_morton_codes, "qt"),
    "hilbert_qt": (compute_hilbert_codes, "qt"),
    "hilbert_bvh_q": (compute_hilbert_codes, "bvh_quartile"),
    "hilbert_bvh_sah": (compute_hilbert_codes, "bvh_sah"),
}


@njit
def count_traversal_work(tree, positions, softening=SOFTENING):
    """Exact visit and interaction counter mirroring get_accelerations_and_pe_preorder."""
    num_bodies = len(positions)
    num_nodes = len(tree)
    soft_sq = softening * softening
    total_visits = np.int64(0)
    total_interactions = np.int64(0)

    for b in range(num_bodies):
        px = positions[b, 0]
        py = positions[b, 1]
        node_idx = 0
        while node_idx < num_nodes:
            total_visits += 1
            skip = int(tree[node_idx, SKIP_IDX])
            dx = tree[node_idx, COM_X_IDX] - px
            dy = tree[node_idx, COM_Y_IDX] - py
            r2 = dx * dx + dy * dy
            dist_sq = r2 + soft_sq

            if skip == node_idx + 1 or dist_sq > tree[node_idx, CRIT_R2_IDX]:
                if r2 > 1e-20:
                    total_interactions += 1
                node_idx = skip
            else:
                node_idx += 1

    return total_visits, total_interactions


def _profile_variant(base_pos, base_vel, base_masses, steps, code_fn, builder_kind):
    """Profile per-step phase timings (ms): [index, sort, build, traverse, other]."""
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
        if builder_kind == "qt":
            tree = create_quadtree_sfc(pos, masses, codes, size, THETA)
        elif builder_kind == "bvh_quartile":
            tree = create_bvh_quartile_4ary(pos, masses, THETA)
        elif builder_kind == "bvh_sah":
            tree = create_bvh_sah_4ary(pos, masses, THETA)
        else:
            raise ValueError(f"Unknown builder_kind: {builder_kind!r}")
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


def measure_tree_stats(base_pos, base_vel, base_masses, code_fn, builder_kind):
    """Untimed single-step structural and traversal-work metrics."""
    min_x, min_y, size = compute_bounds(base_pos)
    codes = code_fn(base_pos, min_x, min_y, size)
    p_s, _, m_s, c_s, _ = argsort_and_permute(base_pos, base_vel, base_masses, codes)
    if builder_kind == "qt":
        tree = create_quadtree_sfc(p_s, m_s, c_s, size, THETA)
    elif builder_kind == "bvh_quartile":
        tree = create_bvh_quartile_4ary(p_s, m_s, THETA)
    elif builder_kind == "bvh_sah":
        tree = create_bvh_sah_4ary(p_s, m_s, THETA)
    else:
        raise ValueError(f"Unknown builder_kind: {builder_kind!r}")
    visits, interactions = count_traversal_work(tree, p_s, SOFTENING)
    return len(tree), int(visits), int(interactions)


def choose_dynamic_steps(base_pos, base_vel, base_masses):
    code_fn, builder_kind = VARIANT_SPECS["morton_qt"]
    t_pilot_ms = np.sum(
        _profile_variant(base_pos, base_vel, base_masses, 1, code_fn, builder_kind)
    )
    est_steps = int(round((TARGET_TRIAL_TIME_S * 1e3) / max(t_pilot_ms, 1e-6)))
    return int(np.clip(est_steps, MIN_STEPS, MAX_STEPS))


if __name__ == "__main__":
    print("Warming up Numba JIT kernels...")
    w_pos, w_vel, w_masses = generate_initial_state(16)
    for key in VARIANT_KEYS:
        code_fn, builder_kind = VARIANT_SPECS[key]
        _profile_variant(w_pos, w_vel, w_masses, 1, code_fn, builder_kind)
        measure_tree_stats(w_pos, w_vel, w_masses, code_fn, builder_kind)

    results = {}
    work_stats = {}

    for n in N_VALUES:
        base_pos, base_vel, base_masses = generate_initial_state(n)
        steps = choose_dynamic_steps(base_pos, base_vel, base_masses)
        print(f"\nProfiling N = {n:,} ({NUM_TRIALS} trials x {steps} steps, theta = {THETA})...")

        trials = {k: np.empty((NUM_TRIALS, 5), dtype=np.float64) for k in VARIANT_KEYS}
        for t in range(NUM_TRIALS):
            for key in TRIAL_ORDERS[t % len(TRIAL_ORDERS)]:
                code_fn, builder_kind = VARIANT_SPECS[key]
                trials[key][t] = _profile_variant(
                    base_pos, base_vel, base_masses, steps, code_fn, builder_kind
                )

        mat = np.vstack([np.median(trials[k], axis=0) for k in VARIANT_KEYS])
        results[n] = mat

        stats_n = {}
        for key in VARIANT_KEYS:
            code_fn, builder_kind = VARIANT_SPECS[key]
            stats_n[key] = measure_tree_stats(base_pos, base_vel, base_masses, code_fn, builder_kind)
        work_stats[n] = stats_n

        # Table 1: Per-phase timings
        print(
            f"{'Variant':<18} | {'Index':>7} | {'Sort':>7} | {'Build':>7} | "
            f"{'Traverse':>9} | {'Other':>6} | {'Total (ms)':>10} | {'Trav %':>6}"
        )
        print("-" * 89)
        for v_idx, key in enumerate(VARIANT_KEYS):
            row = mat[v_idx]
            tot = np.sum(row)
            trav_pct = 100.0 * row[3] / tot
            print(
                f"{VARIANT_SHORT[key]:<18} | {row[0]:7.3f} | {row[1]:7.3f} | {row[2]:7.3f} | "
                f"{row[3]:9.3f} | {row[4]:6.3f} | {tot:10.3f} | {trav_pct:5.1f}%"
            )

        # Table 2: Traversal work diagnostics
        print(
            f"\n{'Variant':<18} | {'Nodes':>8} | {'Visits/body':>11} | "
            f"{'Inter/body':>10} | {'Visit Ratio':>11} | {'ns/visit':>8}"
        )
        print("-" * 80)
        base_visits = stats_n["morton_qt"][1]
        for v_idx, key in enumerate(VARIANT_KEYS):
            n_nodes, tot_visits, tot_inter = stats_n[key]
            trav_ns = mat[v_idx, 3] * 1e6
            ns_per_visit = trav_ns / tot_visits
            visit_ratio = tot_visits / base_visits
            print(
                f"{VARIANT_SHORT[key]:<18} | {n_nodes:8d} | {tot_visits / n:11.1f} | "
                f"{tot_inter / n:10.1f} | {visit_ratio:10.2f}x | {ns_per_visit:8.2f}"
            )

    # -----------------------------------------------------------------------
    # Figure 1: Full Timestep Phase Breakdown
    # -----------------------------------------------------------------------
    x = np.arange(len(VARIANT_KEYS))
    bar_width = 0.55

    fig1, axes1 = plt.subplots(2, 2, figsize=(13, 9.5))
    for idx, n in enumerate(N_VALUES):
        ax = axes1.flatten()[idx]
        mat = results[n]
        bottoms = np.zeros(len(VARIANT_KEYS))

        for p_idx in range(len(PHASE_LABELS)):
            vals = mat[:, p_idx]
            ax.bar(
                x, vals, width=bar_width, bottom=bottoms,
                color=PHASE_COLORS[p_idx], edgecolor="black", linewidth=0.6,
                label=PHASE_LABELS[p_idx] if idx == 0 else None,
            )
            bottoms += vals

        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.22)
        for v_idx, key in enumerate(VARIANT_KEYS):
            tot = bottoms[v_idx]
            trav_pct = 100.0 * mat[v_idx, 3] / tot
            v_per_b = work_stats[n][key][1] / n
            ax.text(
                x[v_idx], tot + 0.02 * max_h,
                f"{tot:.1f} ms ({trav_pct:.0f}%)\n{v_per_b:.0f} vis/b",
                ha="center", va="bottom", fontsize=8.2,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(VARIANT_LABELS, fontsize=9.5)
        ax.set_ylabel(r"Median time per step (ms)", fontsize=11)
        ax.set_title(rf"Full Timestep Breakdown ($N = {n:,}$, $\theta = {THETA}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1.savefig(FIGURES_OUT_DIR / "benchmark_phase_breakdown_bvh_sah.pdf", bbox_inches="tight")

    # -----------------------------------------------------------------------
    # Figure 2: Non-Traversal Overhead Only
    # -----------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9.5))
    overhead_indices = [0, 1, 2, 4]

    for idx, n in enumerate(N_VALUES):
        ax = axes2.flatten()[idx]
        mat = results[n]
        bottoms = np.zeros(len(VARIANT_KEYS))

        for p_idx in overhead_indices:
            vals = mat[:, p_idx]
            ax.bar(
                x, vals, width=bar_width, bottom=bottoms,
                color=PHASE_COLORS[p_idx], edgecolor="black", linewidth=0.6,
                label=PHASE_LABELS[p_idx] if idx == 0 else None,
            )
            bottoms += vals

        max_h = np.max(bottoms)
        ax.set_ylim(0, max_h * 1.22)
        for v_idx in range(len(VARIANT_KEYS)):
            tot_ovh = bottoms[v_idx]
            idx_ms = mat[v_idx, 0]
            build_ms = mat[v_idx, 2]
            ax.text(
                x[v_idx], tot_ovh + 0.02 * max_h,
                f"{tot_ovh:.2f} ms\n(idx:{idx_ms:.2f}, bld:{build_ms:.2f})",
                ha="center", va="bottom", fontsize=8.0,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(VARIANT_LABELS, fontsize=9.5)
        ax.set_ylabel(r"Non-traversal overhead (ms)", fontsize=11)
        ax.set_title(rf"Tree & Sorting Overhead Only ($N = {n:,}$)", fontsize=12)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(FIGURES_OUT_DIR / "benchmark_overhead_breakdown_bvh_sah.pdf", bbox_inches="tight")
    plt.show()