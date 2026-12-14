"""Interleaved scaling benchmark (median + IQR):
Morton QT vs Hilbert QT vs Hilbert Quartile BVH vs Hilbert 1D-SAH BVH vs Hilbert SFC-BVH at fixed theta."""

import time
import numpy as np
import matplotlib.pyplot as plt

from nbody.constants import DT, G, SOFTENING, THETA, FIGURES_OUT_DIR
from nbody.forces import get_accelerations_and_pe_bf, get_accelerations_and_pe_preorder
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, step_symplectic_euler
from nbody.sfc import (
    argsort_and_permute,
    compute_hilbert_codes,
    compute_morton_codes,
    sort_bodies_by_hilbert,
    sort_bodies_by_morton,
)
from nbody.trees import (
    create_bvh_quartile_4ary,
    create_bvh_sah_4ary,
    create_bvh_sfc_4ary,
    create_quadtree_sfc,
)

# Match thesis figure typography
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)

# Benchmark Parameters
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 25000, 50000, 100000]
NUM_TRIALS = 10             # Use any multiple of 5 for balanced Latin-square ordering
TARGET_TRIAL_TIME_S = 0.05  # Increase (e.g. 0.2) and NUM_TRIALS (e.g. 50) for publication runs
MIN_STEPS = 5
MAX_STEPS = 200

SOLVER_KEYS = (
    "morton_qt",
    "hilbert_qt",
    "hilbert_bvh_q",
    "hilbert_bvh_sah",
    "hilbert_bvh_sfc",
)
SOLVER_LABELS = {
    "morton_qt": "Morton Quadtree",
    "hilbert_qt": "Hilbert Quadtree",
    "hilbert_bvh_q": "Hilbert Quartile BVH",
    "hilbert_bvh_sah": "Hilbert 1D-SAH BVH",
    "hilbert_bvh_sfc": "Hilbert SFC-BVH",
}
SOLVER_STYLES = {
    "morton_qt": ("C0", "o-", "Morton Quadtree"),
    "hilbert_qt": ("seagreen", "s-", "Hilbert Quadtree"),
    "hilbert_bvh_q": ("crimson", "d-", "Hilbert Quartile BVH"),
    "hilbert_bvh_sah": ("darkorange", "^-", "Hilbert 1D-SAH BVH"),
    "hilbert_bvh_sfc": ("purple", "v-", "Hilbert SFC-BVH"),
}

# Cyclic 5x5 Latin square so every solver executes in slots 0..4 equally often
TRIAL_ORDERS = [
    SOLVER_KEYS[i:] + SOLVER_KEYS[:i] for i in range(len(SOLVER_KEYS))
]


def print_static_diagnostics(num_bodies=1000, theta=THETA):
    """Compare tree size and instantaneous force/PE error against O(N^2) brute force."""
    pos, vel, masses = generate_initial_state(num_bodies)
    min_x, min_y, size = compute_bounds(pos)
    a_bf, pe_bf = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
    a_norm = np.linalg.norm(a_bf, axis=1)

    print(f"\nStatic diagnostics at N={num_bodies}, theta={theta}, bmax=False:")
    print(
        f"{'Variant':<21} | {'Nodes':>7} | {'Nodes/N':>7} | "
        f"{'RMS dA/A':>10} | {'P99 dA/A':>10} | {'Rel dU':>10}"
    )
    print("-" * 80)

    configs = [
        ("morton_qt", compute_morton_codes, "qt"),
        ("hilbert_qt", compute_hilbert_codes, "qt"),
        ("hilbert_bvh_q", compute_hilbert_codes, "bvh_quartile"),
        ("hilbert_bvh_sah", compute_hilbert_codes, "bvh_sah"),
        ("hilbert_bvh_sfc", compute_hilbert_codes, "bvh_sfc"),
    ]
    for key, code_fn, builder_kind in configs:
        codes = code_fn(pos, min_x, min_y, size)
        p_s, _, m_s, c_s, order = argsort_and_permute(pos, vel, masses, codes)
        if builder_kind == "qt":
            tree = create_quadtree_sfc(p_s, m_s, c_s, size, theta)
        elif builder_kind == "bvh_quartile":
            tree = create_bvh_quartile_4ary(p_s, m_s, theta)
        elif builder_kind == "bvh_sah":
            tree = create_bvh_sah_4ary(p_s, m_s, theta)
        elif builder_kind == "bvh_sfc":
            tree = create_bvh_sfc_4ary(p_s, m_s, c_s, theta)
        else:
            raise ValueError(f"Unknown builder_kind: {builder_kind!r}")

        a_s, pe = get_accelerations_and_pe_preorder(tree, p_s, m_s, G, SOFTENING)
        a = np.empty_like(a_s)
        a[order] = a_s

        rel_err = np.linalg.norm(a - a_bf, axis=1) / a_norm
        rms_err = np.sqrt(np.mean(rel_err * rel_err))
        p99_err = np.percentile(rel_err, 99)
        rel_pe = abs(pe - pe_bf) / abs(pe_bf)
        n_nodes = len(tree)

        print(
            f"{SOLVER_LABELS[key]:<21} | {n_nodes:7d} | {n_nodes / num_bodies:7.3f} | "
            f"{rms_err:10.3e} | {p99_err:10.3e} | {rel_pe:10.3e}"
        )


def benchmark_morton_qt(base_pos, base_vel, base_masses, steps):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, codes = sort_bodies_by_morton(pos, vel, masses, min_x, min_y, size)
        tree = create_quadtree_sfc(pos, masses, codes, size, THETA)
        t_tr0 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t_start) / steps, t_trav / steps


def benchmark_hilbert_qt(base_pos, base_vel, base_masses, steps):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, codes = sort_bodies_by_hilbert(pos, vel, masses, min_x, min_y, size)
        tree = create_quadtree_sfc(pos, masses, codes, size, THETA)
        t_tr0 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t_start) / steps, t_trav / steps


def benchmark_hilbert_bvh_q(base_pos, base_vel, base_masses, steps):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, _ = sort_bodies_by_hilbert(pos, vel, masses, min_x, min_y, size)
        tree = create_bvh_quartile_4ary(pos, masses, THETA)
        t_tr0 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t_start) / steps, t_trav / steps


def benchmark_hilbert_bvh_sah(base_pos, base_vel, base_masses, steps):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, _ = sort_bodies_by_hilbert(pos, vel, masses, min_x, min_y, size)
        tree = create_bvh_sah_4ary(pos, masses, THETA)
        t_tr0 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t_start) / steps, t_trav / steps


def benchmark_hilbert_bvh_sfc(base_pos, base_vel, base_masses, steps):
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, codes = sort_bodies_by_hilbert(pos, vel, masses, min_x, min_y, size)
        tree = create_bvh_sfc_4ary(pos, masses, codes, THETA)
        t_tr0 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t_start) / steps, t_trav / steps


BENCHMARK_FNS = {
    "morton_qt": benchmark_morton_qt,
    "hilbert_qt": benchmark_hilbert_qt,
    "hilbert_bvh_q": benchmark_hilbert_bvh_q,
    "hilbert_bvh_sah": benchmark_hilbert_bvh_sah,
    "hilbert_bvh_sfc": benchmark_hilbert_bvh_sfc,
}


def choose_dynamic_steps(base_pos, base_vel, base_masses):
    """Scale steps so each trial lasts ~TARGET_TRIAL_TIME_S."""
    t_pilot, _ = benchmark_morton_qt(base_pos, base_vel, base_masses, steps=1)
    est_steps = int(round(TARGET_TRIAL_TIME_S / max(t_pilot, 1e-9)))
    return int(np.clip(est_steps, MIN_STEPS, MAX_STEPS))


def median_and_iqr(arr, axis=1):
    q25, med, q75 = np.percentile(arr, [25, 50, 75], axis=axis)
    return med, q25, q75


if __name__ == "__main__":
    print("Warming up Numba JIT kernels across all 5 variants...")
    w_pos, w_vel, w_masses = generate_initial_state(16)
    get_accelerations_and_pe_bf(w_pos, w_masses, G, SOFTENING)
    for fn in BENCHMARK_FNS.values():
        fn(w_pos, w_vel, w_masses, steps=1)

    print_static_diagnostics(num_bodies=1000, theta=THETA)

    num_n = len(N_VALUES)
    tot_ms = {k: np.empty((num_n, NUM_TRIALS), dtype=np.float64) for k in SOLVER_KEYS}
    trav_ms = {k: np.empty((num_n, NUM_TRIALS), dtype=np.float64) for k in SOLVER_KEYS}

    print(
        f"\nRunning interleaved benchmark ({NUM_TRIALS} trials/N, "
        f"target={TARGET_TRIAL_TIME_S:.2f}s/trial, theta={THETA}, bmax=False):"
    )
    header = (
        f"{'N':>7} | {'Steps':>5} | {'M-QT (ms)':>10} | {'H-QT (ms)':>10} | "
        f"{'H-Quart':>10} | {'H-SAH':>10} | {'H-SFC':>10} | {'MQT/HSFC':>9} | {'Trav Ratio':>10}"
    )
    print(header)
    print("-" * len(header))

    for i, n in enumerate(N_VALUES):
        base_pos, base_vel, base_masses = generate_initial_state(n)
        steps = choose_dynamic_steps(base_pos, base_vel, base_masses)

        for t in range(NUM_TRIALS):
            order = TRIAL_ORDERS[t % len(TRIAL_ORDERS)]
            for key in order:
                t_tot, t_tr = BENCHMARK_FNS[key](base_pos, base_vel, base_masses, steps)
                tot_ms[key][i, t] = t_tot * 1e3
                trav_ms[key][i, t] = t_tr * 1e3

        med_mqt = np.median(tot_ms["morton_qt"][i])
        med_hqt = np.median(tot_ms["hilbert_qt"][i])
        med_hq = np.median(tot_ms["hilbert_bvh_q"][i])
        med_hsah = np.median(tot_ms["hilbert_bvh_sah"][i])
        med_hsfc = np.median(tot_ms["hilbert_bvh_sfc"][i])

        ratio_tot = np.median(tot_ms["morton_qt"][i] / tot_ms["hilbert_bvh_sfc"][i])
        ratio_trav = np.median(trav_ms["morton_qt"][i] / trav_ms["hilbert_bvh_sfc"][i])

        print(
            f"{n:7d} | {steps:5d} | {med_mqt:10.3f} | {med_hqt:10.3f} | "
            f"{med_hq:10.3f} | {med_hsah:10.3f} | {med_hsfc:10.3f} | "
            f"{ratio_tot:8.3f}x | {ratio_trav:9.3f}x"
        )

    n_arr = np.array(N_VALUES, dtype=np.float64)

    # -----------------------------------------------------------------------
    # Figure 1: Scaling (Linear and Log-Log) with IQR bands
    # -----------------------------------------------------------------------
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    for key in SOLVER_KEYS:
        color, fmt, label = SOLVER_STYLES[key]
        med, q25, q75 = median_and_iqr(tot_ms[key])

        ax1.plot(n_arr, med, fmt, color=color, markersize=5, label=label)
        ax1.fill_between(n_arr, q25, q75, color=color, alpha=0.18)

        ax2.loglog(n_arr, med, fmt, color=color, markersize=5, label=label)
        ax2.fill_between(n_arr, q25, q75, color=color, alpha=0.18)

    mqt_med = np.median(tot_ms["morton_qt"], axis=1)
    ref_nlogn = mqt_med[-1] * (n_arr * np.log2(n_arr)) / (n_arr[-1] * np.log2(n_arr[-1]))
    ax2.loglog(n_arr, ref_nlogn, ":", color="black", alpha=0.6, label=r"$\propto N \log N$ reference")

    ax1.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax1.set_ylabel(r"Median time per step (ms)", fontsize=12)
    ax1.set_title(rf"Execution Time per Timestep ($\theta={THETA}$, $b_{{\max}}=\mathrm{{False}}$)", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9.2)

    ax2.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax2.set_ylabel(r"Median time per step (ms)", fontsize=12)
    ax2.set_title(r"Asymptotic Scaling (Log-Log, Median $\pm$ IQR)", fontsize=12)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9.2)

    plt.tight_layout()
    plt.savefig(FIGURES_OUT_DIR / "bvh_scaling_all.pdf", bbox_inches="tight")

    # -----------------------------------------------------------------------
    # Figure 2: Paired Speedup Relative to Morton Quadtree (Total & Traversal)
    # -----------------------------------------------------------------------
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(13, 5.2))

    for key in ("hilbert_qt", "hilbert_bvh_q", "hilbert_bvh_sah", "hilbert_bvh_sfc"):
        color, fmt, label = SOLVER_STYLES[key]

        tot_ratio_med, tot_ratio_q25, tot_ratio_q75 = median_and_iqr(
            tot_ms["morton_qt"] / tot_ms[key]
        )
        trav_ratio_med, trav_ratio_q25, trav_ratio_q75 = median_and_iqr(
            trav_ms["morton_qt"] / trav_ms[key]
        )

        ax3.semilogx(n_arr, tot_ratio_med, fmt, color=color, markersize=5, label=label)
        ax3.fill_between(n_arr, tot_ratio_q25, tot_ratio_q75, color=color, alpha=0.18)

        ax4.semilogx(n_arr, trav_ratio_med, fmt, color=color, markersize=5, label=label)
        ax4.fill_between(n_arr, trav_ratio_q25, trav_ratio_q75, color=color, alpha=0.18)

    for ax in (ax3, ax4):
        ax.axhline(
            1.0, color="C0", linestyle="--", linewidth=1.1,
            label=r"Morton Quadtree baseline ($1.0\times$)",
        )
        ax.set_xlabel(r"Number of bodies $N$", fontsize=12)
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(fontsize=9.2)

    ax3.set_ylabel(r"Speedup $T_{\mathrm{Morton\ QT}} / T_{\mathrm{variant}}$", fontsize=12)
    ax3.set_title(rf"Full Timestep Speedup vs. Morton QT ($\theta={THETA}$)", fontsize=12)

    ax4.set_ylabel(r"Traversal Speedup $T_{\mathrm{trav,\ Morton\ QT}} / T_{\mathrm{trav,\ variant}}$", fontsize=12)
    ax4.set_title(rf"Isolated Traversal Speedup vs. Morton QT ($\theta={THETA}$)", fontsize=12)

    plt.tight_layout()
    plt.savefig(FIGURES_OUT_DIR / "bvh_speedup_all.pdf", bbox_inches="tight")
    plt.show()