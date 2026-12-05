"""Interleaved scaling benchmark (median + IQR): Original BH2 vs Morton vs Hilbert."""

import time
import numpy as np
import matplotlib.pyplot as plt

from nbody.constants import DT, G, SOFTENING, THETA, FIGURES_OUT_DIR
from nbody.forces import get_accelerations_and_pe_bh2, get_accelerations_and_pe_preorder
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, step_symplectic_euler
from nbody.sfc import (
    argsort_and_permute,
    compute_hilbert_codes,
    compute_morton_codes,
    sort_bodies_by_hilbert,
    sort_bodies_by_morton,
)
from nbody.trees import create_quadtree_bh2, create_quadtree_sfc

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 25000, 50000, 100000]
NUM_TRIALS = 6
TARGET_TRIAL_TIME_S = 0.05
MIN_STEPS = 3
MAX_STEPS = 200

TRIAL_ORDERS = [
    ("bh2", "morton", "hilbert"),
    ("morton", "hilbert", "bh2"),
    ("hilbert", "bh2", "morton"),
    ("bh2", "hilbert", "morton"),
    ("hilbert", "morton", "bh2"),
    ("morton", "bh2", "hilbert"),
]


def verify_physical_equivalence(num_bodies=500, theta=THETA):
    pos, vel, masses = generate_initial_state(num_bodies)
    min_x, min_y, size = compute_bounds(pos)

    tree_bh2 = create_quadtree_bh2(pos, masses, min_x, min_y, size)
    acc_bh2, pe_bh2 = get_accelerations_and_pe_bh2(tree_bh2, pos, masses, size, theta, G, SOFTENING)
    acc_mag = np.linalg.norm(acc_bh2, axis=1)

    m_codes = compute_morton_codes(pos, min_x, min_y, size)
    pos_m, _, mass_m, m_codes_s, m_order = argsort_and_permute(pos, vel, masses, m_codes)
    tree_mo = create_quadtree_sfc(pos_m, mass_m, m_codes_s, size, theta)
    acc_mo_s, pe_mo = get_accelerations_and_pe_preorder(tree_mo, pos_m, mass_m, G, SOFTENING)
    acc_mo = np.empty_like(acc_mo_s)
    acc_mo[m_order] = acc_mo_s

    h_codes = compute_hilbert_codes(pos, min_x, min_y, size)
    pos_h, _, mass_h, h_codes_s, h_order = argsort_and_permute(pos, vel, masses, h_codes)
    tree_ho = create_quadtree_sfc(pos_h, mass_h, h_codes_s, size, theta)
    acc_ho_s, pe_ho = get_accelerations_and_pe_preorder(tree_ho, pos_h, mass_h, G, SOFTENING)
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
    pos, vel, masses = base_pos.copy(), base_vel.copy(), base_masses.copy()
    t_trav = 0.0
    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
        t_tr0 = time.perf_counter()
        accel, _ = get_accelerations_and_pe_bh2(tree, pos, masses, size, THETA, G, SOFTENING)
        t_trav += time.perf_counter() - t_tr0
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t_start) / steps, t_trav / steps


def benchmark_morton_optimized(base_pos, base_vel, base_masses, steps):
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


def benchmark_hilbert_optimized(base_pos, base_vel, base_masses, steps):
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


def choose_dynamic_steps(base_pos, base_vel, base_masses):
    t_pilot, _ = benchmark_morton_optimized(base_pos, base_vel, base_masses, steps=1)
    est_steps = int(round(TARGET_TRIAL_TIME_S / max(t_pilot, 1e-9)))
    return int(np.clip(est_steps, MIN_STEPS, MAX_STEPS))


def median_and_iqr(arr, axis=1):
    q25, med, q75 = np.percentile(arr, [25, 50, 75], axis=axis)
    return med, q25, q75


if __name__ == "__main__":
    print("Warming up Numba JIT functions across all 3 implementations...")
    w_pos, w_vel, w_masses = generate_initial_state(16)
    benchmark_bh2_original(w_pos, w_vel, w_masses, steps=1)
    benchmark_morton_optimized(w_pos, w_vel, w_masses, steps=1)
    benchmark_hilbert_optimized(w_pos, w_vel, w_masses, steps=1)

    verify_physical_equivalence(num_bodies=500, theta=THETA)

    solvers = {
        "bh2": benchmark_bh2_original,
        "morton": benchmark_morton_optimized,
        "hilbert": benchmark_hilbert_optimized,
    }

    n_count = len(N_VALUES)
    tot_ms = {k: np.empty((n_count, NUM_TRIALS), dtype=np.float64) for k in solvers}
    trav_ms = {k: np.empty((n_count, NUM_TRIALS), dtype=np.float64) for k in solvers}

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

        for trial in range(NUM_TRIALS):
            for key in TRIAL_ORDERS[trial % len(TRIAL_ORDERS)]:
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

    sp_mo_med, sp_mo_q25, sp_mo_q75 = median_and_iqr(tot_ms["bh2"] / tot_ms["morton"])
    sp_ho_med, sp_ho_q25, sp_ho_q75 = median_and_iqr(tot_ms["bh2"] / tot_ms["hilbert"])
    hm_tot_med, hm_tot_q25, hm_tot_q75 = median_and_iqr(tot_ms["morton"] / tot_ms["hilbert"])
    hm_tr_med, hm_tr_q25, hm_tr_q75 = median_and_iqr(trav_ms["morton"] / trav_ms["hilbert"])

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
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
    fig1.savefig(FIGURES_OUT_DIR / "morton_hilbert_scaling.pdf", bbox_inches="tight")

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12.5, 4.8))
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
    fig2.savefig(FIGURES_OUT_DIR / "morton_hilbert_speedup.pdf", bbox_inches="tight")
    plt.show()
