"""Benchmark Original BH2 vs Morton Sort Only vs Morton Pre-Order vs Morton Refit (K=5)."""

import time
import numpy as np
import matplotlib.pyplot as plt

from nbody.constants import DT, G, SOFTENING, THETA, FIGURES_OUT_DIR
from nbody.forces import get_accelerations_and_pe_bh2, get_accelerations_and_pe_preorder
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, compute_padded_bounds, step_symplectic_euler
from nbody.sfc import sort_bodies_by_morton
from nbody.trees import (
    create_quadtree_bh2,
    create_quadtree_sfc,
    create_quadtree_sfc_with_ranges,
    refit_quadtree,
)

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 25000, 50000, 100000]
STEPS_PER_N = 5
REBUILD_EVERY = 5


def benchmark_bh2_original(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t0 = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
        accel, _ = get_accelerations_and_pe_bh2(tree, pos, masses, size, THETA, G, SOFTENING)
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t0) / steps


def benchmark_morton_sort_only(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t0 = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, _ = sort_bodies_by_morton(pos, vel, masses, min_x, min_y, size)
        tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
        accel, _ = get_accelerations_and_pe_bh2(tree, pos, masses, size, THETA, G, SOFTENING)
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t0) / steps


def benchmark_morton_optimized(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t0 = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, codes = sort_bodies_by_morton(pos, vel, masses, min_x, min_y, size)
        tree = create_quadtree_sfc(pos, masses, codes, size, THETA)
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t0) / steps


def benchmark_morton_temporal(num_bodies, steps, rebuild_every=REBUILD_EVERY):
    pos, vel, masses = generate_initial_state(num_bodies)
    min_x, min_y, box_size = compute_padded_bounds(pos, pad=5.0)
    tree = None
    node_ranges = None

    t0 = time.perf_counter()
    for step in range(steps):
        if step % rebuild_every == 0:
            cur_min_x, cur_min_y = np.min(pos, axis=0)
            cur_max_x, cur_max_y = np.max(pos, axis=0)
            if (
                cur_min_x < min_x + 1.0
                or cur_min_y < min_y + 1.0
                or cur_max_x > min_x + box_size - 1.0
                or cur_max_y > min_y + box_size - 1.0
            ):
                min_x, min_y, box_size = compute_padded_bounds(pos, pad=5.0)
            pos, vel, masses, codes = sort_bodies_by_morton(pos, vel, masses, min_x, min_y, box_size)
            tree, node_ranges = create_quadtree_sfc_with_ranges(pos, masses, codes, box_size, THETA)
        else:
            refit_quadtree(tree, node_ranges, pos, masses)

        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t0) / steps


if __name__ == "__main__":
    print("Warming up Numba JIT kernels across all 4 variants...")
    benchmark_bh2_original(16, steps=1)
    benchmark_morton_sort_only(16, steps=1)
    benchmark_morton_optimized(16, steps=1)
    benchmark_morton_temporal(16, steps=2, rebuild_every=2)

    bh2_times, mc_times, mo_times, mtc_times = [], [], [], []
    header = (
        f"{'N':>7} | {'Original (ms)':>13} | {'Morton 1 (ms)':>13} | "
        f"{'Morton Opt (ms)':>15} | {'Morton Refit (ms)':>17} | {'Max Speedup':>11}"
    )
    print(f"\nRunning benchmark ({STEPS_PER_N} steps per N, theta={THETA}):")
    print(header)
    print("-" * len(header))

    for n in N_VALUES:
        t_bh2 = benchmark_bh2_original(n, STEPS_PER_N) * 1e3
        t_mc = benchmark_morton_sort_only(n, STEPS_PER_N) * 1e3
        t_mo = benchmark_morton_optimized(n, STEPS_PER_N) * 1e3
        t_mtc = benchmark_morton_temporal(n, STEPS_PER_N, REBUILD_EVERY) * 1e3

        bh2_times.append(t_bh2)
        mc_times.append(t_mc)
        mo_times.append(t_mo)
        mtc_times.append(t_mtc)

        best_speedup = t_bh2 / min(t_mc, t_mo, t_mtc)
        print(
            f"{n:7d} | {t_bh2:13.3f} | {t_mc:13.3f} | "
            f"{t_mo:15.3f} | {t_mtc:17.3f} | {best_speedup:10.2f}x"
        )

    n_arr = np.array(N_VALUES, dtype=np.float64)
    bh2_arr = np.array(bh2_times)
    mc_arr = np.array(mc_times)
    mo_arr = np.array(mo_times)
    mtc_arr = np.array(mtc_times)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(n_arr, bh2_arr, "o-", color="crimson", label=rf"Original Barnes-Hut ($\theta={THETA}$)")
    ax1.plot(n_arr, mc_arr, "s-", color="darkorange", label=r"Morton Sort Only")
    ax1.plot(n_arr, mo_arr, "^-", color="C0", label=r"Morton Pre-Order + Skip")
    ax1.plot(n_arr, mtc_arr, "d-", color="seagreen", label=rf"Morton + Tree Refit ($K={REBUILD_EVERY}$)")
    ax1.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax1.set_ylabel(r"Average time per step (ms)", fontsize=12)
    ax1.set_title(r"Execution Time per Timestep (Linear Scale)", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    ax2.loglog(n_arr, bh2_arr, "o-", color="crimson", label=r"Original Barnes-Hut")
    ax2.loglog(n_arr, mc_arr, "s-", color="darkorange", label=r"Morton Sort Only")
    ax2.loglog(n_arr, mo_arr, "^-", color="C0", label=r"Morton Pre-Order + Skip")
    ax2.loglog(n_arr, mtc_arr, "d-", color="seagreen", label=rf"Morton + Tree Refit ($K={REBUILD_EVERY}$)")

    ref_nlogn = bh2_arr[-1] * (n_arr * np.log2(n_arr)) / (n_arr[-1] * np.log2(n_arr[-1]))
    ax2.loglog(n_arr, ref_nlogn, "--", color="black", alpha=0.5, label=r"$\propto N \log N$ reference")

    ax2.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax2.set_ylabel(r"Average time per step (ms)", fontsize=12)
    ax2.set_title(r"Asymptotic Scaling (Log-Log Scale)", fontsize=13)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(FIGURES_OUT_DIR / "benchmark_morton_variants.pdf", bbox_inches="tight")
    plt.show()
