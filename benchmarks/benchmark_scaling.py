"""Benchmark asymptotic scaling: Brute Force O(N^2) vs BH2 vs Morton Optimized."""

import time
import numpy as np
import matplotlib.pyplot as plt

from nbody.constants import DT, G, SOFTENING, THETA, FIGURES_OUT_DIR
from nbody.forces import (
    get_accelerations_and_pe_bf,
    get_accelerations_and_pe_bh2,
    get_accelerations_and_pe_preorder,
)
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, step_symplectic_euler
from nbody.sfc import sort_bodies_by_morton
from nbody.trees import create_quadtree_bh2, create_quadtree_sfc

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000]
STEPS_PER_N = 10


def benchmark_bf(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t0 = time.perf_counter()
    for _ in range(steps):
        accel, _ = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t0) / steps


def benchmark_bh2(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t0 = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
        accel, _ = get_accelerations_and_pe_bh2(tree, pos, masses, size, THETA, G, SOFTENING)
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t0) / steps


def benchmark_morton(num_bodies, steps):
    pos, vel, masses = generate_initial_state(num_bodies)
    t0 = time.perf_counter()
    for _ in range(steps):
        min_x, min_y, size = compute_bounds(pos)
        pos, vel, masses, codes = sort_bodies_by_morton(pos, vel, masses, min_x, min_y, size)
        tree = create_quadtree_sfc(pos, masses, codes, size, THETA)
        accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)
        step_symplectic_euler(pos, vel, accel, DT)
    return (time.perf_counter() - t0) / steps


if __name__ == "__main__":
    print("Warming up Numba JIT kernels...")
    benchmark_bf(16, 1)
    benchmark_bh2(16, 1)
    benchmark_morton(16, 1)

    bf_ms, bh2_ms, mo_ms = [], [], []
    print(f"{'N':>7} | {'Brute Force (ms)':>16} | {'BH2 (ms)':>10} | {'Morton Opt (ms)':>15}")
    print("-" * 58)
    for n in N_VALUES:
        t_bf = benchmark_bf(n, STEPS_PER_N) * 1e3
        t_bh2 = benchmark_bh2(n, STEPS_PER_N) * 1e3
        t_mo = benchmark_morton(n, STEPS_PER_N) * 1e3
        bf_ms.append(t_bf)
        bh2_ms.append(t_bh2)
        mo_ms.append(t_mo)
        print(f"{n:7d} | {t_bf:16.3f} | {t_bh2:10.3f} | {t_mo:15.3f}")

    n_arr = np.array(N_VALUES, dtype=np.float64)
    bf_arr, bh2_arr, mo_arr = np.array(bf_ms), np.array(bh2_ms), np.array(mo_ms)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(n_arr, bf_arr, "o-", color="black", label=r"Brute Force $\mathcal{O}(N^2)$")
    ax1.plot(n_arr, bh2_arr, "s-", color="crimson", label=rf"Original BH2 ($\theta={THETA}$)")
    ax1.plot(n_arr, mo_arr, "^-", color="C0", label=rf"Morton Pre-Order ($\theta={THETA}$)")
    ax1.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax1.set_ylabel(r"Average time per step (ms)", fontsize=12)
    ax1.set_title(r"Execution Time per Timestep (Linear Scale)", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    ax2.loglog(n_arr, bf_arr, "o-", color="black", label=r"Brute Force")
    ax2.loglog(n_arr, bh2_arr, "s-", color="crimson", label=r"Original BH2")
    ax2.loglog(n_arr, mo_arr, "^-", color="C0", label=r"Morton Pre-Order")
    ref_n2 = bf_arr[-1] * (n_arr / n_arr[-1]) ** 2
    ref_nlogn = bh2_arr[-1] * (n_arr * np.log2(n_arr)) / (n_arr[-1] * np.log2(n_arr[-1]))
    ax2.loglog(n_arr, ref_n2, ":", color="gray", label=r"$\propto N^2$ reference")
    ax2.loglog(n_arr, ref_nlogn, "--", color="black", alpha=0.5, label=r"$\propto N \log N$ reference")
    ax2.set_xlabel(r"Number of bodies $N$", fontsize=12)
    ax2.set_ylabel(r"Average time per step (ms)", fontsize=12)
    ax2.set_title(r"Asymptotic Scaling (Log-Log Scale)", fontsize=13)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(FIGURES_OUT_DIR / "benchmark_scaling.pdf", bbox_inches="tight")
    plt.show()
