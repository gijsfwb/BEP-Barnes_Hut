import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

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
    sort_bodies_by_morton as mc_sort_bodies,
    create_quadtree as mc_create_quadtree,
    get_accelerations_and_pe as mc_get_accel_and_pe
)

# 3. Variant 2: Morton Curve + Prefix-Sum/Binary-Search Pre-Order Tree & Skip Traversal
from barnes_hut_morton_optimized import (
    sort_bodies_by_morton as mo_sort_bodies,
    create_quadtree_morton as mo_create_quadtree_morton,
    get_accelerations_and_pe as mo_get_accel_and_pe
)

# 4. Variant 3: Morton Pre-Order Tree + Temporal Coherence (Tree Refitting)
from bh_morton_temporal_coherence import (
    sort_bodies_by_morton as mtc_sort_bodies,
    create_quadtree_with_ranges as mtc_create_quadtree_with_ranges,
    refit_quadtree_morton as mtc_refit_quadtree,
    get_accelerations_and_pe as mtc_get_accel_and_pe
)

# Match thesis figure typography from Barnes Hut tree visual.py
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'

# Benchmark Parameters
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 25000, 50000, 100000]
STEPS_PER_N = 5
REBUILD_EVERY = 5
THETA = 0.5
DT = 0.01
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0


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


def benchmark_bh2_original(num_bodies, steps):
    """Baseline: barnes_hut_2.py"""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        tree = bh2_create_quadtree(pos, masses, min_x, min_y, size)
        accel, _ = bh2_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


def benchmark_morton_curve(num_bodies, steps):
    """Variant 1: barnes_hut_morton_curve.py (Morton sort + original tree build/walk)"""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        pos, vel, masses, _ = mc_sort_bodies(pos, vel, masses, min_x, min_y, size)
        tree = mc_create_quadtree(pos, masses, min_x, min_y, size)
        accel, _ = mc_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


def benchmark_morton_optimized(num_bodies, steps):
    """Variant 2: barnes_hut_morton_optimized.py (Pre-order prefix-sum build + skip walk)"""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        pos, vel, masses, codes = mo_sort_bodies(pos, vel, masses, min_x, min_y, size)
        tree = mo_create_quadtree_morton(pos, masses, codes, size, THETA)
        accel, _ = mo_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


def benchmark_morton_temporal(num_bodies, steps, rebuild_every=REBUILD_EVERY):
    """Variant 3: bh_morton_temporal_coherence.py (Pre-order tree + CoM refitting)"""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    min_x, min_y = np.min(pos, axis=0) - 5.0
    max_x, max_y = np.max(pos, axis=0) + 5.0
    box_size = max(max_x - min_x, max_y - min_y)

    for step in range(steps):
        if step % rebuild_every == 0:
            cur_min_x, cur_min_y = np.min(pos, axis=0)
            cur_max_x, cur_max_y = np.max(pos, axis=0)
            if (cur_min_x < min_x + 1.0 or cur_min_y < min_y + 1.0 or
                cur_max_x > min_x + box_size - 1.0 or cur_max_y > min_y + box_size - 1.0):
                min_x, min_y = cur_min_x - 5.0, cur_min_y - 5.0
                box_size = max(cur_max_x - min_x, cur_max_y - min_y) + 5.0

            pos, vel, masses, codes = mtc_sort_bodies(pos, vel, masses, min_x, min_y, box_size)
            tree, node_ranges = mtc_create_quadtree_with_ranges(pos, masses, codes, box_size, THETA)
        else:
            mtc_refit_quadtree(tree, node_ranges, pos, masses)

        accel, _ = mtc_get_accel_and_pe(tree, pos, masses, box_size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


if __name__ == "__main__":
    # 1. Warm up all Numba JIT functions (steps=2 for temporal so both rebuild & refit compile)
    print("Warming up Numba JIT functions across all 4 scripts...")
    _ = benchmark_bh2_original(16, steps=1)
    _ = benchmark_morton_curve(16, steps=1)
    _ = benchmark_morton_optimized(16, steps=1)
    _ = benchmark_morton_temporal(16, steps=2, rebuild_every=2)

    bh2_times = []
    mc_times = []
    mo_times = []
    mtc_times = []

    print(f"\nRunning benchmark ({STEPS_PER_N} steps per N, theta={THETA}):")
    header = (
        f"{'N':>7} | {'Original (ms)':>13} | {'Morton 1 (ms)':>13} | "
        f"{'Morton Opt (ms)':>15} | {'Morton Refit (ms)':>17} | {'Max Speedup':>11}"
    )
    print(header)
    print("-" * len(header))

    for n in N_VALUES:
        t_bh2 = benchmark_bh2_original(n, STEPS_PER_N) * 1e3
        t_mc = benchmark_morton_curve(n, STEPS_PER_N) * 1e3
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

    N_arr = np.array(N_VALUES, dtype=np.float64)
    bh2_arr = np.array(bh2_times)
    mc_arr = np.array(mc_times)
    mo_arr = np.array(mo_times)
    mtc_arr = np.array(mtc_times)

    # 2. Plot Results (Linear and Log-Log)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left Subplot: Linear Scale
    ax1.plot(N_arr, bh2_arr, 'o-', color='crimson', label=rf'Original Barnes-Hut ($\theta={THETA}$)')
    ax1.plot(N_arr, mc_arr, 's-', color='darkorange', label=r'Morton Sort Only')
    ax1.plot(N_arr, mo_arr, '^-', color='C0', label=r'Morton Pre-Order + Skip')
    ax1.plot(N_arr, mtc_arr, 'd-', color='seagreen', label=rf'Morton + Tree Refit ($K={REBUILD_EVERY}$)')
    ax1.set_xlabel(r'Number of bodies $N$', fontsize=12)
    ax1.set_ylabel(r'Average time per step (ms)', fontsize=12)
    ax1.set_title(r'Execution Time per Timestep (Linear Scale)', fontsize=13)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=10)

    # Right Subplot: Log-Log Scale with Asymptotic Reference Slope
    ax2.loglog(N_arr, bh2_arr, 'o-', color='crimson', label=r'Original Barnes-Hut')
    ax2.loglog(N_arr, mc_arr, 's-', color='darkorange', label=r'Morton Sort Only')
    ax2.loglog(N_arr, mo_arr, '^-', color='C0', label=r'Morton Pre-Order + Skip')
    ax2.loglog(N_arr, mtc_arr, 'd-', color='seagreen', label=rf'Morton + Tree Refit ($K={REBUILD_EVERY}$)')

    # Reference O(N log N) scaling curve anchored to the largest N datapoint of Original BH
    ref_nlogn = bh2_arr[-1] * (N_arr * np.log2(N_arr)) / (N_arr[-1] * np.log2(N_arr[-1]))
    ax2.loglog(N_arr, ref_nlogn, '--', color='black', alpha=0.5, label=r'$\propto N \log N$ reference')

    ax2.set_xlabel(r'Number of bodies $N$', fontsize=12)
    ax2.set_ylabel(r'Average time per step (ms)', fontsize=12)
    ax2.set_title(r'Asymptotic Scaling (Log-Log Scale)', fontsize=13)
    ax2.grid(True, which='both', linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig('benchmark_morton_variants.pdf', bbox_inches='tight')
    plt.show()