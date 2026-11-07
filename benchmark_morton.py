import time
import numpy as np
import matplotlib.pyplot as plt

# Import the @njit functions from your two Barnes-Hut scripts
from barnes_hut_2 import (
    create_quadtree as bh2_create_quadtree,
    get_accelerations_and_pe as bh2_get_accel_and_pe
)
from barnes_hut_morton_optimized import (
    sort_bodies_by_morton,
    create_quadtree as morton_create_quadtree,
    get_accelerations_and_pe as morton_get_accel_and_pe
)

# Match thesis figure typography from Barnes Hut tree visual.py
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'

# Benchmark Parameters
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 25000, 50000,100000]
STEPS_PER_N = 5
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


def benchmark_barnes_hut_original(num_bodies, steps):
    """Runs `steps` timesteps of original barnes_hut_2 and returns mean time per step (s)."""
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


def benchmark_barnes_hut_morton(num_bodies, steps):
    """Runs `steps` timesteps of the Morton-curve Barnes-Hut and returns mean time per step (s)."""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        pos, vel, masses, _ = sort_bodies_by_morton(pos, vel, masses, min_x, min_y, size)
        tree = morton_create_quadtree(pos, masses, min_x, min_y, size)
        accel, _ = morton_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


if __name__ == "__main__":
    # 1. Warm up Numba JIT compilers so compilation time is excluded
    print("Warming up Numba JIT functions...")
    _ = benchmark_barnes_hut_original(16, steps=1)
    _ = benchmark_barnes_hut_morton(16, steps=1)

    bh2_times = []
    morton_times = []

    print(f"\nRunning benchmark ({STEPS_PER_N} steps per N):")
    print(f"{'N':>8} | {'Original BH (ms)':>16} | {'Morton BH (ms)':>16} | {'Speedup':>9}")
    print("-" * 58)

    for n in N_VALUES:
        t_bh2 = benchmark_barnes_hut_original(n, STEPS_PER_N)
        t_morton = benchmark_barnes_hut_morton(n, STEPS_PER_N)

        bh2_times.append(t_bh2 * 1e3)      # Convert to milliseconds
        morton_times.append(t_morton * 1e3)

        speedup = t_bh2 / t_morton
        print(f"{n:8d} | {t_bh2 * 1e3:16.3f} | {t_morton * 1e3:16.3f} | {speedup:8.2f}x")

    N_arr = np.array(N_VALUES, dtype=np.float64)
    bh2_arr = np.array(bh2_times)
    morton_arr = np.array(morton_times)

    # 2. Plot Results (Linear and Log-Log)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left Subplot: Linear Scale
    ax1.plot(N_arr, bh2_arr, 'o-', color='crimson', label=rf'Original Barnes-Hut ($\theta={THETA}$)')
    ax1.plot(N_arr, morton_arr, 's-', color='C0', label=rf'Morton Z-Order Barnes-Hut ($\theta={THETA}$)')
    ax1.set_xlabel(r'Number of bodies $N$', fontsize=12)
    ax1.set_ylabel(r'Average time per step (ms)', fontsize=12)
    ax1.set_title(r'Execution Time per Timestep (Linear Scale)', fontsize=13)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=10)

    # Right Subplot: Log-Log Scale with Asymptotic Reference Slope
    ax2.loglog(N_arr, bh2_arr, 'o-', color='crimson', label=r'Original Barnes-Hut (Measured)')
    ax2.loglog(N_arr, morton_arr, 's-', color='C0', label=r'Morton Z-Order Barnes-Hut (Measured)')

    # Reference O(N log N) scaling curve anchored to the largest N datapoint of Original BH
    ref_nlogn = bh2_arr[-1] * (N_arr * np.log2(N_arr)) / (N_arr[-1] * np.log2(N_arr[-1]))
    ax2.loglog(N_arr, ref_nlogn, '--', color='black', alpha=0.5, label=r'$\propto N \log N$ reference')

    ax2.set_xlabel(r'Number of bodies $N$', fontsize=12)
    ax2.set_ylabel(r'Average time per step (ms)', fontsize=12)
    ax2.set_title(r'Asymptotic Scaling (Log-Log Scale)', fontsize=13)
    ax2.grid(True, which='both', linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig('benchmark_morton_scaling.pdf', bbox_inches='tight')
    plt.show()