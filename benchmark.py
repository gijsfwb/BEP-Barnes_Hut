import time
import numpy as np
import matplotlib.pyplot as plt

# Import the @njit functions from your two simulation scripts
from barnes_hut_2 import (
    create_quadtree,
    get_accelerations_and_pe as bh_get_accel_and_pe
)
from brute_force_1 import (
    get_accelerations_and_pe as bf_get_accel_and_pe
)

# Match thesis figure typography from Barnes Hut tree visual.py
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'

# Benchmark Parameters
N_VALUES = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000]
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


def benchmark_barnes_hut(num_bodies, steps):
    """Runs `steps` timesteps of Barnes-Hut and returns the mean time per step (s)."""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        min_x, min_y = np.min(pos, axis=0)
        max_x, max_y = np.max(pos, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        tree = create_quadtree(pos, masses, min_x, min_y, size)
        accel, _ = bh_get_accel_and_pe(tree, pos, masses, size, THETA, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


def benchmark_brute_force(num_bodies, steps):
    """Runs `steps` timesteps of Brute Force and returns the mean time per step (s)."""
    pos, vel, masses = generate_initial_state(num_bodies)

    t_start = time.perf_counter()
    for _ in range(steps):
        accel, _ = bf_get_accel_and_pe(pos, masses, G, SOFTENING)

        vel += accel * DT
        pos += vel * DT
    t_elapsed = time.perf_counter() - t_start

    return t_elapsed / steps


if __name__ == "__main__":
    # 1. Warm up Numba JIT compilers so compilation time is excluded
    print("Warming up Numba JIT functions...")
    _ = benchmark_barnes_hut(16, steps=1)
    _ = benchmark_brute_force(16, steps=1)

    bh_times = []
    bf_times = []

    print(f"\nRunning benchmark ({STEPS_PER_N} steps per N):")
    print(f"{'N':>8} | {'Barnes-Hut (ms)':>16} | {'Brute Force (ms)':>16} | {'Speedup':>9}")
    print("-" * 58)

    for n in N_VALUES:
        t_bh = benchmark_barnes_hut(n, STEPS_PER_N)
        t_bf = benchmark_brute_force(n, STEPS_PER_N)

        bh_times.append(t_bh * 1e3)  # Convert to milliseconds
        bf_times.append(t_bf * 1e3)

        speedup = t_bf / t_bh
        print(f"{n:8d} | {t_bh * 1e3:16.3f} | {t_bf * 1e3:16.3f} | {speedup:8.2f}x")

    N_arr = np.array(N_VALUES, dtype=np.float64)
    bh_arr = np.array(bh_times)
    bf_arr = np.array(bf_times)

    # 2. Plot Results (Linear and Log-Log)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left Subplot: Linear Scale
    ax1.plot(N_arr, bf_arr, 'o-', color='crimson', label=r'Brute Force $\mathcal{O}(N^2)$')
    ax1.plot(N_arr, bh_arr, 's-', color='C0', label=rf'Barnes-Hut $\mathcal{{O}}(N \log N)$ ($\theta={THETA}$)')
    ax1.set_xlabel(r'Number of bodies $N$', fontsize=12)
    ax1.set_ylabel(r'Average time per step (ms)', fontsize=12)
    ax1.set_title(r'Execution Time per Timestep (Linear Scale)', fontsize=13)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=10)

    # Right Subplot: Log-Log Scale with Asymptotic Reference Slopes
    ax2.loglog(N_arr, bf_arr, 'o-', color='crimson', label=r'Brute Force (Measured)')
    ax2.loglog(N_arr, bh_arr, 's-', color='C0', label=r'Barnes-Hut (Measured)')

    # Reference scaling curves anchored to the largest N datapoint
    ref_n2 = bf_arr[-1] * (N_arr / N_arr[-1])**2
    ref_nlogn = bh_arr[-1] * (N_arr * np.log2(N_arr)) / (N_arr[-1] * np.log2(N_arr[-1]))

    ax2.loglog(N_arr, ref_n2, '--', color='crimson', alpha=0.5, label=r'$\propto N^2$ reference')
    ax2.loglog(N_arr, ref_nlogn, '--', color='C0', alpha=0.5, label=r'$\propto N \log N$ reference')

    ax2.set_xlabel(r'Number of bodies $N$', fontsize=12)
    ax2.set_ylabel(r'Average time per step (ms)', fontsize=12)
    ax2.set_title(r'Asymptotic Scaling (Log-Log Scale)', fontsize=13)
    ax2.grid(True, which='both', linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig('benchmark_scaling.pdf', bbox_inches='tight')
    plt.show()