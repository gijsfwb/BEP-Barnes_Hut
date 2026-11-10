import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure 'Simulation scripts' is on sys.path regardless of working directory
_current_dir = os.path.dirname(os.path.abspath(__file__))
_sim_dir = os.path.join(os.path.dirname(_current_dir), "Simulation scripts")
if os.path.isdir(_sim_dir) and _sim_dir not in sys.path:
    sys.path.insert(0, _sim_dir)
elif os.path.isdir("Simulation scripts") and os.path.abspath("Simulation scripts") not in sys.path:
    sys.path.insert(0, os.path.abspath("Simulation scripts"))

# Import Morton-Optimized Barnes-Hut and Brute-Force reference functions
from barnes_hut_morton_optimized import (
    compute_morton_codes as mo_compute_codes,
    create_quadtree_morton as mo_create_quadtree_morton,
    get_accelerations_and_pe as mo_get_accel_and_pe
)
from brute_force_1 import (
    get_accelerations_and_pe as bf_get_accel_and_pe
)

# Match thesis figure typography
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'

# Simulation Parameters
NUM_BODIES = 1000
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0

# Opening angles to evaluate
THETA_VALUES = np.linspace(0.02, 1.20, 60)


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


def evaluate_morton_accelerations(pos, masses, theta):
    """
    Computes Barnes-Hut accelerations using barnes_hut_morton_optimized and
    inverse-permutes the result back to the original body order.
    """
    min_x, min_y = np.min(pos, axis=0)
    max_x, max_y = np.max(pos, axis=0)
    size = max(max_x - min_x, max_y - min_y) + 1.0

    codes = mo_compute_codes(pos, min_x, min_y, size)
    order = np.argsort(codes)
    pos_s = pos[order]
    masses_s = masses[order]
    codes_s = codes[order]

    tree = mo_create_quadtree_morton(pos_s, masses_s, codes_s, size, theta)
    acc_s, _ = mo_get_accel_and_pe(tree, pos_s, masses_s, size, theta, G, SOFTENING)

    acc_orig = np.empty_like(acc_s)
    acc_orig[order] = acc_s
    return acc_orig


if __name__ == "__main__":
    # 1. Generate initial state and compute exact O(N^2) Brute Force accelerations
    pos, vel, masses = generate_initial_state(NUM_BODIES)
    acc_exact, _ = bf_get_accel_and_pe(pos, masses, G, SOFTENING)
    exact_mag = np.linalg.norm(acc_exact, axis=1)

    # 2. Sweep opening angle theta
    rms_err = np.zeros_like(THETA_VALUES)

    for idx, theta in enumerate(THETA_VALUES):
        acc_bh = evaluate_morton_accelerations(pos, masses, theta)
        rel_err = np.linalg.norm(acc_bh - acc_exact, axis=1) / exact_mag
        rms_err[idx] = np.sqrt(np.mean(rel_err**2))

    # 3. Theoretical O(theta^2) scaling line anchored at theta = 0.30
    anchor_idx = np.argmin(np.abs(THETA_VALUES - 0.30))
    ref_theta2 = rms_err[anchor_idx] * (THETA_VALUES / THETA_VALUES[anchor_idx])**2

    # 4. Plot RMS Relative Force Error vs. Opening Angle theta
    fig, ax = plt.subplots(figsize=(6.8, 4.8))

    ax.semilogy(
        THETA_VALUES, rms_err, '-', color='C0', linewidth=2.0,
        label=r'Measured RMS relative force error $\epsilon_{\mathrm{RMS}}$'
    )
    ax.semilogy(
        THETA_VALUES, ref_theta2, '--', color='black', alpha=0.7, linewidth=1.4,
        label=r'Predicted $\mathcal{O}(\theta^2)$ scaling'
    )

    ax.set_xlabel(r'Opening angle $\theta$', fontsize=12)
    ax.set_ylabel(
        r'RMS relative force error $\epsilon_{\mathrm{RMS}}$',
        fontsize=12
    )
    ax.set_title(
        rf'Instantaneous Force Error vs. $\theta$ ($N = {NUM_BODIES}$)',
        fontsize=13
    )
    ax.set_xlim(0.0, 1.20)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    ax.legend(loc='lower right', fontsize=10.5, framealpha=0.92)

    plt.tight_layout()
    plt.savefig('benchmark_force_error.pdf', bbox_inches='tight')
    plt.show()