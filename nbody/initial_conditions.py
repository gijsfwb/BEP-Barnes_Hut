"""Initial condition generators for 2D gravitational N-body simulations."""

import numpy as np
from nbody.constants import BLACK_HOLE_MASS, DOMAIN_CENTER, G


def generate_initial_state(
    num_bodies,
    seed=42,
    black_hole_mass=BLACK_HOLE_MASS,
    g_const=G,
):
    """Generate the central black hole at (50, 50) and orbiting stars with zero net momentum.

    Matches the exact initialization used across the thesis benchmark scripts.
    """
    np.random.seed(seed)
    positions = np.zeros((num_bodies, 2), dtype=np.float64)
    velocities = np.zeros((num_bodies, 2), dtype=np.float64)
    masses = np.zeros(num_bodies, dtype=np.float64)

    # 1. Central Black Hole
    positions[0] = [DOMAIN_CENTER, DOMAIN_CENTER]
    velocities[0] = [0.0, 0.0]
    masses[0] = black_hole_mass

    # 2. Orbiting Stars
    if num_bodies > 1:
        angles = np.random.uniform(0.0, 2.0 * np.pi, num_bodies - 1)
        dists = np.random.uniform(10.0, 45.0, num_bodies - 1)

        positions[1:, 0] = DOMAIN_CENTER + np.cos(angles) * dists
        positions[1:, 1] = DOMAIN_CENTER + np.sin(angles) * dists
        masses[1:] = np.random.uniform(0.1, 2.0, num_bodies - 1)

        v_mag = np.sqrt(g_const * black_hole_mass / dists)
        velocities[1:, 0] = -np.sin(angles) * v_mag
        velocities[1:, 1] = np.cos(angles) * v_mag

        # Zero net system momentum
        total_p = np.sum(masses[1:, np.newaxis] * velocities[1:], axis=0)
        velocities[0] = -total_p / black_hole_mass

    return positions, velocities, masses
