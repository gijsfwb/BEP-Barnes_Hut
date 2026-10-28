import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from numba import njit

# Simulation Parameters (standardized to match barnes_hut_2.py)
NUM_BODIES = 3000
G = 1.0
SOFTENING = 0.1
DT = 0.01
STEPS = 1000
BLACK_HOLE_MASS = 5000.0


@njit
def get_accelerations_and_pe(positions, masses, G=1.0, softening=0.1):
    """
    Computes exact O(N^2) pairwise gravitational accelerations and total
    potential energy in parallel using O(N) memory (no N x N matrices).
    """
    num_bodies = len(positions)
    accel = np.zeros((num_bodies, 2), dtype=np.float64)
    pe_per_body = np.zeros(num_bodies, dtype=np.float64)
    soft_sq = softening * softening

    for i in range(num_bodies):
        bx = positions[i, 0]
        by = positions[i, 1]
        body_mass = masses[i]

        ax_i = 0.0
        ay_i = 0.0
        pe_i = 0.0

        for j in range(num_bodies):
            if i == j:
                continue

            dx = positions[j, 0] - bx
            dy = positions[j, 1] - by
            dist_sq = dx * dx + dy * dy + soft_sq
            dist = np.sqrt(dist_sq)

            inv_dist3 = 1.0 / (dist_sq * dist)
            mj = masses[j]
            f_acc = G * mj * inv_dist3

            ax_i += f_acc * dx
            ay_i += f_acc * dy
            pe_i += -G * body_mass * mj / dist

        accel[i, 0] = ax_i
        accel[i, 1] = ay_i
        pe_per_body[i] = pe_i

    # Divide total PE by 2 because each pair (i, j) is counted twice
    total_pe = 0.5 * np.sum(pe_per_body)
    return accel, total_pe


def calculate_physics(velocities, masses, pe):
    """Calculates total momentum magnitude, kinetic energy, and potential energy."""
    momentum = np.sum(masses[:, np.newaxis] * velocities, axis=0)
    p_mag = np.linalg.norm(momentum)
    ke = 0.5 * np.sum(masses * np.sum(velocities**2, axis=1))
    return p_mag, ke, pe


if __name__ == "__main__":
    # Initial Body Setup (identical to barnes_hut_1.py and barnes_hut_2.py)
    np.random.seed(42)
    positions = np.zeros((NUM_BODIES, 2), dtype=np.float64)
    velocities = np.zeros((NUM_BODIES, 2), dtype=np.float64)
    masses = np.zeros(NUM_BODIES, dtype=np.float64)

    # 1. Central Black Hole
    positions[0] = [50.0, 50.0]
    velocities[0] = [0.0, 0.0]
    masses[0] = BLACK_HOLE_MASS

    # 2. Orbiting Stars
    angles = np.random.uniform(0, 2 * np.pi, NUM_BODIES - 1)
    dists = np.random.uniform(10, 45, NUM_BODIES - 1)

    positions[1:, 0] = 50.0 + np.cos(angles) * dists
    positions[1:, 1] = 50.0 + np.sin(angles) * dists
    masses[1:] = np.random.uniform(0.1, 2.0, NUM_BODIES - 1)

    v_mag = np.sqrt(G * BLACK_HOLE_MASS / dists)
    velocities[1:, 0] = -np.sin(angles) * v_mag
    velocities[1:, 1] = np.cos(angles) * v_mag

    # Balance the Black Hole's initial velocity so net system momentum starts at 0.0
    total_p = np.sum(masses[1:, np.newaxis] * velocities[1:], axis=0)
    velocities[0] = -total_p / BLACK_HOLE_MASS

    # Warm-up call to trigger Numba JIT compilation before animation starts
    _ = get_accelerations_and_pe(positions, masses, G, SOFTENING)

    # Setup plot
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    sizes = np.where(masses < 1000, 3, 150)
    colors = np.where(masses < 1000, 'white', 'orange')
    scatter = ax.scatter(positions[:, 0], positions[:, 1], s=sizes, c=colors, alpha=0.8)

    info_text = ax.text(
        0.02, 0.98, '', transform=ax.transAxes, color='cyan',
        fontsize=10, verticalalignment='top', fontfamily='monospace'
    )

    def animate(frame):
        global positions, velocities

        # 1. Calculate exact O(N^2) accelerations and potential energy
        accelerations, pe = get_accelerations_and_pe(positions, masses, G, SOFTENING)

        # 2. Semi-implicit Euler integration (matching barnes_hut_2.py)
        velocities += accelerations * DT
        positions += velocities * DT

        # 3. Compute conservation metrics
        p_mag, ke, pe = calculate_physics(velocities, masses, pe)
        total_energy = ke + pe

        # 4. Update visuals
        ax.set_title(f"Brute-Force O(N^2) N-Body (Step {frame})", color="white")
        scatter.set_offsets(positions)

        info_text.set_text(
            f"Step      : {frame}\n"
            f"Momentum  : {p_mag:.4e}\n"
            f"Kinetic E : {ke:.4e}\n"
            f"Potential : {pe:.4e}\n"
            f"Total E   : {total_energy:.4e}"
        )
        return scatter, info_text

    ani = animation.FuncAnimation(fig, animate, frames=STEPS, interval=20, repeat=False)
    plt.show()