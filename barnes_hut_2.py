import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Simulation Parameters
NUM_BODIES = 3000
THETA = 0.5
DT = 0.01
STEPS = 1000
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0

# Tree column indices for legibility
MASS_IDX = 0
COM_X_IDX = 1
COM_Y_IDX = 2
CHILD_0_IDX = 3  # NW
CHILD_1_IDX = 4  # NE
CHILD_2_IDX = 5  # SW
CHILD_3_IDX = 6  # SE


def create_quadtree(positions, masses, min_x, min_y, size):
    """
    Creates a flat quadtree matrix where every row is a node containing:
    [mass, com_x, com_y, child_NW, child_NE, child_SW, child_SE]
    """
    num_bodies = len(positions)
    max_nodes = num_bodies * 8
    tree = np.zeros((max_nodes, 7))
    tree[:, CHILD_0_IDX:] = -1

    node_counter = 1  # Root node is index 0

    root_bodies = np.arange(num_bodies)
    root_cx = min_x + size / 2.0
    root_cy = min_y + size / 2.0

    # Stack elements: (node_index, particle_indices, center_x, center_y, size, depth)
    stack = [(0, root_bodies, root_cx, root_cy, size, 0)]

    while stack:
        node_idx, b_indices, cx, cy, s, depth = stack.pop()
        if len(b_indices) == 0:
            continue

        # Total mass and center of mass for this node
        node_masses = masses[b_indices]
        total_mass = np.sum(node_masses)
        if total_mass > 0:
            com_x = np.sum(positions[b_indices, 0] * node_masses) / total_mass
            com_y = np.sum(positions[b_indices, 1] * node_masses) / total_mass
        else:
            com_x, com_y = cx, cy

        tree[node_idx, MASS_IDX] = total_mass
        tree[node_idx, COM_X_IDX] = com_x
        tree[node_idx, COM_Y_IDX] = com_y

        # Stop condition: leaf node (1 body) or max depth reached
        if len(b_indices) <= 1 or depth >= 40:
            continue

        # Assign bodies to subdivided quadrants
        b_pos = positions[b_indices]

        # Boolean masks (Note: 'north' here corresponds to y < cy)
        west = b_pos[:, 0] < cx
        north = b_pos[:, 1] < cy
        masks = [
            west & north,   # 0: y < cy, x < cx
            ~west & north,  # 1: y < cy, x >= cx
            west & ~north,  # 2: y >= cy, x < cx
            ~west & ~north  # 3: y >= cy, x >= cx
        ]

        sub_size = s / 2.0
        offsets = [
            (-sub_size / 2.0, -sub_size / 2.0),
            (sub_size / 2.0, -sub_size / 2.0),
            (-sub_size / 2.0, sub_size / 2.0),
            (sub_size / 2.0, sub_size / 2.0)
        ]

        for i, mask in enumerate(masks):
            sub_b_indices = b_indices[mask]

            if len(sub_b_indices) > 0:
                child_idx = node_counter
                node_counter += 1

                tree[node_idx, CHILD_0_IDX + i] = child_idx

                sub_cx = cx + offsets[i][0]
                sub_cy = cy + offsets[i][1]

                stack.append((child_idx, sub_b_indices, sub_cx, sub_cy, sub_size, depth + 1))

    return tree[:node_counter]


def get_accelerations_and_pe(tree, positions, masses, size, theta, G=1.0, softening=0.1):
    """
    Traverses the flat quadtree using an explicit stack to compute
    accelerations and gravitational potential energy for each body.
    """
    num_bodies = len(positions)
    accel = np.zeros((num_bodies, 2))
    pe_per_body = np.zeros(num_bodies)

    for body in range(num_bodies):
        body_pos = positions[body]
        body_mass = masses[body]
        stack = [(0, 0)]  # Start with root node (index 0, depth 0)

        while stack:
            node_idx, depth = stack.pop()
            node = tree[node_idx]

            dx = node[COM_X_IDX] - body_pos[0]
            dy = node[COM_Y_IDX] - body_pos[1]
            r2_unsoft = dx * dx + dy * dy

            # Check if this node is a leaf (no children exist)
            is_leaf = (
                node[CHILD_0_IDX] == -1 and
                node[CHILD_1_IDX] == -1 and
                node[CHILD_2_IDX] == -1 and
                node[CHILD_3_IDX] == -1
            )

            dist_sq = r2_unsoft + softening**2
            dist = np.sqrt(dist_sq)

            if is_leaf:
                # Eliminate self-interaction on leaf nodes
                if r2_unsoft > 1e-16:
                    inv_dist3 = 1.0 / (dist_sq * dist)
                    f_acc = G * node[MASS_IDX] * inv_dist3
                    accel[body, 0] += f_acc * dx
                    accel[body, 1] += f_acc * dy
                    pe_per_body[body] += -G * body_mass * node[MASS_IDX] / dist
            else:
                # Multipole Acceptance Criterion (MAC)
                if (size / (2.0**depth)) / dist < theta:
                    inv_dist3 = 1.0 / (dist_sq * dist)
                    f_acc = G * node[MASS_IDX] * inv_dist3
                    accel[body, 0] += f_acc * dx
                    accel[body, 1] += f_acc * dy
                    pe_per_body[body] += -G * body_mass * node[MASS_IDX] / dist
                else:
                    for child_col in (CHILD_0_IDX, CHILD_1_IDX, CHILD_2_IDX, CHILD_3_IDX):
                        child_idx = int(node[child_col])
                        if child_idx != -1:
                            stack.append((child_idx, depth + 1))

    # Divide total PE by 2 because pairwise interactions are double-counted
    total_pe = 0.5 * np.sum(pe_per_body)
    return accel, total_pe


def calculate_physics(velocities, masses, pe):
    """Calculates total momentum magnitude, kinetic energy, and potential energy."""
    momentum = np.sum(masses[:, np.newaxis] * velocities, axis=0)
    p_mag = np.linalg.norm(momentum)
    ke = 0.5 * np.sum(masses * np.sum(velocities**2, axis=1))
    return p_mag, ke, pe


if __name__ == "__main__":
    # Initial Body Setup (matches barnes_hut_1.py and brute_force_1.py)
    np.random.seed(42)
    positions = np.zeros((NUM_BODIES, 2))
    velocities = np.zeros((NUM_BODIES, 2))
    masses = np.zeros(NUM_BODIES)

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

        # 1. Find plane bounds and build flat QuadTree
        min_x, min_y = np.min(positions, axis=0)
        max_x, max_y = np.max(positions, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        tree = create_quadtree(positions, masses, min_x, min_y, size)

        # 2. Calculate accelerations and potential energy
        accelerations, pe = get_accelerations_and_pe(
            tree, positions, masses, size, THETA, G, SOFTENING
        )

        # 3. Semi-implicit Euler integration
        velocities += accelerations * DT
        positions += velocities * DT

        # 4. Compute conservation metrics
        p_mag, ke, pe = calculate_physics(velocities, masses, pe)
        total_energy = ke + pe

        # 5. Update visuals
        ax.set_title(f"Barnes-Hut Flat-Tree N-Body (Step {frame})", color="white")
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