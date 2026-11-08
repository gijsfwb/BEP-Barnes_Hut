import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from numba import njit

# Simulation Parameters
NUM_BODIES = 1000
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
CHILD_0_IDX = 3  # x < cx, y < cy
CHILD_1_IDX = 4  # x >= cx, y < cy
CHILD_2_IDX = 5  # x < cx, y >= cy
CHILD_3_IDX = 6  # x >= cx, y >= cy


@njit
def _expand_bits_31(v):
    """
    Spreads the lower 31 bits of a 64-bit integer `v` so that there is
    one 0 bit between each original bit (occupying even bit positions 0, 2, ..., 60).
    Uses O(1) parallel bitwise magic masks.
    """
    # Remove the first 33 bits
    v = v & 0x000000007FFFFFFF
    # Magic masks to interleave zeroes
    v = (v | (v << 16)) & 0x0000FFFF0000FFFF 
    v = (v | (v << 8))  & 0x00FF00FF00FF00FF
    v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0F
    v = (v | (v << 2))  & 0x3333333333333333
    v = (v | (v << 1))  & 0x5555555555555555
    return v


@njit
def compute_morton_codes(positions, min_x, min_y, size):
    """
    Computes a 62-bit Z-order (Morton) index stored in int64 for each body.
    Matches the quadtree quadrant convention: q = east (bit 0) + 2 * south (bit 1).
    """
    num_bodies = len(positions)
    codes = np.empty(num_bodies, dtype=np.int64)
    
    # Scale factor to map normalized [0, 1) coordinates to 31-bit integers [0, 2^31 - 1]
    scale = float(1 << 31) / size
    max_int = (1 << 31) - 1

    for i in range(num_bodies):
        ix = int((positions[i, 0] - min_x) * scale)
        iy = int((positions[i, 1] - min_y) * scale)

        # Clamp to [0, 2^31 - 1] for boundary safety
        if ix < 0:
            ix = 0
        elif ix > max_int:
            ix = max_int

        if iy < 0:
            iy = 0
        elif iy > max_int:
            iy = max_int

        # Interleave bits: X at even bits (2k), Y at odd bits (2k + 1)
        codes[i] = _expand_bits_31(ix) | (_expand_bits_31(iy) << 1)

    return codes


@njit
def sort_bodies_by_morton(positions, velocities, masses, min_x, min_y, size):
    """
    Calculates Z-order indices and permutes positions, velocities, and masses
    so bodies are stored contiguously along the space-filling curve.
    """
    codes = compute_morton_codes(positions, min_x, min_y, size)
    order = np.argsort(codes)
    return positions[order], velocities[order], masses[order], codes[order]


@njit
def create_quadtree(positions, masses, min_x, min_y, size):
    """
    Creates a flat quadtree matrix where every row is a node containing:
    [mass, com_x, com_y, child_NW, child_NE, child_SW, child_SE]
    """
    num_bodies = len(positions)
    max_nodes = num_bodies * 8
    tree = np.zeros((max_nodes, 7), dtype=np.float64)
    tree[:, CHILD_0_IDX:] = -1.0

    node_counter = 1  # Root node is index 0

    # Contiguous index buffer and scratch space for quadrant partitioning
    body_indices = np.arange(num_bodies, dtype=np.int64)
    scratch_indices = np.empty(num_bodies, dtype=np.int64)
    quad_codes = np.empty(num_bodies, dtype=np.int64)

    # Pre-allocated explicit stack arrays for Numba nopython mode
    max_stack = 1024
    stack_node = np.empty(max_stack, dtype=np.int64)
    stack_start = np.empty(max_stack, dtype=np.int64)
    stack_end = np.empty(max_stack, dtype=np.int64)
    stack_cx = np.empty(max_stack, dtype=np.float64)
    stack_cy = np.empty(max_stack, dtype=np.float64)
    stack_size = np.empty(max_stack, dtype=np.float64)
    stack_depth = np.empty(max_stack, dtype=np.int64)

    # Push root node onto stack
    sp = 0
    stack_node[sp] = 0
    stack_start[sp] = 0
    stack_end[sp] = num_bodies
    stack_cx[sp] = min_x + size / 2.0
    stack_cy[sp] = min_y + size / 2.0
    stack_size[sp] = size
    stack_depth[sp] = 0
    sp += 1

    while sp > 0:
        sp -= 1
        node_idx = stack_node[sp]
        start = stack_start[sp]
        end = stack_end[sp]
        cx = stack_cx[sp]
        cy = stack_cy[sp]
        s = stack_size[sp]
        depth = stack_depth[sp]

        count = end - start
        if count <= 0:
            continue

        # Compute total mass and center of mass for this node
        total_mass = 0.0
        wx = 0.0
        wy = 0.0
        for k in range(start, end):
            b = body_indices[k]
            m = masses[b]
            total_mass += m
            wx += positions[b, 0] * m
            wy += positions[b, 1] * m

        if total_mass > 0.0:
            com_x = wx / total_mass
            com_y = wy / total_mass
        else:
            com_x = cx
            com_y = cy

        tree[node_idx, MASS_IDX] = total_mass
        tree[node_idx, COM_X_IDX] = com_x
        tree[node_idx, COM_Y_IDX] = com_y

        # Stop condition: leaf node (1 body) or max depth reached
        if count <= 1 or depth >= 40:
            continue

        # Classify bodies into 4 quadrants:
        # 0: x < cx, y < cy | 1: x >= cx, y < cy | 2: x < cx, y >= cy | 3: x >= cx, y >= cy
        counts = np.zeros(4, dtype=np.int64)
        for k in range(start, end):
            b = body_indices[k]
            east = 1 if positions[b, 0] >= cx else 0
            south = 2 if positions[b, 1] >= cy else 0
            q = east + south
            quad_codes[k] = q
            counts[q] += 1

        # Compute sub-range offsets inside [start, end)
        q_starts = np.empty(4, dtype=np.int64)
        q_cursors = np.empty(4, dtype=np.int64)
        curr = start
        for q in range(4):
            q_starts[q] = curr
            q_cursors[q] = curr
            curr += counts[q]

        # Group body indices by quadrant into scratch_indices, then copy back
        for k in range(start, end):
            q = quad_codes[k]
            scratch_indices[q_cursors[q]] = body_indices[k]
            q_cursors[q] += 1

        for k in range(start, end):
            body_indices[k] = scratch_indices[k]

        sub_size = s / 2.0
        quarter = sub_size / 2.0

        for q in range(4):
            if counts[q] > 0:
                child_idx = node_counter
                node_counter += 1
                tree[node_idx, CHILD_0_IDX + q] = float(child_idx)

                ox = quarter if (q & 1) else -quarter
                oy = quarter if (q & 2) else -quarter

                stack_node[sp] = child_idx
                stack_start[sp] = q_starts[q]
                stack_end[sp] = q_starts[q] + counts[q]
                stack_cx[sp] = cx + ox
                stack_cy[sp] = cy + oy
                stack_size[sp] = sub_size
                stack_depth[sp] = depth + 1
                sp += 1

    return tree[:node_counter]


@njit
def get_accelerations_and_pe(tree, positions, masses, size, theta, G=1.0, softening=0.1):
    """
    Traverses the flat quadtree using explicit array stacks
    to compute accelerations and gravitational potential energy for each body.
    """
    num_bodies = len(positions)
    accel = np.zeros((num_bodies, 2), dtype=np.float64)
    pe_per_body = np.zeros(num_bodies, dtype=np.float64)
    soft_sq = softening * softening

    for body in range(num_bodies):
        bx = positions[body, 0]
        by = positions[body, 1]
        body_mass = masses[body]

        ax_b = 0.0
        ay_b = 0.0
        pe_b = 0.0

        # Fixed-size stacks (max depth 40 * 3 siblings < 256)
        stack_node = np.empty(256, dtype=np.int64)
        stack_depth = np.empty(256, dtype=np.int64)

        sp = 0
        stack_node[sp] = 0
        stack_depth[sp] = 0
        sp += 1

        while sp > 0:
            sp -= 1
            node_idx = stack_node[sp]
            depth = stack_depth[sp]

            node_mass = tree[node_idx, MASS_IDX]
            dx = tree[node_idx, COM_X_IDX] - bx
            dy = tree[node_idx, COM_Y_IDX] - by
            r2_unsoft = dx * dx + dy * dy

            c0 = int(tree[node_idx, CHILD_0_IDX])
            c1 = int(tree[node_idx, CHILD_1_IDX])
            c2 = int(tree[node_idx, CHILD_2_IDX])
            c3 = int(tree[node_idx, CHILD_3_IDX])

            is_leaf = (c0 == -1) and (c1 == -1) and (c2 == -1) and (c3 == -1)

            dist_sq = r2_unsoft + soft_sq
            dist = np.sqrt(dist_sq)

            if is_leaf:
                if r2_unsoft > 1e-16:
                    inv_dist3 = 1.0 / (dist_sq * dist)
                    f_acc = G * node_mass * inv_dist3
                    ax_b += f_acc * dx
                    ay_b += f_acc * dy
                    pe_b += -G * body_mass * node_mass / dist
            else:
                node_width = size / (2.0 ** depth)
                if (node_width / dist) < theta:
                    inv_dist3 = 1.0 / (dist_sq * dist)
                    f_acc = G * node_mass * inv_dist3
                    ax_b += f_acc * dx
                    ay_b += f_acc * dy
                    pe_b += -G * body_mass * node_mass / dist
                else:
                    next_depth = depth + 1
                    if c0 != -1:
                        stack_node[sp] = c0
                        stack_depth[sp] = next_depth
                        sp += 1
                    if c1 != -1:
                        stack_node[sp] = c1
                        stack_depth[sp] = next_depth
                        sp += 1
                    if c2 != -1:
                        stack_node[sp] = c2
                        stack_depth[sp] = next_depth
                        sp += 1
                    if c3 != -1:
                        stack_node[sp] = c3
                        stack_depth[sp] = next_depth
                        sp += 1

        accel[body, 0] = ax_b
        accel[body, 1] = ay_b
        pe_per_body[body] = pe_b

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
    min_x, min_y = np.min(positions, axis=0)
    max_x, max_y = np.max(positions, axis=0)
    init_size = max(max_x - min_x, max_y - min_y) + 1.0
    positions, velocities, masses, _ = sort_bodies_by_morton(
        positions, velocities, masses, min_x, min_y, init_size
    )
    _tree = create_quadtree(positions, masses, min_x, min_y, init_size)
    _ = get_accelerations_and_pe(_tree, positions, masses, init_size, THETA, G, SOFTENING)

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
        global positions, velocities, masses

        # 1. Find plane bounds
        min_x, min_y = np.min(positions, axis=0)
        max_x, max_y = np.max(positions, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        # 2. Sort bodies along the Z-order (Morton) curve
        positions, velocities, masses, _ = sort_bodies_by_morton(
            positions, velocities, masses, min_x, min_y, size
        )

        # 3. Build flat QuadTree and calculate accelerations
        tree = create_quadtree(positions, masses, min_x, min_y, size)
        accelerations, pe = get_accelerations_and_pe(
            tree, positions, masses, size, THETA, G, SOFTENING
        )

        # 4. Semi-implicit Euler integration
        velocities += accelerations * DT
        positions += velocities * DT

        # 5. Compute conservation metrics
        p_mag, ke, pe = calculate_physics(velocities, masses, pe)
        total_energy = ke + pe

        # 6. Update visuals (re-aligning sizes and colors with the sorted mass array)
        ax.set_title(f"Barnes-Hut Z-Order N-Body (Step {frame})", color="white")
        scatter.set_offsets(positions)
        scatter.set_sizes(np.where(masses < 1000, 3, 150))
        scatter.set_color(np.where(masses < 1000, 'white', 'orange'))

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