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

# How often to do a full Morton sort + topological rebuild (1 = every step, 5 = refit 4 out of 5 steps)
REBUILD_EVERY = 5

# Compact Pre-Order Tree column indices
MASS_IDX = 0
COM_X_IDX = 1
COM_Y_IDX = 2
CRIT_R2_IDX = 3  # Precomputed (node_width / theta)^2
SKIP_IDX = 4     # Next node index if this subtree is accepted/skipped


@njit
def _expand_bits_31(v):
    """Interleaves 0s between the lower 31 bits of v in O(1) operations."""
    v = v & 0x000000007FFFFFFF
    v = (v | (v << 16)) & 0x0000FFFF0000FFFF
    v = (v | (v << 8))  & 0x00FF00FF00FF00FF
    v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0F
    v = (v | (v << 2))  & 0x3333333333333333
    v = (v | (v << 1))  & 0x5555555555555555
    return v


@njit
def compute_morton_codes(positions, min_x, min_y, size):
    """Computes a 62-bit Morton Z-order code for each body."""
    num_bodies = len(positions)
    codes = np.empty(num_bodies, dtype=np.int64)
    scale = float(1 << 31) / size
    max_int = (1 << 31) - 1

    for i in range(num_bodies):
        ix = int((positions[i, 0] - min_x) * scale)
        iy = int((positions[i, 1] - min_y) * scale)

        if ix < 0:
            ix = 0
        elif ix > max_int:
            ix = max_int

        if iy < 0:
            iy = 0
        elif iy > max_int:
            iy = max_int

        codes[i] = _expand_bits_31(ix) | (_expand_bits_31(iy) << 1)

    return codes


@njit
def sort_bodies_by_morton(positions, velocities, masses, min_x, min_y, size):
    """Sorts positions, velocities, and masses along the Z-order curve."""
    codes = compute_morton_codes(positions, min_x, min_y, size)
    order = np.argsort(codes)
    return positions[order], velocities[order], masses[order], codes[order]


@njit
def _split_by_quadrant(codes, start, end, shift, q_threshold):
    """Binary search in [start, end) for first index with quadrant >= q_threshold."""
    lo = start
    hi = end
    while lo < hi:
        mid = (lo + hi) >> 1
        q = (codes[mid] >> shift) & 3
        if q < q_threshold:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit
def create_quadtree_with_ranges(positions, masses, codes, size, theta=0.5):
    """
    Constructs the linearized Pre-Order quadtree AND returns `node_ranges`
    ([start, end) particle indices for each node) so the tree can be rapidly
    refitted on subsequent frames without rebuilding.
    """
    num_bodies = len(positions)
    max_nodes = num_bodies * 8
    tree = np.empty((max_nodes, 5), dtype=np.float64)
    node_ranges = np.empty((max_nodes, 2), dtype=np.int64)

    # 1D Prefix Sums in O(N)
    pref_m = np.empty(num_bodies + 1, dtype=np.float64)
    pref_mx = np.empty(num_bodies + 1, dtype=np.float64)
    pref_my = np.empty(num_bodies + 1, dtype=np.float64)
    pref_m[0] = 0.0
    pref_mx[0] = 0.0
    pref_my[0] = 0.0

    for i in range(num_bodies):
        m = masses[i]
        pref_m[i + 1] = pref_m[i] + m
        pref_mx[i + 1] = pref_mx[i] + m * positions[i, 0]
        pref_my[i + 1] = pref_my[i] + m * positions[i, 1]

    max_stack = 512
    stack_start = np.empty(max_stack, dtype=np.int64)
    stack_end = np.empty(max_stack, dtype=np.int64)
    stack_depth = np.empty(max_stack, dtype=np.int64)

    sp = 0
    stack_start[sp] = 0
    stack_end[sp] = num_bodies
    stack_depth[sp] = 0
    sp += 1

    node_counter = 0
    inv_theta_sq = 1.0 / (theta * theta)

    while sp > 0:
        sp -= 1
        depth = stack_depth[sp]

        if depth == -1:
            finished_node_idx = stack_start[sp]
            tree[finished_node_idx, SKIP_IDX] = float(node_counter)
            continue

        start = stack_start[sp]
        end = stack_end[sp]
        count = end - start

        node_idx = node_counter
        node_counter += 1

        node_ranges[node_idx, 0] = start
        node_ranges[node_idx, 1] = end

        total_mass = pref_m[end] - pref_m[start]
        inv_mass = 1.0 / total_mass
        tree[node_idx, MASS_IDX] = total_mass
        tree[node_idx, COM_X_IDX] = (pref_mx[end] - pref_mx[start]) * inv_mass
        tree[node_idx, COM_Y_IDX] = (pref_my[end] - pref_my[start]) * inv_mass

        if count <= 1 or depth > 30 or codes[start] == codes[end - 1]:
            tree[node_idx, CRIT_R2_IDX] = 0.0
            tree[node_idx, SKIP_IDX] = float(node_counter)
            continue

        node_width = size / (2.0 ** depth)
        tree[node_idx, CRIT_R2_IDX] = (node_width * node_width) * inv_theta_sq

        stack_start[sp] = node_idx
        stack_depth[sp] = -1
        sp += 1

        shift = 2 * (30 - depth)
        q_first = (codes[start] >> shift) & 3
        q_last = (codes[end - 1] >> shift) & 3

        if q_first == q_last:
            stack_start[sp] = start
            stack_end[sp] = end
            stack_depth[sp] = depth + 1
            sp += 1
        else:
            s2 = _split_by_quadrant(codes, start, end, shift, 2)
            s1 = _split_by_quadrant(codes, start, s2, shift, 1)
            s3 = _split_by_quadrant(codes, s2, end, shift, 3)

            if end > s3:
                stack_start[sp] = s3
                stack_end[sp] = end
                stack_depth[sp] = depth + 1
                sp += 1
            if s3 > s2:
                stack_start[sp] = s2
                stack_end[sp] = s3
                stack_depth[sp] = depth + 1
                sp += 1
            if s2 > s1:
                stack_start[sp] = s1
                stack_end[sp] = s2
                stack_depth[sp] = depth + 1
                sp += 1
            if s1 > start:
                stack_start[sp] = start
                stack_end[sp] = s1
                stack_depth[sp] = depth + 1
                sp += 1

    return tree[:node_counter], node_ranges[:node_counter]


@njit
def refit_quadtree_morton(tree, node_ranges, positions, masses):
    """
    Updates the Center of Mass (COM_X, COM_Y) of every node in an existing
    quadtree in O(N + N_nodes) time using prefix sums, without re-sorting
    or rebuilding the tree topology.
    """
    num_bodies = len(positions)
    num_nodes = len(tree)

    pref_mx = np.empty(num_bodies + 1, dtype=np.float64)
    pref_my = np.empty(num_bodies + 1, dtype=np.float64)
    pref_mx[0] = 0.0
    pref_my[0] = 0.0

    for i in range(num_bodies):
        m = masses[i]
        pref_mx[i + 1] = pref_mx[i] + m * positions[i, 0]
        pref_my[i + 1] = pref_my[i] + m * positions[i, 1]

    for node_idx in range(num_nodes):
        s = node_ranges[node_idx, 0]
        e = node_ranges[node_idx, 1]
        inv_mass = 1.0 / tree[node_idx, MASS_IDX]
        tree[node_idx, COM_X_IDX] = (pref_mx[e] - pref_mx[s]) * inv_mass
        tree[node_idx, COM_Y_IDX] = (pref_my[e] - pref_my[s]) * inv_mass


@njit
def create_quadtree_morton(positions, masses, codes, size, theta=0.5):
    """Convenience wrapper returning only `tree`."""
    tree, _ = create_quadtree_with_ranges(positions, masses, codes, size, theta)
    return tree


@njit
def create_quadtree(positions, masses, min_x, min_y, size):
    """Wrapper matching the signature of barnes_hut_2.create_quadtree."""
    codes = compute_morton_codes(positions, min_x, min_y, size)
    tree, _ = create_quadtree_with_ranges(positions, masses, codes, size, THETA)
    return tree


@njit
def get_accelerations_and_pe(tree, positions, masses, size, theta, G=1.0, softening=0.1):
    """Stackless Pre-Order traversal of the linearized quadtree using skip pointers."""
    num_bodies = len(positions)
    num_nodes = len(tree)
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

        node_idx = 0
        while node_idx < num_nodes:
            node_mass = tree[node_idx, MASS_IDX]
            dx = tree[node_idx, COM_X_IDX] - bx
            dy = tree[node_idx, COM_Y_IDX] - by
            r2_unsoft = dx * dx + dy * dy
            crit_r2 = tree[node_idx, CRIT_R2_IDX]
            next_if_skip = int(tree[node_idx, SKIP_IDX])

            dist_sq = r2_unsoft + soft_sq

            if next_if_skip == node_idx + 1:
                if r2_unsoft > 1e-16:
                    dist = np.sqrt(dist_sq)
                    inv_dist3 = 1.0 / (dist_sq * dist)
                    f_acc = G * node_mass * inv_dist3
                    ax_b += f_acc * dx
                    ay_b += f_acc * dy
                    pe_b += -G * body_mass * node_mass / dist
                node_idx = next_if_skip
            elif dist_sq > crit_r2:
                dist = np.sqrt(dist_sq)
                inv_dist3 = 1.0 / (dist_sq * dist)
                f_acc = G * node_mass * inv_dist3
                ax_b += f_acc * dx
                ay_b += f_acc * dy
                pe_b += -G * body_mass * node_mass / dist
                node_idx = next_if_skip
            else:
                node_idx += 1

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

    total_p = np.sum(masses[1:, np.newaxis] * velocities[1:], axis=0)
    velocities[0] = -total_p / BLACK_HOLE_MASS

    # Warm-up JIT compilation and initialize persistent tree state
    min_x, min_y = np.min(positions, axis=0) - 5.0
    max_x, max_y = np.max(positions, axis=0) + 5.0
    box_size = max(max_x - min_x, max_y - min_y)

    positions, velocities, masses, codes = sort_bodies_by_morton(
        positions, velocities, masses, min_x, min_y, box_size
    )
    tree, node_ranges = create_quadtree_with_ranges(
        positions, masses, codes, box_size, THETA
    )
    refit_quadtree_morton(tree, node_ranges, positions, masses)
    _ = get_accelerations_and_pe(tree, positions, masses, box_size, THETA, G, SOFTENING)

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
        global positions, velocities, masses, tree, node_ranges, min_x, min_y, box_size

        # Full Morton sort + topology rebuild every REBUILD_EVERY frames,
        # otherwise fast O(N) prefix-sum CoM refit on the existing tree topology.
        if frame % REBUILD_EVERY == 0:
            cur_min_x, cur_min_y = np.min(positions, axis=0)
            cur_max_x, cur_max_y = np.max(positions, axis=0)
            # Only shift the global Morton grid if bodies approach the padded box edge
            if (cur_min_x < min_x + 1.0 or cur_min_y < min_y + 1.0 or
                cur_max_x > min_x + box_size - 1.0 or cur_max_y > min_y + box_size - 1.0):
                min_x, min_y = cur_min_x - 5.0, cur_min_y - 5.0
                box_size = max(cur_max_x - min_x, cur_max_y - min_y) + 5.0

            positions, velocities, masses, codes = sort_bodies_by_morton(
                positions, velocities, masses, min_x, min_y, box_size
            )
            tree, node_ranges = create_quadtree_with_ranges(
                positions, masses, codes, box_size, THETA
            )
            scatter.set_sizes(np.where(masses < 1000, 3, 150))
            scatter.set_color(np.where(masses < 1000, 'white', 'orange'))
        else:
            refit_quadtree_morton(tree, node_ranges, positions, masses)

        accelerations, pe = get_accelerations_and_pe(
            tree, positions, masses, box_size, THETA, G, SOFTENING
        )

        velocities += accelerations * DT
        positions += velocities * DT

        p_mag, ke, pe = calculate_physics(velocities, masses, pe)
        total_energy = ke + pe

        mode_str = "REBUILD" if (frame % REBUILD_EVERY == 0) else "REFIT"
        ax.set_title(f"Barnes-Hut Morton ({mode_str}, Step {frame})", color="white")
        scatter.set_offsets(positions)

        info_text.set_text(
            f"Step      : {frame} ({mode_str})\n"
            f"Momentum  : {p_mag:.4e}\n"
            f"Kinetic E : {ke:.4e}\n"
            f"Potential : {pe:.4e}\n"
            f"Total E   : {total_energy:.4e}"
        )
        return scatter, info_text

    ani = animation.FuncAnimation(fig, animate, frames=STEPS, interval=20, repeat=False)
    plt.show()