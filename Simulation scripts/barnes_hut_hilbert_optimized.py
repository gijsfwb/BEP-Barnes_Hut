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

# Compact Pre-Order Tree column indices (5 columns instead of 7)
MASS_IDX = 0
COM_X_IDX = 1
COM_Y_IDX = 2
CRIT_R2_IDX = 3  # Precomputed (node_width / theta)^2
SKIP_IDX = 4     # Index of the next node in pre-order if this subtree is skipped


@njit
def _xy_to_hilbert_31(ix, iy):
    """
    Maps 31-bit integer grid coordinates (ix, iy) in [0, 2^31 - 1]^2
    to a 62-bit Hilbert curve index in [0, 2^62 - 1] stored in int64.
    """
    x = np.int64(ix)
    y = np.int64(iy)
    h = np.int64(0)
    max_int = (np.int64(1) << np.int64(31)) - np.int64(1)

    for k in range(30, -1, -1):
        rx = (x >> k) & np.int64(1)
        ry = (y >> k) & np.int64(1)

        # Base-4 Hilbert digit: (0,0)->0, (0,1)->1, (1,1)->2, (1,0)->3
        quad = (np.int64(3) * rx) ^ ry
        h = (h << np.int64(2)) | quad

        # Transform remaining lower bits into the child quadrant's local frame
        if ry == 0:
            if rx == 1:
                x ^= max_int
                y ^= max_int
            tmp = x
            x = y
            y = tmp

    return h


@njit
def compute_hilbert_codes(positions, min_x, min_y, size):
    """Computes a 62-bit Hilbert curve index stored in int64 for each body."""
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

        codes[i] = _xy_to_hilbert_31(ix, iy)

    return codes


@njit
def sort_bodies_by_hilbert(positions, velocities, masses, min_x, min_y, size):
    """Sorts positions, velocities, and masses along the Hilbert curve."""
    codes = compute_hilbert_codes(positions, min_x, min_y, size)
    order = np.argsort(codes)
    return positions[order], velocities[order], masses[order], codes[order]


@njit
def _split_by_quadrant(codes, start, end, shift, q_threshold):
    """
    Binary search in [start, end) for the first index k where
    ((codes[k] >> shift) & 3) >= q_threshold.
    """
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
def create_quadtree_hilbert(positions, masses, codes, size, theta=0.5):
    """
    Constructs a linearized Depth-First Pre-Order quadtree directly from
    Hilbert-sorted bodies using O(1) prefix sums for CoM and O(log N) binary
    search for quadrant splitting.
    Every row is: [mass, com_x, com_y, crit_r2, skip_idx]
    """
    num_bodies = len(positions)
    max_nodes = num_bodies * 8
    tree = np.empty((max_nodes, 5), dtype=np.float64)

    # 1. Precompute 1D Prefix Sums in O(N) so any node's Mass & CoM is O(1)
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

    # 2. Pre-allocated stack for top-down Pre-Order construction
    # When stack_depth[sp] == -1, stack_start[sp] holds the parent node_idx
    # whose subtree just finished, so we can set its skip_idx = node_counter.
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

        # Subtree completion marker: record the skip pointer for the finished internal node
        if depth == -1:
            finished_node_idx = stack_start[sp]
            tree[finished_node_idx, SKIP_IDX] = float(node_counter)
            continue

        start = stack_start[sp]
        end = stack_end[sp]
        count = end - start

        node_idx = node_counter
        node_counter += 1

        # O(1) Mass and Center of Mass via prefix sums
        total_mass = pref_m[end] - pref_m[start]
        com_x = (pref_mx[end] - pref_mx[start]) / total_mass
        com_y = (pref_my[end] - pref_my[start]) / total_mass

        tree[node_idx, MASS_IDX] = total_mass
        tree[node_idx, COM_X_IDX] = com_x
        tree[node_idx, COM_Y_IDX] = com_y

        # Stop condition: single body, identical Hilbert codes, or max bit depth (30) reached
        if count <= 1 or depth > 30 or codes[start] == codes[end - 1]:
            tree[node_idx, CRIT_R2_IDX] = 0.0
            tree[node_idx, SKIP_IDX] = float(node_counter)  # node_idx + 1
            continue

        node_width = size / (2.0 ** depth)
        tree[node_idx, CRIT_R2_IDX] = (node_width * node_width) * inv_theta_sq

        # Push completion marker so skip_idx is patched once all children finish
        stack_start[sp] = node_idx
        stack_depth[sp] = -1
        sp += 1

        shift = 2 * (30 - depth)
        q_first = (codes[start] >> shift) & 3
        q_last = (codes[end - 1] >> shift) & 3

        # Fast path: if all bodies in [start, end) fall into the same quadrant, skip binary search
        if q_first == q_last:
            stack_start[sp] = start
            stack_end[sp] = end
            stack_depth[sp] = depth + 1
            sp += 1
        else:
            # O(log count) binary searches to find quadrant boundaries
            s2 = _split_by_quadrant(codes, start, end, shift, 2)
            s1 = _split_by_quadrant(codes, start, s2, shift, 1)
            s3 = _split_by_quadrant(codes, s2, end, shift, 3)

            # Push non-empty quadrants in reverse order (3 -> 2 -> 1 -> 0)
            # so they are popped in strict Hilbert order (0 -> 1 -> 2 -> 3)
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

    return tree[:node_counter]


@njit
def create_quadtree(positions, masses, min_x, min_y, size):
    """
    Wrapper matching the signature of barnes_hut_2.create_quadtree for benchmarks.
    Assumes positions and masses have been sorted by sort_bodies_by_hilbert.
    """
    codes = compute_hilbert_codes(positions, min_x, min_y, size)
    return create_quadtree_hilbert(positions, masses, codes, size, THETA)


@njit
def get_accelerations_and_pe(tree, positions, masses, size, theta, G=1.0, softening=0.1):
    """
    Stackless Pre-Order traversal of the linearized quadtree using skip pointers.
    """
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
                # Leaf node: evaluate interaction unless self-interacting
                if r2_unsoft > 1e-16:
                    dist = np.sqrt(dist_sq)
                    inv_dist3 = 1.0 / (dist_sq * dist)
                    f_acc = G * node_mass * inv_dist3
                    ax_b += f_acc * dx
                    ay_b += f_acc * dy
                    pe_b += -G * body_mass * node_mass / dist
                node_idx = next_if_skip
            elif dist_sq > crit_r2:
                # Internal node passes MAC: accept monopole and skip entire subtree
                dist = np.sqrt(dist_sq)
                inv_dist3 = 1.0 / (dist_sq * dist)
                f_acc = G * node_mass * inv_dist3
                ax_b += f_acc * dx
                ay_b += f_acc * dy
                pe_b += -G * body_mass * node_mass / dist
                node_idx = next_if_skip
            else:
                # Internal node fails MAC: open by stepping sequentially to first child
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

    # Warm-up JIT compilation
    min_x, min_y = np.min(positions, axis=0)
    max_x, max_y = np.max(positions, axis=0)
    init_size = max(max_x - min_x, max_y - min_y) + 1.0
    positions, velocities, masses, codes = sort_bodies_by_hilbert(
        positions, velocities, masses, min_x, min_y, init_size
    )
    _tree = create_quadtree_hilbert(positions, masses, codes, init_size, THETA)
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

        min_x, min_y = np.min(positions, axis=0)
        max_x, max_y = np.max(positions, axis=0)
        size = max(max_x - min_x, max_y - min_y) + 1.0

        positions, velocities, masses, codes = sort_bodies_by_hilbert(
            positions, velocities, masses, min_x, min_y, size
        )
        tree = create_quadtree_hilbert(positions, masses, codes, size, THETA)
        accelerations, pe = get_accelerations_and_pe(
            tree, positions, masses, size, THETA, G, SOFTENING
        )

        velocities += accelerations * DT
        positions += velocities * DT

        p_mag, ke, pe = calculate_physics(velocities, masses, pe)
        total_energy = ke + pe

        ax.set_title(f"Barnes-Hut Hilbert Pre-Order N-Body (Step {frame})", color="white")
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