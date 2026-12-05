"""Gravitational acceleration and potential energy evaluation kernels."""

import numpy as np
from numba import njit

from nbody.constants import (
    BH2_CHILD_0_IDX,
    BH2_CHILD_1_IDX,
    BH2_CHILD_2_IDX,
    BH2_CHILD_3_IDX,
    BH2_COM_X_IDX,
    BH2_COM_Y_IDX,
    BH2_MASS_IDX,
    COM_X_IDX,
    COM_Y_IDX,
    CRIT_R2_IDX,
    G as DEFAULT_G,
    MASS_IDX,
    SKIP_IDX,
    SOFTENING as DEFAULT_SOFTENING,
)


@njit
def get_accelerations_and_pe_bf(positions, masses, G=DEFAULT_G, softening=DEFAULT_SOFTENING):
    """Exact O(N^2) direct-summation accelerations and total gravitational potential energy."""
    num_bodies = len(positions)
    accel = np.zeros((num_bodies, 2), dtype=np.float64)
    pe_per_body = np.zeros(num_bodies, dtype=np.float64)
    soft_sq = softening * softening

    for i in range(num_bodies):
        px = positions[i, 0]
        py = positions[i, 1]
        mi = masses[i]
        ax_i = 0.0
        ay_i = 0.0
        pe_i = 0.0

        for j in range(num_bodies):
            if i == j:
                continue
            dx = positions[j, 0] - px
            dy = positions[j, 1] - py
            dist_sq = dx * dx + dy * dy + soft_sq
            dist = np.sqrt(dist_sq)
            mj = masses[j]
            f = G * mj / (dist_sq * dist)
            ax_i += f * dx
            ay_i += f * dy
            pe_i += -G * mi * mj / dist

        accel[i, 0] = ax_i
        accel[i, 1] = ay_i
        pe_per_body[i] = pe_i

    return accel, 0.5 * np.sum(pe_per_body)


@njit
def get_accelerations_and_pe_bh2(
    tree, positions, masses, size, theta, G=DEFAULT_G, softening=DEFAULT_SOFTENING
):
    """Explicit-stack Barnes-Hut traversal for the 7-column BH2 flat-array quadtree."""
    num_bodies = len(positions)
    accel = np.zeros((num_bodies, 2), dtype=np.float64)
    pe_per_body = np.zeros(num_bodies, dtype=np.float64)
    soft_sq = softening * softening

    stack_node = np.empty(256, dtype=np.int64)
    stack_depth = np.empty(256, dtype=np.int64)

    for b in range(num_bodies):
        px = positions[b, 0]
        py = positions[b, 1]
        body_mass = masses[b]
        ax_b = 0.0
        ay_b = 0.0
        pe_b = 0.0

        stack_node[0] = 0
        stack_depth[0] = 0
        sp = 1

        while sp > 0:
            sp -= 1
            node_idx = stack_node[sp]
            depth = stack_depth[sp]

            c0 = int(tree[node_idx, BH2_CHILD_0_IDX])
            c1 = int(tree[node_idx, BH2_CHILD_1_IDX])
            c2 = int(tree[node_idx, BH2_CHILD_2_IDX])
            c3 = int(tree[node_idx, BH2_CHILD_3_IDX])
            is_leaf = (c0 == -1) and (c1 == -1) and (c2 == -1) and (c3 == -1)

            dx = tree[node_idx, BH2_COM_X_IDX] - px
            dy = tree[node_idx, BH2_COM_Y_IDX] - py
            r2 = dx * dx + dy * dy
            dist_sq = r2 + soft_sq
            dist = np.sqrt(dist_sq)
            node_width = size / (2.0 ** depth)

            if is_leaf or (node_width / dist) < theta:
                if r2 > 1e-20:
                    node_mass = tree[node_idx, BH2_MASS_IDX]
                    f = G * node_mass / (dist_sq * dist)
                    ax_b += f * dx
                    ay_b += f * dy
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

        accel[b, 0] = ax_b
        accel[b, 1] = ay_b
        pe_per_body[b] = pe_b

    return accel, 0.5 * np.sum(pe_per_body)


@njit
def get_accelerations_and_pe_preorder(
    tree, positions, masses, G=DEFAULT_G, softening=DEFAULT_SOFTENING
):
    """Stackless skip-pointer traversal for any 5-column pre-order tree (Morton, Hilbert, Refit, BVH)."""
    num_bodies = len(positions)
    num_nodes = len(tree)
    accel = np.zeros((num_bodies, 2), dtype=np.float64)
    pe_per_body = np.zeros(num_bodies, dtype=np.float64)
    soft_sq = softening * softening

    for b in range(num_bodies):
        px = positions[b, 0]
        py = positions[b, 1]
        body_mass = masses[b]
        ax_b = 0.0
        ay_b = 0.0
        pe_b = 0.0

        node_idx = 0
        while node_idx < num_nodes:
            skip = int(tree[node_idx, SKIP_IDX])
            dx = tree[node_idx, COM_X_IDX] - px
            dy = tree[node_idx, COM_Y_IDX] - py
            r2 = dx * dx + dy * dy
            dist_sq = r2 + soft_sq

            if skip == node_idx + 1 or dist_sq > tree[node_idx, CRIT_R2_IDX]:
                if r2 > 1e-20:
                    dist = np.sqrt(dist_sq)
                    node_mass = tree[node_idx, MASS_IDX]
                    f = G * node_mass / (dist_sq * dist)
                    ax_b += f * dx
                    ay_b += f * dy
                    pe_b += -G * body_mass * node_mass / dist
                node_idx = skip
            else:
                node_idx += 1

        accel[b, 0] = ax_b
        accel[b, 1] = ay_b
        pe_per_body[b] = pe_b

    return accel, 0.5 * np.sum(pe_per_body)
