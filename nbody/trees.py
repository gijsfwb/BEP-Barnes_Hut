"""Spatial tree builders (BH2 flat quadtree, SFC pre-order quadtree, refitting, 4-ary BVH).

Both Morton and Hilbert sorted particle sets use the exact same parameterized
``create_quadtree_sfc`` builder because at every depth d, all particles inside
a parent cell share their upper 2d bits and partition monotonically into four
contiguous slices by their depth-d base-4 digit.

Internal node masses and centers of mass are aggregated bottom-up from children
via skip pointers at completion markers. This preserves strict O(1) work per
node while avoiding both global prefix-sum allocations and floating-point
catastrophic cancellation in cells indexed after the massive central black hole.
"""

import numpy as np
from numba import njit

from nbody.constants import (
    BH2_CHILD_0_IDX,
    BH2_COM_X_IDX,
    BH2_COM_Y_IDX,
    BH2_MASS_IDX,
    BH2_MAX_DEPTH,
    BH2_NUM_COLS,
    COM_X_IDX,
    COM_Y_IDX,
    CRIT_R2_IDX,
    MASS_IDX,
    PREORDER_NUM_COLS,
    SFC_BITS,
    SKIP_IDX,
)


# ===========================================================================
# 1. Original Flat-Array Barnes-Hut Quadtree (7 columns, explicit children)
# ===========================================================================
@njit
def create_quadtree_bh2(positions, masses, min_x, min_y, size):
    """Build the baseline 7-column flat-array quadtree (equivalent to barnes_hut_2.py)."""
    num_bodies = len(positions)
    max_nodes = max(num_bodies * 8, 64)
    tree = np.zeros((max_nodes, BH2_NUM_COLS), dtype=np.float64)
    tree[:, BH2_CHILD_0_IDX:BH2_NUM_COLS] = -1.0

    if num_bodies == 0:
        return tree[:0]

    body_indices = np.arange(num_bodies, dtype=np.int64)
    scratch = np.empty(num_bodies, dtype=np.int64)

    stack_node = np.empty(256, dtype=np.int64)
    stack_start = np.empty(256, dtype=np.int64)
    stack_end = np.empty(256, dtype=np.int64)
    stack_x = np.empty(256, dtype=np.float64)
    stack_y = np.empty(256, dtype=np.float64)
    stack_size = np.empty(256, dtype=np.float64)
    stack_depth = np.empty(256, dtype=np.int64)

    stack_node[0] = 0
    stack_start[0] = 0
    stack_end[0] = num_bodies
    stack_x[0] = min_x
    stack_y[0] = min_y
    stack_size[0] = size
    stack_depth[0] = 0
    sp = 1
    node_counter = 1

    counts = np.empty(4, dtype=np.int64)
    offsets = np.empty(4, dtype=np.int64)
    write_pos = np.empty(4, dtype=np.int64)

    while sp > 0:
        sp -= 1
        node_idx = stack_node[sp]
        start = stack_start[sp]
        end = stack_end[sp]
        nx = stack_x[sp]
        ny = stack_y[sp]
        nsize = stack_size[sp]
        depth = stack_depth[sp]

        count = end - start
        if count == 1:
            b = body_indices[start]
            tree[node_idx, BH2_MASS_IDX] = masses[b]
            tree[node_idx, BH2_COM_X_IDX] = positions[b, 0]
            tree[node_idx, BH2_COM_Y_IDX] = positions[b, 1]
            continue

        total_mass = 0.0
        weighted_x = 0.0
        weighted_y = 0.0
        for k in range(start, end):
            b = body_indices[k]
            m = masses[b]
            total_mass += m
            weighted_x += positions[b, 0] * m
            weighted_y += positions[b, 1] * m

        tree[node_idx, BH2_MASS_IDX] = total_mass
        tree[node_idx, BH2_COM_X_IDX] = weighted_x / total_mass
        tree[node_idx, BH2_COM_Y_IDX] = weighted_y / total_mass

        if depth >= BH2_MAX_DEPTH:
            continue

        half = nsize * 0.5
        mid_x = nx + half
        mid_y = ny + half

        counts[0] = 0
        counts[1] = 0
        counts[2] = 0
        counts[3] = 0
        for k in range(start, end):
            b = body_indices[k]
            q = (1 if positions[b, 0] >= mid_x else 0) + (2 if positions[b, 1] >= mid_y else 0)
            counts[q] += 1

        offsets[0] = start
        offsets[1] = start + counts[0]
        offsets[2] = offsets[1] + counts[1]
        offsets[3] = offsets[2] + counts[2]

        write_pos[0] = offsets[0]
        write_pos[1] = offsets[1]
        write_pos[2] = offsets[2]
        write_pos[3] = offsets[3]

        for k in range(start, end):
            b = body_indices[k]
            q = (1 if positions[b, 0] >= mid_x else 0) + (2 if positions[b, 1] >= mid_y else 0)
            scratch[write_pos[q]] = b
            write_pos[q] += 1

        for k in range(start, end):
            body_indices[k] = scratch[k]

        for q in range(4):
            c = counts[q]
            if c > 0:
                child_idx = node_counter
                node_counter += 1
                tree[node_idx, BH2_CHILD_0_IDX + q] = float(child_idx)

                stack_node[sp] = child_idx
                stack_start[sp] = offsets[q]
                stack_end[sp] = offsets[q] + c
                stack_x[sp] = mid_x if (q & 1) else nx
                stack_y[sp] = mid_y if (q & 2) else ny
                stack_size[sp] = half
                stack_depth[sp] = depth + 1
                sp += 1

    return tree[:node_counter]


# ===========================================================================
# 2. SFC Pre-Order Quadtree (5 columns, binary search + bottom-up CoM)
# ===========================================================================
@njit
def _lower_bound_digit(codes, start, end, shift, target_q):
    """Binary search for the first index k in [start, end) with ((codes[k] >> shift) & 3) >= target_q."""
    lo = start
    hi = end
    while lo < hi:
        mid = (lo + hi) >> 1
        q = (codes[mid] >> shift) & np.uint64(3)
        if q < target_q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit
def _split_by_quadrant(codes, start, end, depth):
    """Return split boundaries (b1, b2, b3) partitioning [start, end) by depth-d SFC digit."""
    shift = np.uint64(2 * (SFC_BITS - 1 - depth))
    q_first = (codes[start] >> shift) & np.uint64(3)
    q_last = (codes[end - 1] >> shift) & np.uint64(3)

    if q_first == q_last:
        b1 = end if q_first == np.uint64(0) else start
        b2 = end if q_first <= np.uint64(1) else start
        b3 = end if q_first <= np.uint64(2) else start
        return b1, b2, b3

    b1 = _lower_bound_digit(codes, start, end, shift, np.uint64(1)) if q_first < np.uint64(1) else start
    b2 = _lower_bound_digit(codes, b1, end, shift, np.uint64(2)) if q_last >= np.uint64(2) else end
    b3 = _lower_bound_digit(codes, b2, end, shift, np.uint64(3)) if q_last >= np.uint64(3) else end
    return b1, b2, b3


@njit
def _aggregate_children_com(tree, parent_idx, skip_end):
    """Aggregate mass and CoM of ``parent_idx`` from its direct children in O(1) time."""
    c = parent_idx + 1
    total_mass = 0.0
    wx = 0.0
    wy = 0.0
    while c < skip_end:
        cm = tree[c, MASS_IDX]
        total_mass += cm
        wx += tree[c, COM_X_IDX] * cm
        wy += tree[c, COM_Y_IDX] * cm
        c = int(tree[c, SKIP_IDX])
    tree[parent_idx, MASS_IDX] = total_mass
    tree[parent_idx, COM_X_IDX] = wx / total_mass
    tree[parent_idx, COM_Y_IDX] = wy / total_mass


@njit
def create_quadtree_sfc(positions, masses, codes, size, theta):
    """Build a compact 5-column pre-order quadtree from SFC-sorted bodies (Morton or Hilbert)."""
    num_bodies = len(positions)
    max_nodes = max(num_bodies * 8, 64)
    tree = np.empty((max_nodes, PREORDER_NUM_COLS), dtype=np.float64)

    if num_bodies == 0:
        return tree[:0]

    eff_theta = theta if theta > 1e-12 else 1e-12
    inv_theta_sq = 1.0 / (eff_theta * eff_theta)

    stack_start = np.empty(256, dtype=np.int64)
    stack_end = np.empty(256, dtype=np.int64)
    stack_depth = np.empty(256, dtype=np.int64)
    stack_width = np.empty(256, dtype=np.float64)

    stack_start[0] = 0
    stack_end[0] = num_bodies
    stack_depth[0] = 0
    stack_width[0] = size
    sp = 1
    node_counter = 0

    while sp > 0:
        sp -= 1
        start = stack_start[sp]
        end = stack_end[sp]

        if start == -1:
            # Completion marker: finalize skip pointer and aggregate children bottom-up
            tree[end, SKIP_IDX] = float(node_counter)
            _aggregate_children_com(tree, end, node_counter)
            continue

        depth = stack_depth[sp]
        width = stack_width[sp]
        node_idx = node_counter
        node_counter += 1

        count = end - start
        if count == 1:
            tree[node_idx, MASS_IDX] = masses[start]
            tree[node_idx, COM_X_IDX] = positions[start, 0]
            tree[node_idx, COM_Y_IDX] = positions[start, 1]
            tree[node_idx, CRIT_R2_IDX] = 0.0
            tree[node_idx, SKIP_IDX] = float(node_counter)
            continue

        tree[node_idx, CRIT_R2_IDX] = width * width * inv_theta_sq

        if depth >= SFC_BITS:
            total_mass = 0.0
            wx = 0.0
            wy = 0.0
            for k in range(start, end):
                m = masses[k]
                total_mass += m
                wx += positions[k, 0] * m
                wy += positions[k, 1] * m
            tree[node_idx, MASS_IDX] = total_mass
            tree[node_idx, COM_X_IDX] = wx / total_mass
            tree[node_idx, COM_Y_IDX] = wy / total_mass
            tree[node_idx, SKIP_IDX] = float(node_counter)
            continue

        stack_start[sp] = -1
        stack_end[sp] = node_idx
        sp += 1

        b1, b2, b3 = _split_by_quadrant(codes, start, end, depth)
        half = width * 0.5
        next_depth = depth + 1

        if end > b3:
            stack_start[sp] = b3
            stack_end[sp] = end
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1
        if b3 > b2:
            stack_start[sp] = b2
            stack_end[sp] = b3
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1
        if b2 > b1:
            stack_start[sp] = b1
            stack_end[sp] = b2
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1
        if b1 > start:
            stack_start[sp] = start
            stack_end[sp] = b1
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1

    return tree[:node_counter]


# ===========================================================================
# 3. Temporal Coherence: SFC Pre-Order Quadtree with Node Ranges + O(N) Refit
# ===========================================================================
@njit
def create_quadtree_sfc_with_ranges(positions, masses, codes, size, theta):
    """Build a 5-column pre-order SFC quadtree and record [start, end) ranges for refitting."""
    num_bodies = len(positions)
    max_nodes = max(num_bodies * 8, 64)
    tree = np.empty((max_nodes, PREORDER_NUM_COLS), dtype=np.float64)
    node_ranges = np.empty((max_nodes, 2), dtype=np.int64)

    if num_bodies == 0:
        return tree[:0], node_ranges[:0]

    eff_theta = theta if theta > 1e-12 else 1e-12
    inv_theta_sq = 1.0 / (eff_theta * eff_theta)

    stack_start = np.empty(256, dtype=np.int64)
    stack_end = np.empty(256, dtype=np.int64)
    stack_depth = np.empty(256, dtype=np.int64)
    stack_width = np.empty(256, dtype=np.float64)

    stack_start[0] = 0
    stack_end[0] = num_bodies
    stack_depth[0] = 0
    stack_width[0] = size
    sp = 1
    node_counter = 0

    while sp > 0:
        sp -= 1
        start = stack_start[sp]
        end = stack_end[sp]

        if start == -1:
            tree[end, SKIP_IDX] = float(node_counter)
            _aggregate_children_com(tree, end, node_counter)
            continue

        depth = stack_depth[sp]
        width = stack_width[sp]
        node_idx = node_counter
        node_counter += 1

        node_ranges[node_idx, 0] = start
        node_ranges[node_idx, 1] = end

        count = end - start
        if count == 1:
            tree[node_idx, MASS_IDX] = masses[start]
            tree[node_idx, COM_X_IDX] = positions[start, 0]
            tree[node_idx, COM_Y_IDX] = positions[start, 1]
            tree[node_idx, CRIT_R2_IDX] = 0.0
            tree[node_idx, SKIP_IDX] = float(node_counter)
            continue

        tree[node_idx, CRIT_R2_IDX] = width * width * inv_theta_sq

        if depth >= SFC_BITS:
            total_mass = 0.0
            wx = 0.0
            wy = 0.0
            for k in range(start, end):
                m = masses[k]
                total_mass += m
                wx += positions[k, 0] * m
                wy += positions[k, 1] * m
            tree[node_idx, MASS_IDX] = total_mass
            tree[node_idx, COM_X_IDX] = wx / total_mass
            tree[node_idx, COM_Y_IDX] = wy / total_mass
            tree[node_idx, SKIP_IDX] = float(node_counter)
            continue

        stack_start[sp] = -1
        stack_end[sp] = node_idx
        sp += 1

        b1, b2, b3 = _split_by_quadrant(codes, start, end, depth)
        half = width * 0.5
        next_depth = depth + 1

        if end > b3:
            stack_start[sp] = b3
            stack_end[sp] = end
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1
        if b3 > b2:
            stack_start[sp] = b2
            stack_end[sp] = b3
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1
        if b2 > b1:
            stack_start[sp] = b1
            stack_end[sp] = b2
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1
        if b1 > start:
            stack_start[sp] = start
            stack_end[sp] = b1
            stack_depth[sp] = next_depth
            stack_width[sp] = half
            sp += 1

    return tree[:node_counter], node_ranges[:node_counter]


@njit
def refit_quadtree(tree, node_ranges, positions, masses):
    """Update node masses and CoMs in-place in reverse pre-order (strictly O(N), zero cancellation)."""
    num_nodes = len(tree)
    for i in range(num_nodes - 1, -1, -1):
        skip = int(tree[i, SKIP_IDX])
        if skip == i + 1:
            start = node_ranges[i, 0]
            end = node_ranges[i, 1]
            if end - start == 1:
                tree[i, MASS_IDX] = masses[start]
                tree[i, COM_X_IDX] = positions[start, 0]
                tree[i, COM_Y_IDX] = positions[start, 1]
            else:
                total_mass = 0.0
                wx = 0.0
                wy = 0.0
                for k in range(start, end):
                    m = masses[k]
                    total_mass += m
                    wx += positions[k, 0] * m
                    wy += positions[k, 1] * m
                tree[i, MASS_IDX] = total_mass
                tree[i, COM_X_IDX] = wx / total_mass
                tree[i, COM_Y_IDX] = wy / total_mass
        else:
            _aggregate_children_com(tree, i, skip)


# ===========================================================================
# 4. 4-ary Quartile BVH (5 columns, tight AABB side length, O(N) build)
# ===========================================================================
@njit
def create_bvh_quartile_4ary(positions, masses, theta, use_bmax=False):
    """Build a balanced 4-ary BVH over SFC-sorted bodies in the shared 5-column pre-order layout."""
    num_bodies = len(positions)
    if num_bodies == 0:
        return np.empty((0, PREORDER_NUM_COLS), dtype=np.float64)

    max_nodes = max(num_bodies * 2 + 4, 16)
    tree = np.empty((max_nodes, PREORDER_NUM_COLS), dtype=np.float64)
    aabb = np.empty((max_nodes, 4), dtype=np.float64)  # [min_x, max_x, min_y, max_y]

    eff_theta = theta if theta > 1e-12 else 1e-12
    inv_theta_sq = 1.0 / (eff_theta * eff_theta)

    stack_start = np.empty(256, dtype=np.int64)
    stack_end = np.empty(256, dtype=np.int64)
    stack_start[0] = 0
    stack_end[0] = num_bodies
    sp = 1
    node_counter = 0

    while sp > 0:
        sp -= 1
        start = stack_start[sp]
        end = stack_end[sp]

        if start == -1:
            p = end
            tree[p, SKIP_IDX] = float(node_counter)

            c = p + 1
            total_mass = 0.0
            wx = 0.0
            wy = 0.0
            min_x = aabb[c, 0]
            max_x = aabb[c, 1]
            min_y = aabb[c, 2]
            max_y = aabb[c, 3]

            while c < node_counter:
                cm = tree[c, MASS_IDX]
                total_mass += cm
                wx += tree[c, COM_X_IDX] * cm
                wy += tree[c, COM_Y_IDX] * cm
                if aabb[c, 0] < min_x:
                    min_x = aabb[c, 0]
                if aabb[c, 1] > max_x:
                    max_x = aabb[c, 1]
                if aabb[c, 2] < min_y:
                    min_y = aabb[c, 2]
                if aabb[c, 3] > max_y:
                    max_y = aabb[c, 3]
                c = int(tree[c, SKIP_IDX])

            aabb[p, 0] = min_x
            aabb[p, 1] = max_x
            aabb[p, 2] = min_y
            aabb[p, 3] = max_y

            com_x = wx / total_mass
            com_y = wy / total_mass
            tree[p, MASS_IDX] = total_mass
            tree[p, COM_X_IDX] = com_x
            tree[p, COM_Y_IDX] = com_y

            if use_bmax:
                rx = (com_x - min_x) if (com_x - min_x) > (max_x - com_x) else (max_x - com_x)
                ry = (com_y - min_y) if (com_y - min_y) > (max_y - com_y) else (max_y - com_y)
                tree[p, CRIT_R2_IDX] = (rx * rx + ry * ry) * inv_theta_sq
            else:
                dx_box = max_x - min_x
                dy_box = max_y - min_y
                s_box = dx_box if dx_box > dy_box else dy_box
                tree[p, CRIT_R2_IDX] = s_box * s_box * inv_theta_sq
            continue

        node_idx = node_counter
        node_counter += 1
        count = end - start

        if count == 1:
            px = positions[start, 0]
            py = positions[start, 1]
            tree[node_idx, MASS_IDX] = masses[start]
            tree[node_idx, COM_X_IDX] = px
            tree[node_idx, COM_Y_IDX] = py
            tree[node_idx, CRIT_R2_IDX] = 0.0
            tree[node_idx, SKIP_IDX] = float(node_counter)
            aabb[node_idx, 0] = px
            aabb[node_idx, 1] = px
            aabb[node_idx, 2] = py
            aabb[node_idx, 3] = py
            continue

        stack_start[sp] = -1
        stack_end[sp] = node_idx
        sp += 1

        k = 4 if count >= 4 else count
        for child_i in range(k - 1, -1, -1):
            c_start = start + (child_i * count) // k
            c_end = start + ((child_i + 1) * count) // k
            stack_start[sp] = c_start
            stack_end[sp] = c_end
            sp += 1

    return tree[:node_counter]



# ===========================================================================
# 5. 4-ary 1D-SAH BVH (5 columns, two-stage binary perimeter-SAH, O(N log N))
# ===========================================================================


@njit
def _find_best_split_1d_sah(positions, start, end, suf_aabb):
    """Find split index m in (start, end) minimizing n_L * P(B_L) + n_R * P(B_R)."""
    last = end - 1
    sx0 = positions[last, 0]
    sx1 = sx0
    sy0 = positions[last, 1]
    sy1 = sy0
    suf_aabb[last, 0] = sx0
    suf_aabb[last, 1] = sx1
    suf_aabb[last, 2] = sy0
    suf_aabb[last, 3] = sy1

    for i in range(last - 1, start - 1, -1):
        x = positions[i, 0]
        y = positions[i, 1]
        if x < sx0:
            sx0 = x
        elif x > sx1:
            sx1 = x
        if y < sy0:
            sy0 = y
        elif y > sy1:
            sy1 = y
        suf_aabb[i, 0] = sx0
        suf_aabb[i, 1] = sx1
        suf_aabb[i, 2] = sy0
        suf_aabb[i, 3] = sy1

    mid_target = (start + end) >> 1
    if (sx1 - sx0) + (sy1 - sy0) <= 0.0:
        return mid_target

    px0 = positions[start, 0]
    px1 = px0
    py0 = positions[start, 1]
    py1 = py0

    best_split = mid_target
    best_cost = np.inf

    for m in range(start + 1, end):
        p_l = (px1 - px0) + (py1 - py0)
        p_r = (suf_aabb[m, 1] - suf_aabb[m, 0]) + (suf_aabb[m, 3] - suf_aabb[m, 2])
        cost = (m - start) * p_l + (end - m) * p_r

        if cost < best_cost or (
            cost == best_cost and abs(m - mid_target) < abs(best_split - mid_target)
        ):
            best_cost = cost
            best_split = m

        x = positions[m, 0]
        y = positions[m, 1]
        if x < px0:
            px0 = x
        elif x > px1:
            px1 = x
        if y < py0:
            py0 = y
        elif y > py1:
            py1 = y

    return best_split


@njit
def create_bvh_sah_4ary(positions, masses, theta, use_bmax=False):
    """Build a 4-ary BVH over SFC-sorted bodies using two-stage 1D perimeter-SAH splits."""
    num_bodies = len(positions)
    if num_bodies == 0:
        return np.empty((0, PREORDER_NUM_COLS), dtype=np.float64)

    max_nodes = max(num_bodies * 2 + 4, 16)
    tree = np.empty((max_nodes, PREORDER_NUM_COLS), dtype=np.float64)
    aabb = np.empty((max_nodes, 4), dtype=np.float64)      # [min_x, max_x, min_y, max_y]
    suf_aabb = np.empty((num_bodies, 4), dtype=np.float64)  # Reusable suffix AABB scratch

    eff_theta = theta if theta > 1e-12 else 1e-12
    inv_theta_sq = 1.0 / (eff_theta * eff_theta)

    max_sah_depth = 60
    stack_start = np.empty(512, dtype=np.int64)
    stack_end = np.empty(512, dtype=np.int64)
    stack_depth = np.empty(512, dtype=np.int64)

    stack_start[0] = 0
    stack_end[0] = num_bodies
    stack_depth[0] = 0
    sp = 1
    node_counter = 0

    while sp > 0:
        sp -= 1
        start = stack_start[sp]
        end = stack_end[sp]
        depth = stack_depth[sp]

        # Completion marker: aggregate mass, CoM, tight AABB, and crit_r2 from direct children
        if start == -1:
            p = end
            tree[p, SKIP_IDX] = float(node_counter)

            c = p + 1
            total_mass = 0.0
            wx = 0.0
            wy = 0.0
            min_x = aabb[c, 0]
            max_x = aabb[c, 1]
            min_y = aabb[c, 2]
            max_y = aabb[c, 3]

            while c < node_counter:
                cm = tree[c, MASS_IDX]
                total_mass += cm
                wx += tree[c, COM_X_IDX] * cm
                wy += tree[c, COM_Y_IDX] * cm
                if aabb[c, 0] < min_x:
                    min_x = aabb[c, 0]
                if aabb[c, 1] > max_x:
                    max_x = aabb[c, 1]
                if aabb[c, 2] < min_y:
                    min_y = aabb[c, 2]
                if aabb[c, 3] > max_y:
                    max_y = aabb[c, 3]
                c = int(tree[c, SKIP_IDX])

            aabb[p, 0] = min_x
            aabb[p, 1] = max_x
            aabb[p, 2] = min_y
            aabb[p, 3] = max_y

            com_x = wx / total_mass
            com_y = wy / total_mass
            tree[p, MASS_IDX] = total_mass
            tree[p, COM_X_IDX] = com_x
            tree[p, COM_Y_IDX] = com_y

            if use_bmax:
                rx = (com_x - min_x) if (com_x - min_x) > (max_x - com_x) else (max_x - com_x)
                ry = (com_y - min_y) if (com_y - min_y) > (max_y - com_y) else (max_y - com_y)
                tree[p, CRIT_R2_IDX] = (rx * rx + ry * ry) * inv_theta_sq
            else:
                dx_box = max_x - min_x
                dy_box = max_y - min_y
                s_box = dx_box if dx_box > dy_box else dy_box
                tree[p, CRIT_R2_IDX] = s_box * s_box * inv_theta_sq
            continue

        node_idx = node_counter
        node_counter += 1
        count = end - start

        # Single-body leaf
        if count == 1:
            px = positions[start, 0]
            py = positions[start, 1]
            tree[node_idx, MASS_IDX] = masses[start]
            tree[node_idx, COM_X_IDX] = px
            tree[node_idx, COM_Y_IDX] = py
            tree[node_idx, CRIT_R2_IDX] = 0.0
            tree[node_idx, SKIP_IDX] = float(node_counter)
            aabb[node_idx, 0] = px
            aabb[node_idx, 1] = px
            aabb[node_idx, 2] = py
            aabb[node_idx, 3] = py
            continue

        # Push completion marker first
        stack_start[sp] = -1
        stack_end[sp] = node_idx
        stack_depth[sp] = depth
        sp += 1

        next_depth = depth + 1

        # Small nodes (<= 4 bodies): emit direct leaves in reverse order
        if count <= 4:
            for i in range(end - 1, start - 1, -1):
                stack_start[sp] = i
                stack_end[sp] = i + 1
                stack_depth[sp] = next_depth
                sp += 1
            continue

        # Depth safeguard: fall back to balanced quartiles if SAH chain gets too deep
        if depth >= max_sah_depth:
            for child_i in range(3, -1, -1):
                stack_start[sp] = start + (child_i * count) // 4
                stack_end[sp] = start + ((child_i + 1) * count) // 4
                stack_depth[sp] = next_depth
                sp += 1
            continue

        # Two-stage binary 1D SAH: split [start, end) at mid, then split each half if len > 1
        mid = _find_best_split_1d_sah(positions, start, end, suf_aabb)

        # Push right half's children first (popped after left half)
        if end - mid > 1:
            s3 = _find_best_split_1d_sah(positions, mid, end, suf_aabb)
            stack_start[sp] = s3
            stack_end[sp] = end
            stack_depth[sp] = next_depth
            sp += 1

            stack_start[sp] = mid
            stack_end[sp] = s3
            stack_depth[sp] = next_depth
            sp += 1
        else:
            stack_start[sp] = mid
            stack_end[sp] = end
            stack_depth[sp] = next_depth
            sp += 1

        # Push left half's children last (popped first -> preserves Hilbert pre-order)
        if mid - start > 1:
            s1 = _find_best_split_1d_sah(positions, start, mid, suf_aabb)
            stack_start[sp] = s1
            stack_end[sp] = mid
            stack_depth[sp] = next_depth
            sp += 1

            stack_start[sp] = start
            stack_end[sp] = s1
            stack_depth[sp] = next_depth
            sp += 1
        else:
            stack_start[sp] = start
            stack_end[sp] = mid
            stack_depth[sp] = next_depth
            sp += 1

    return tree[:node_counter]



# ===========================================================================
# 6. 4-ary SFC Bit-Split BVH (Path-Compressed Tight-AABB Quadtree)
# ===========================================================================


@njit
def _highest_2bit_shift(diff):
    """Return the even bit shift (0, 2, ..., 62) of the highest non-zero 2-bit digit in uint64 diff."""
    shift = np.int64(0)
    if (diff >> np.uint64(32)) != np.uint64(0):
        diff >>= np.uint64(32)
        shift += 32
    if (diff >> np.uint64(16)) != np.uint64(0):
        diff >>= np.uint64(16)
        shift += 16
    if (diff >> np.uint64(8)) != np.uint64(0):
        diff >>= np.uint64(8)
        shift += 8
    if (diff >> np.uint64(4)) != np.uint64(0):
        diff >>= np.uint64(4)
        shift += 4
    if (diff >> np.uint64(2)) != np.uint64(0):
        shift += 2
    return shift


@njit
def create_bvh_sfc_4ary(positions, masses, codes, theta, use_bmax=False):
    """Build a 4-ary path-compressed tight-AABB BVH using 2-bit SFC key prefixes."""
    num_bodies = len(positions)
    if num_bodies == 0:
        return np.empty((0, PREORDER_NUM_COLS), dtype=np.float64)

    max_nodes = max(num_bodies * 2 + 4, 16)
    tree = np.empty((max_nodes, PREORDER_NUM_COLS), dtype=np.float64)
    aabb = np.empty((max_nodes, 4), dtype=np.float64)  # [min_x, max_x, min_y, max_y]

    eff_theta = theta if theta > 1e-12 else 1e-12
    inv_theta_sq = 1.0 / (eff_theta * eff_theta)

    stack_start = np.empty(256, dtype=np.int64)
    stack_end = np.empty(256, dtype=np.int64)
    stack_start[0] = 0
    stack_end[0] = num_bodies
    sp = 1
    node_counter = 0

    while sp > 0:
        sp -= 1
        start = stack_start[sp]
        end = stack_end[sp]

        # Completion marker: aggregate mass, CoM, tight AABB, and crit_r2 from direct children
        if start == -1:
            p = end
            tree[p, SKIP_IDX] = float(node_counter)

            c = p + 1
            total_mass = 0.0
            wx = 0.0
            wy = 0.0
            min_x = aabb[c, 0]
            max_x = aabb[c, 1]
            min_y = aabb[c, 2]
            max_y = aabb[c, 3]

            while c < node_counter:
                cm = tree[c, MASS_IDX]
                total_mass += cm
                wx += tree[c, COM_X_IDX] * cm
                wy += tree[c, COM_Y_IDX] * cm
                if aabb[c, 0] < min_x:
                    min_x = aabb[c, 0]
                if aabb[c, 1] > max_x:
                    max_x = aabb[c, 1]
                if aabb[c, 2] < min_y:
                    min_y = aabb[c, 2]
                if aabb[c, 3] > max_y:
                    max_y = aabb[c, 3]
                c = int(tree[c, SKIP_IDX])

            aabb[p, 0] = min_x
            aabb[p, 1] = max_x
            aabb[p, 2] = min_y
            aabb[p, 3] = max_y

            com_x = wx / total_mass
            com_y = wy / total_mass
            tree[p, MASS_IDX] = total_mass
            tree[p, COM_X_IDX] = com_x
            tree[p, COM_Y_IDX] = com_y

            if use_bmax:
                rx = (com_x - min_x) if (com_x - min_x) > (max_x - com_x) else (max_x - com_x)
                ry = (com_y - min_y) if (com_y - min_y) > (max_y - com_y) else (max_y - com_y)
                tree[p, CRIT_R2_IDX] = (rx * rx + ry * ry) * inv_theta_sq
            else:
                dx_box = max_x - min_x
                dy_box = max_y - min_y
                s_box = dx_box if dx_box > dy_box else dy_box
                tree[p, CRIT_R2_IDX] = s_box * s_box * inv_theta_sq
            continue

        node_idx = node_counter
        node_counter += 1
        count = end - start

        # Single-body leaf
        if count == 1:
            px = positions[start, 0]
            py = positions[start, 1]
            tree[node_idx, MASS_IDX] = masses[start]
            tree[node_idx, COM_X_IDX] = px
            tree[node_idx, COM_Y_IDX] = py
            tree[node_idx, CRIT_R2_IDX] = 0.0
            tree[node_idx, SKIP_IDX] = float(node_counter)
            aabb[node_idx, 0] = px
            aabb[node_idx, 1] = px
            aabb[node_idx, 2] = py
            aabb[node_idx, 3] = py
            continue

        # Push completion marker first
        stack_start[sp] = -1
        stack_end[sp] = node_idx
        sp += 1

        # 2-body fast path: always splits into two direct leaves
        if count == 2:
            stack_start[sp] = start + 1
            stack_end[sp] = end
            sp += 1
            stack_start[sp] = start
            stack_end[sp] = start + 1
            sp += 1
            continue

        diff = codes[start] ^ codes[end - 1]

        # Identical quantized SFC keys: fall back to balanced quartile split
        if diff == np.uint64(0):
            k = 4 if count >= 4 else count
            for child_i in range(k - 1, -1, -1):
                stack_start[sp] = start + (child_i * count) // k
                stack_end[sp] = start + ((child_i + 1) * count) // k
                sp += 1
            continue

        shift = _highest_2bit_shift(diff)
        q_first = (codes[start] >> shift) & np.uint64(3)
        q_last = (codes[end - 1] >> shift) & np.uint64(3)

        # Locate quadrant split boundaries; q_first < q_last is guaranteed
        if q_first == np.uint64(0):
            s1 = _lower_bound_digit(codes, start, end, shift, np.uint64(1))
        else:
            s1 = start

        if q_last >= np.uint64(2):
            if q_first < np.uint64(2):
                s2 = _lower_bound_digit(codes, s1, end, shift, np.uint64(2))
            else:
                s2 = s1
        else:
            s2 = end

        if q_last == np.uint64(3):
            s3 = _lower_bound_digit(codes, s2, end, shift, np.uint64(3))
        else:
            s3 = end

        # Push non-empty children in reverse order (3 -> 2 -> 1 -> 0) to preserve SFC pre-order
        if end > s3:
            stack_start[sp] = s3
            stack_end[sp] = end
            sp += 1
        if s3 > s2:
            stack_start[sp] = s2
            stack_end[sp] = s3
            sp += 1
        if s2 > s1:
            stack_start[sp] = s1
            stack_end[sp] = s2
            sp += 1
        if s1 > start:
            stack_start[sp] = start
            stack_end[sp] = s1
            sp += 1

    return tree[:node_counter]