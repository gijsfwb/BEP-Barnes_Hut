"""Space-filling curve (Morton and Hilbert) indexing and body permutation kernels.

All simulation SFCs follow the SW-start bottom-up coordinate convention:
(min_x, min_y) maps to integer grid coordinate (0, 0) and key 0.
"""

import numpy as np
from numba import njit


@njit
def _expand_bits_31(v):
    """Interleave zeros between the lower 31 bits of a uint64 integer."""
    x = np.uint64(v) & np.uint64(0x7FFFFFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
    x = (x | (x << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = (x | (x << np.uint64(2))) & np.uint64(0x3333333333333333)
    x = (x | (x << np.uint64(1))) & np.uint64(0x5555555555555555)
    return x


@njit
def compute_morton_codes(positions, min_x, min_y, size):
    """Compute 62-bit Z-order (Morton) keys on a 2^31 x 2^31 integer grid.

    Even bit positions encode x; odd bit positions encode y, matching the
    quadrant convention ``q = east + 2 * north`` (SW=0, SE=1, NW=2, NE=3).
    """
    num_bodies = len(positions)
    codes = np.empty(num_bodies, dtype=np.uint64)
    scale = 2147483648.0 / size  # 2^31 / size
    max_int = np.int64(2147483647)

    for i in range(num_bodies):
        ix = np.int64((positions[i, 0] - min_x) * scale)
        iy = np.int64((positions[i, 1] - min_y) * scale)
        if ix < 0:
            ix = 0
        elif ix > max_int:
            ix = max_int
        if iy < 0:
            iy = 0
        elif iy > max_int:
            iy = max_int
        codes[i] = _expand_bits_31(np.uint64(ix)) | (_expand_bits_31(np.uint64(iy)) << np.uint64(1))

    return codes


@njit
def _xy_to_hilbert_31(ix, iy):
    """Map 31-bit integer grid coordinates (ix, iy) to a 62-bit SW-start Hilbert index.

    Traverses SW (0) -> NW (1) -> NE (2) -> SE (3) at the coarsest level.
    """
    h = np.uint64(0)
    x = np.uint64(ix)
    y = np.uint64(iy)
    max_int = np.uint64(0x7FFFFFFF)

    for k in range(30, -1, -1):
        shift = np.uint64(k)
        rx = (x >> shift) & np.uint64(1)
        ry = (y >> shift) & np.uint64(1)
        h = (h << np.uint64(2)) | ((np.uint64(3) * rx) ^ ry)
        if ry == np.uint64(0):
            if rx == np.uint64(1):
                x ^= max_int
                y ^= max_int
            x, y = y, x

    return h


@njit
def _xy_to_closed_hilbert_31(ix, iy):
    """Map 31-bit grid coordinates (ix, iy) to a 62-bit center-endpoint closed Hilbert key.

    Depth 0 rotates the SW and SE sub-curves by 180 degrees while leaving NW and NE
    unchanged, producing a closed Hamiltonian cycle whose endpoints meet at the
    domain center: (2^30 - 1, 2^30 - 1) <-> (2^30, 2^30 - 1). Depths 1..30 use
    standard SW-start Hilbert recursion, preserving unit-step continuity and the
    2-bit-per-depth quadtree contiguous slice property.
    """
    x = np.uint64(ix)
    y = np.uint64(iy)
    max_int = np.uint64(0x7FFFFFFF)  # 2^31 - 1

    # Depth 0 (k = 30): 180-degree rotation in SW/SE, identity in NW/NE
    rx = (x >> np.uint64(30)) & np.uint64(1)
    ry = (y >> np.uint64(30)) & np.uint64(1)
    h = (np.uint64(3) * rx) ^ ry
    if ry == np.uint64(0):
        x ^= max_int
        y ^= max_int

    # Depths 1..30 (k = 29..0): standard Hilbert recursion inside each quadrant
    for k in range(29, -1, -1):
        shift = np.uint64(k)
        rx = (x >> shift) & np.uint64(1)
        ry = (y >> shift) & np.uint64(1)
        quad = (np.uint64(3) * rx) ^ ry
        h = (h << np.uint64(2)) | quad

        if ry == np.uint64(0):
            if rx == np.uint64(1):
                x ^= max_int
                y ^= max_int
            tmp = x
            x = y
            y = tmp

    return h


@njit
def compute_hilbert_codes(positions, min_x, min_y, size):
    """Compute 62-bit SW-start Hilbert keys on a 2^31 x 2^31 integer grid."""
    num_bodies = len(positions)
    codes = np.empty(num_bodies, dtype=np.uint64)
    scale = 2147483648.0 / size  # 2^31 / size
    max_int = np.int64(2147483647)

    for i in range(num_bodies):
        ix = np.int64((positions[i, 0] - min_x) * scale)
        iy = np.int64((positions[i, 1] - min_y) * scale)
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
def _xy_to_closed_hilbert_31(ix, iy):
    """Map 31-bit grid coordinates (ix, iy) to a 62-bit center-endpoint closed Hilbert key.

    Depth 0 rotates the SW and SE sub-curves by 180 degrees while leaving NW and NE
    unchanged, producing a closed Hamiltonian cycle whose endpoints meet at the
    domain center: (2^30 - 1, 2^30 - 1) <-> (2^30, 2^30 - 1). Depths 1..30 use
    standard SW-start Hilbert recursion, preserving unit-step continuity and the
    2-bit-per-depth quadtree contiguous slice property.
    """
    x = np.uint64(ix)
    y = np.uint64(iy)
    max_int = np.uint64(0x7FFFFFFF)  # 2^31 - 1

    # Depth 0 (k = 30): 180-degree rotation in SW/SE, identity in NW/NE
    rx = (x >> np.uint64(30)) & np.uint64(1)
    ry = (y >> np.uint64(30)) & np.uint64(1)
    h = (np.uint64(3) * rx) ^ ry
    if ry == np.uint64(0):
        x ^= max_int
        y ^= max_int

    # Depths 1..30 (k = 29..0): standard Hilbert recursion inside each quadrant
    for k in range(29, -1, -1):
        shift = np.uint64(k)
        rx = (x >> shift) & np.uint64(1)
        ry = (y >> shift) & np.uint64(1)
        quad = (np.uint64(3) * rx) ^ ry
        h = (h << np.uint64(2)) | quad

        if ry == np.uint64(0):
            if rx == np.uint64(1):
                x ^= max_int
                y ^= max_int
            tmp = x
            x = y
            y = tmp

    return h


@njit
def compute_closed_hilbert_codes(positions, min_x, min_y, size):
    """Compute 62-bit center-endpoint closed Hilbert keys on a 2^31 x 2^31 grid."""
    num_bodies = len(positions)
    codes = np.empty(num_bodies, dtype=np.uint64)
    scale = 2147483648.0 / size  # 2^31 / size
    max_int = np.int64(2147483647)

    for i in range(num_bodies):
        ix = np.int64((positions[i, 0] - min_x) * scale)
        iy = np.int64((positions[i, 1] - min_y) * scale)
        if ix < 0:
            ix = 0
        elif ix > max_int:
            ix = max_int
        if iy < 0:
            iy = 0
        elif iy > max_int:
            iy = max_int
        codes[i] = _xy_to_closed_hilbert_31(ix, iy)

    return codes

    
@njit
def permute_bodies(positions, velocities, masses, codes, order):
    """Permute particle state arrays and SFC keys according to ``order``."""
    n = len(order)
    new_pos = np.empty_like(positions)
    new_vel = np.empty_like(velocities)
    new_masses = np.empty_like(masses)
    new_codes = np.empty_like(codes)

    for i in range(n):
        src = order[i]
        new_pos[i, 0] = positions[src, 0]
        new_pos[i, 1] = positions[src, 1]
        new_vel[i, 0] = velocities[src, 0]
        new_vel[i, 1] = velocities[src, 1]
        new_masses[i] = masses[src]
        new_codes[i] = codes[src]

    return new_pos, new_vel, new_masses, new_codes


@njit
def argsort_and_permute(positions, velocities, masses, codes):
    """Sort bodies by precomputed SFC ``codes`` and return permuted arrays + sort order."""
    order = np.argsort(codes)
    new_pos, new_vel, new_masses, new_codes = permute_bodies(
        positions, velocities, masses, codes, order
    )
    return new_pos, new_vel, new_masses, new_codes, order


@njit
def sort_bodies_by_morton(positions, velocities, masses, min_x, min_y, size):
    """Compute Morton codes and physically reorder body arrays in Z-order."""
    codes = compute_morton_codes(positions, min_x, min_y, size)
    order = np.argsort(codes)
    new_pos, new_vel, new_masses, new_codes = permute_bodies(
        positions, velocities, masses, codes, order
    )
    return new_pos, new_vel, new_masses, new_codes


@njit
def sort_bodies_by_hilbert(positions, velocities, masses, min_x, min_y, size):
    """Compute Hilbert codes and physically reorder body arrays in Hilbert order."""
    codes = compute_hilbert_codes(positions, min_x, min_y, size)
    order = np.argsort(codes)
    new_pos, new_vel, new_masses, new_codes = permute_bodies(
        positions, velocities, masses, codes, order
    )
    return new_pos, new_vel, new_masses, new_codes


@njit
def sort_bodies_by_closed_hilbert(positions, velocities, masses, min_x, min_y, size):
    """Compute closed Hilbert codes and physically reorder body arrays."""
    codes = compute_closed_hilbert_codes(positions, min_x, min_y, size)
    order = np.argsort(codes)
    new_pos, new_vel, new_masses, new_codes = permute_bodies(
        positions, velocities, masses, codes, order
    )
    return new_pos, new_vel, new_masses, new_codes