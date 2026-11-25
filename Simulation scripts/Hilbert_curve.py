import numpy as np
from numba import njit


@njit
def _xy_to_hilbert_31(ix, iy):
    """
    Maps 31-bit integer grid coordinates (ix, iy) in [0, 2^31 - 1]^2
    to a 62-bit Hilbert curve index in [0, 2^62 - 1] stored in int64.
    """
    x = np.int64(ix)
    y = np.int64(iy)
    h = np.int64(0)
    max_int = np.int64((1 << 31) - 1)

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