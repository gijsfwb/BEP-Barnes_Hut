"""Verification suite checking SFC bijectivity and numerical equivalence across all solvers."""

import numpy as np

from nbody.constants import G, SOFTENING, THETA
from nbody.forces import (
    get_accelerations_and_pe_bf,
    get_accelerations_and_pe_bh2,
    get_accelerations_and_pe_preorder,
)
from nbody.initial_conditions import generate_initial_state
from nbody.integrators import compute_bounds, compute_total_momentum
from nbody.sfc import (
    _xy_to_hilbert_31,
    argsort_and_permute,
    compute_hilbert_codes,
    compute_morton_codes,
)
from nbody.trees import (
    create_bvh_quartile_4ary,
    create_quadtree_bh2,
    create_quadtree_sfc,
    create_quadtree_sfc_with_ranges,
    refit_quadtree,
    create_bvh_sah_4ary
)


def test_hilbert_locality_and_bijectivity():
    """Verify SW-start Hilbert keys are bijective on a 16x16 grid and consecutive points are unit-adjacent."""
    bits = 4
    n = 1 << bits
    shift = 31 - bits
    pts = []
    for ix in range(n):
        for iy in range(n):
            h = int(_xy_to_hilbert_31(ix << shift, iy << shift)) >> (2 * shift)
            pts.append((h, ix, iy))
    pts.sort(key=lambda t: t[0])
    assert [p[0] for p in pts] == list(range(n * n)), "Hilbert mapping is not bijective"
    assert (pts[0][1], pts[0][2]) == (0, 0), "Hilbert curve does not start at SW (0, 0)"
    for k in range(len(pts) - 1):
        manh = abs(pts[k + 1][1] - pts[k][1]) + abs(pts[k + 1][2] - pts[k][2])
        assert manh == 1, f"Hilbert jump at step {k}: Manhattan distance = {manh}"


def test_zero_initial_momentum():
    _, vel, masses = generate_initial_state(250)
    px, py = compute_total_momentum(vel, masses)
    assert np.hypot(px, py) < 1e-10, f"Non-zero initial momentum: ({px}, {py})"


def test_bh2_morton_hilbert_equivalence():
    """Verify BH2, Morton pre-order, and Hilbert pre-order agree to machine precision."""
    pos, vel, masses = generate_initial_state(200)
    min_x, min_y, size = compute_bounds(pos)

    tree_bh2 = create_quadtree_bh2(pos, masses, min_x, min_y, size)
    a_bh2, pe_bh2 = get_accelerations_and_pe_bh2(tree_bh2, pos, masses, size, THETA, G, SOFTENING)
    a_norm = np.linalg.norm(a_bh2, axis=1)

    for name, code_fn in [("Morton", compute_morton_codes), ("Hilbert", compute_hilbert_codes)]:
        codes = code_fn(pos, min_x, min_y, size)
        p_s, _, m_s, c_s, order = argsort_and_permute(pos, vel, masses, codes)
        tree = create_quadtree_sfc(p_s, m_s, c_s, size, THETA)
        a_s, pe = get_accelerations_and_pe_preorder(tree, p_s, m_s, G, SOFTENING)
        a = np.empty_like(a_s)
        a[order] = a_s

        max_rel_a = float(np.max(np.linalg.norm(a - a_bh2, axis=1) / a_norm))
        rel_pe = abs(pe - pe_bh2) / abs(pe_bh2)
        assert max_rel_a < 1e-13, f"{name} accel mismatch vs BH2: {max_rel_a:.2e}"
        assert rel_pe < 1e-13, f"{name} PE mismatch vs BH2: {rel_pe:.2e}"


def test_theta_zero_matches_brute_force():
    """Verify BH2, Morton pre-order, Hilbert pre-order, and 4-ary BVH match O(N^2) BF as theta -> 0."""
    pos, vel, masses = generate_initial_state(100)
    min_x, min_y, size = compute_bounds(pos)
    a_bf, pe_bf = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
    a_norm = np.linalg.norm(a_bf, axis=1)

    t_bh2 = create_quadtree_bh2(pos, masses, min_x, min_y, size)
    a_bh2, pe_bh2 = get_accelerations_and_pe_bh2(t_bh2, pos, masses, size, 0.0, G, SOFTENING)
    assert np.max(np.linalg.norm(a_bh2 - a_bf, axis=1) / a_norm) < 1e-13
    assert abs(pe_bh2 - pe_bf) / abs(pe_bf) < 1e-13

    for code_fn in (compute_morton_codes, compute_hilbert_codes):
        codes = code_fn(pos, min_x, min_y, size)
        p_s, _, m_s, c_s, order = argsort_and_permute(pos, vel, masses, codes)
        t_sfc = create_quadtree_sfc(p_s, m_s, c_s, size, 0.0)
        a_s, pe = get_accelerations_and_pe_preorder(t_sfc, p_s, m_s, G, SOFTENING)
        a = np.empty_like(a_s)
        a[order] = a_s
        assert np.max(np.linalg.norm(a - a_bf, axis=1) / a_norm) < 1e-13
        assert abs(pe - pe_bf) / abs(pe_bf) < 1e-13

    codes = compute_hilbert_codes(pos, min_x, min_y, size)
    p_s, _, m_s, _, order = argsort_and_permute(pos, vel, masses, codes)
    t_bvh = create_bvh_quartile_4ary(p_s, m_s, 0.0)
    a_s, pe = get_accelerations_and_pe_preorder(t_bvh, p_s, m_s, G, SOFTENING)
    a = np.empty_like(a_s)
    a[order] = a_s
    assert np.max(np.linalg.norm(a - a_bf, axis=1) / a_norm) < 1e-13
    assert abs(pe - pe_bf) / abs(pe_bf) < 1e-13
    t_sah = create_bvh_sah_4ary(p_s, m_s, 0.0)
    a_s, pe = get_accelerations_and_pe_preorder(t_sah, p_s, m_s, G, SOFTENING)
    a = np.empty_like(a_s)
    a[order] = a_s
    assert np.max(np.linalg.norm(a - a_bf, axis=1) / a_norm) < 1e-13
    assert abs(pe - pe_bf) / abs(pe_bf) < 1e-13
    
    


def test_refit_matches_fresh_tree_on_static_positions():
    pos, vel, masses = generate_initial_state(150)
    min_x, min_y, size = compute_bounds(pos)
    codes = compute_morton_codes(pos, min_x, min_y, size)
    p_s, _, m_s, c_s, _ = argsort_and_permute(pos, vel, masses, codes)

    tree_ref, ranges = create_quadtree_sfc_with_ranges(p_s, m_s, c_s, size, THETA)
    tree_copy = tree_ref.copy()
    tree_copy[:, :3] = 0.0
    refit_quadtree(tree_copy, ranges, p_s, m_s)
    assert np.allclose(tree_copy, tree_ref, rtol=1e-15, atol=1e-15)


if __name__ == "__main__":
    test_hilbert_locality_and_bijectivity()
    print("[PASS] test_hilbert_locality_and_bijectivity")
    test_zero_initial_momentum()
    print("[PASS] test_zero_initial_momentum")
    test_bh2_morton_hilbert_equivalence()
    print("[PASS] test_bh2_morton_hilbert_equivalence")
    test_theta_zero_matches_brute_force()
    print("[PASS] test_theta_zero_matches_brute_force")
    test_refit_matches_fresh_tree_on_static_positions()
    print("[PASS] test_refit_matches_fresh_tree_on_static_positions")
    print("All tests passed!")
