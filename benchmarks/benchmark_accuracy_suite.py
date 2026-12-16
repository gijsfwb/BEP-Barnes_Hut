"""
Unified physical-accuracy benchmark suite for N-body tree implementations.

Supported initial conditions (--ic):
  - "black_hole"     : Central M=5000 black hole + orbiting stars (alias: "bh_disk")
  - "two_cluster"    : Equal-mass twin Gaussian clusters
  - "kuzmin_halo"    : Equilibrium Kuzmin disk + static logarithmic dark-matter halo
  - "kuzmin_self"    : Purely self-gravitating Kuzmin disk (no external halo)
  - "merger_headon"  : 20:1 unequal-mass Kuzmin merger, head-on (impact_param=0.0)
  - "merger_grazing" : 20:1 unequal-mass Kuzmin merger, grazing (impact_param=7.5)

Solver selection (--solvers):
  - "default"        : Curated per-suite solver sets (in_force / in_pareto / in_energy)
  - "closed_hilbert" : Standard Hilbert vs. Closed Hilbert (QT + Quartile/SAH/SFC BVHs)
  - "all"            : Every registered solver
  - comma-separated  : Specific solver keys or menu indices (e.g. "hilbert_bvh_q,closed_hilbert_bvh_q")

Sub-benchmarks (selectable via CLI flags or interactive prompt):
  --force   : Instantaneous force & PE error vs. theta (exact O(N^2) ref)
  --pareto  : Accuracy (RMS & 99th-pct) vs. runtime Pareto frontier (subsampled exact ref)
  --energy  : 2D (theta, dt) RMS exact energy drift & momentum drift comparison
"""

import argparse
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from numba import njit

from nbody.constants import BLACK_HOLE_MASS, DOMAIN_CENTER, G, SOFTENING, FIGURES_OUT_DIR
from nbody.forces import (
    get_accelerations_and_pe_bf,
    get_accelerations_and_pe_bh2,
    get_accelerations_and_pe_preorder,
)
from nbody.initial_conditions import (
    generate_initial_state,
    generate_kuzmin_disk,
    generate_kuzmin_merger_20to1,
    get_log_halo_accel_and_pe,
)
from nbody.integrators import compute_bounds, step_symplectic_euler
from nbody.sfc import argsort_and_permute, compute_hilbert_codes, compute_morton_codes
from nbody.trees import (
    create_bvh_quartile_4ary,
    create_bvh_sah_4ary,
    create_quadtree_bh2,
    create_quadtree_sfc,
)

try:
    from nbody.sfc import compute_closed_hilbert_codes
except ImportError:
    compute_closed_hilbert_codes = None

try:
    from nbody.trees import create_bvh_sfc_4ary
except ImportError:
    create_bvh_sfc_4ary = None

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)

# Shared logarithmic halo parameters matching simulations/animate.py
HALO_V0 = 12.0
HALO_RC = 7.5

IC_CHOICES = (
    "black_hole",
    "two_cluster",
    "kuzmin_halo",
    "kuzmin_self",
    "merger_headon",
    "merger_grazing",
)

IC_ALIASES = {
    "bh_disk": "black_hole",
}

IC_DISPLAY_NAMES = {
    "black_hole": "Black Hole Disk",
    "two_cluster": "Two-Cluster",
    "kuzmin_halo": "Kuzmin Disk + Halo",
    "kuzmin_self": "Kuzmin Disk (Self-Grav.)",
    "merger_headon": "20:1 Merger (Head-On)",
    "merger_grazing": "20:1 Merger (Grazing)",
}


# =============================================================================
# Solver Registry
# =============================================================================
SOLVERS = {
    "bh2": {
        "label": "Original QT (BH2)",
        "sfc": "none",
        "builder": "bh2",
        "color": "0.35",
        "marker": "x",
        "ls": "--",
        "in_force": False,
        "in_pareto": True,
        "in_energy": False,
    },
    "morton_qt": {
        "label": "Morton Quadtree",
        "sfc": "morton",
        "builder": "qt",
        "color": "C0",
        "marker": "o",
        "ls": "-",
        "in_force": True,
        "in_pareto": True,
        "in_energy": True,
    },
    "hilbert_qt": {
        "label": "Hilbert Quadtree",
        "sfc": "hilbert",
        "builder": "qt",
        "color": "C1",
        "marker": "s",
        "ls": "-",
        "in_force": False,
        "in_pareto": True,
        "in_energy": False,
    },
    "morton_bvh_q": {
        "label": "Morton 4-ary Quartile BVH",
        "sfc": "morton",
        "builder": "bvh_quartile",
        "color": "crimson",
        "marker": "^",
        "ls": "--",
        "in_force": True,
        "in_pareto": True,
        "in_energy": False,
    },
    "hilbert_bvh_q": {
        "label": "Hilbert 4-ary Quartile BVH",
        "sfc": "hilbert",
        "builder": "bvh_quartile",
        "color": "seagreen",
        "marker": "v",
        "ls": "-",
        "in_force": True,
        "in_pareto": True,
        "in_energy": True,
    },
    "hilbert_bvh_sah": {
        "label": "Hilbert 4-ary 1D-SAH BVH",
        "sfc": "hilbert",
        "builder": "bvh_sah",
        "color": "rebeccapurple",
        "marker": "D",
        "ls": "-",
        "in_force": True,
        "in_pareto": True,
        "in_energy": True,
    },
}

if create_bvh_sfc_4ary is not None:
    SOLVERS["morton_bvh_sfc"] = {
        "label": "Morton 4-ary SFC-BVH",
        "sfc": "morton",
        "builder": "bvh_sfc",
        "color": "teal",
        "marker": "P",
        "ls": "--",
        "in_force": False,
        "in_pareto": True,
        "in_energy": False,
    }
    SOLVERS["hilbert_bvh_sfc"] = {
        "label": "Hilbert 4-ary SFC-BVH",
        "sfc": "hilbert",
        "builder": "bvh_sfc",
        "color": "darkgoldenrod",
        "marker": "*",
        "ls": "-",
        "in_force": True,
        "in_pareto": True,
        "in_energy": True,
    }

if compute_closed_hilbert_codes is not None:
    SOLVERS["closed_hilbert_qt"] = {
        "label": "Closed Hilbert Quadtree",
        "sfc": "closed_hilbert",
        "builder": "qt",
        "color": "saddlebrown",
        "marker": "s",
        "ls": ":",
        "in_force": False,
        "in_pareto": False,
        "in_energy": False,
    }
    SOLVERS["closed_hilbert_bvh_q"] = {
        "label": "Closed Hilbert 4-ary Quartile BVH",
        "sfc": "closed_hilbert",
        "builder": "bvh_quartile",
        "color": "mediumvioletred",
        "marker": "v",
        "ls": "-.",
        "in_force": False,
        "in_pareto": False,
        "in_energy": False,
    }
    SOLVERS["closed_hilbert_bvh_sah"] = {
        "label": "Closed Hilbert 4-ary 1D-SAH BVH",
        "sfc": "closed_hilbert",
        "builder": "bvh_sah",
        "color": "chocolate",
        "marker": "D",
        "ls": "-.",
        "in_force": False,
        "in_pareto": False,
        "in_energy": False,
    }
    if create_bvh_sfc_4ary is not None:
        SOLVERS["closed_hilbert_bvh_sfc"] = {
            "label": "Closed Hilbert 4-ary SFC-BVH",
            "sfc": "closed_hilbert",
            "builder": "bvh_sfc",
            "color": "olive",
            "marker": "*",
            "ls": "-.",
            "in_force": False,
            "in_pareto": False,
            "in_energy": False,
        }


def resolve_solver_selection(raw_spec):
    """Parse solver selection string into a list of solver keys (or None for per-suite defaults).

    Accepts:
      - None / "" / "default" : use per-suite flags (in_force / in_pareto / in_energy)
      - "all"                 : all registered solvers
      - "closed_hilbert"      : standard Hilbert vs. closed Hilbert preset
      - comma-separated list of solver keys and/or 1-based menu indices
    """
    if raw_spec is None:
        return None
    cleaned = raw_spec.strip()
    if not cleaned or cleaned.lower() == "default":
        return None

    all_keys = list(SOLVERS.keys())
    low = cleaned.lower()

    if low == "all":
        return all_keys

    if low == "closed_hilbert":
        if compute_closed_hilbert_codes is None:
            raise ValueError(
                "compute_closed_hilbert_codes not found in nbody/sfc.py; "
                "cannot use 'closed_hilbert' preset."
            )
        candidates = [
            "hilbert_qt",
            "hilbert_bvh_q",
            "closed_hilbert_bvh_q",
            "hilbert_bvh_sah",
            "closed_hilbert_bvh_sah",
            "hilbert_bvh_sfc",
            "closed_hilbert_bvh_sfc",
        ]
        return [k for k in candidates if k in SOLVERS]

    selected = []
    for token in cleaned.split(","):
        tok = token.strip()
        if not tok:
            continue
        if tok.isdigit():
            idx = int(tok)
            if not (1 <= idx <= len(all_keys)):
                raise ValueError(f"Solver index {idx} out of range 1..{len(all_keys)}.")
            key = all_keys[idx - 1]
        elif tok in SOLVERS:
            key = tok
        else:
            raise ValueError(f"Unknown solver {tok!r}. Available: {all_keys}")
        if key not in selected:
            selected.append(key)

    if not selected:
        raise ValueError("No valid solvers selected.")
    return selected


def _keys_for_suite(selected_solvers, flag_name):
    """Return active solver keys for a suite."""
    if selected_solvers is not None:
        return list(selected_solvers)
    return [k for k, v in SOLVERS.items() if v[flag_name]]


def _suffix(ic, tag):
    return f"{ic}_{tag}" if tag else ic


# =============================================================================
# Initial Distributions & Exact Reference Kernels
# =============================================================================
def canonical_ic_name(name):
    """Resolve backward-compatible IC aliases (e.g. 'bh_disk' -> 'black_hole')."""
    ic = IC_ALIASES.get(name, name)
    if ic not in IC_CHOICES:
        raise ValueError(f"Unknown IC: {name!r}. Choose from {IC_CHOICES}.")
    return ic


def build_initial_condition(ic, num_bodies, seed=42):
    """Return (pos, vel, masses, halo_params) for the selected initial condition."""
    ic = canonical_ic_name(ic)

    if ic == "black_hole":
        pos, vel, masses = generate_initial_state(
            num_bodies, black_hole_mass=BLACK_HOLE_MASS, g_const=G, seed=seed
        )
        return pos, vel, masses, None

    if ic == "two_cluster":
        rng = np.random.default_rng(seed)
        n1 = num_bodies // 2
        n2 = num_bodies - n1
        pos = np.empty((num_bodies, 2), dtype=np.float64)
        pos[:n1] = rng.normal(loc=[30.0, 30.0], scale=6.0, size=(n1, 2))
        pos[n1:] = rng.normal(loc=[70.0, 70.0], scale=6.0, size=(n2, 2))
        vel = rng.normal(loc=0.0, scale=1.0, size=(num_bodies, 2))
        masses = rng.uniform(0.5, 1.5, size=num_bodies)
        vel -= np.sum(masses[:, None] * vel, axis=0) / np.sum(masses)
        return (
            np.ascontiguousarray(pos, dtype=np.float64),
            np.ascontiguousarray(vel, dtype=np.float64),
            np.ascontiguousarray(masses, dtype=np.float64),
            None,
        )

    if ic == "kuzmin_halo":
        pos, vel, masses = generate_kuzmin_disk(
            num_bodies,
            seed=seed,
            center=(DOMAIN_CENTER, DOMAIN_CENTER),
            halo_v0=HALO_V0,
            halo_rc=HALO_RC,
            g_const=G,
        )
        halo_params = (DOMAIN_CENTER, DOMAIN_CENTER, HALO_V0, HALO_RC)
        return pos, vel, masses, halo_params

    if ic == "kuzmin_self":
        pos, vel, masses = generate_kuzmin_disk(
            num_bodies,
            seed=seed,
            center=(DOMAIN_CENTER, DOMAIN_CENTER),
            halo_v0=0.0,
            g_const=G,
        )
        return pos, vel, masses, None

    if ic == "merger_headon":
        pos, vel, masses = generate_kuzmin_merger_20to1(
            num_bodies,
            seed=seed,
            impact_param=0.0,
            center=(DOMAIN_CENTER, DOMAIN_CENTER),
            g_const=G,
        )
        return pos, vel, masses, None

    if ic == "merger_grazing":
        pos, vel, masses = generate_kuzmin_merger_20to1(
            num_bodies,
            seed=seed,
            impact_param=7.5,
            center=(DOMAIN_CENTER, DOMAIN_CENTER),
            g_const=G,
        )
        return pos, vel, masses, None

    raise ValueError(f"Unknown IC: {ic!r}")


@njit
def get_accelerations_bf_subset(positions, masses, sample_indices, g_const, softening):
    """Exact softened O(M * N) accelerations for M target bodies against all N sources."""
    n = positions.shape[0]
    m = sample_indices.shape[0]
    soft_sq = softening * softening
    acc = np.zeros((m, 2), dtype=np.float64)
    for k in range(m):
        i = sample_indices[k]
        xi = positions[i, 0]
        yi = positions[i, 1]
        ax = 0.0
        ay = 0.0
        for j in range(n):
            if i == j:
                continue
            dx = positions[j, 0] - xi
            dy = positions[j, 1] - yi
            dist_sq = dx * dx + dy * dy + soft_sq
            inv_d3 = g_const * masses[j] / (dist_sq * np.sqrt(dist_sq))
            ax += dx * inv_d3
            ay += dy * inv_d3
        acc[k, 0] = ax
        acc[k, 1] = ay
    return acc


def compute_exact_energy(pos, vel, masses, halo_params=None):
    """Exact total mechanical energy E = K + U_self_exact (+ U_halo if active)."""
    ke = 0.5 * np.sum(masses * np.sum(vel * vel, axis=1))
    _, pe = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
    if halo_params is not None:
        cx, cy, v0, rc = halo_params
        _, pe_halo = get_log_halo_accel_and_pe(pos, masses, cx, cy, v0, rc)
        pe += pe_halo
    return ke + pe


# =============================================================================
# Unified SFC, Tree Builder & Timing Adapters
# =============================================================================
def _compute_sfc_codes(sfc_name, pos, min_x, min_y, size):
    """Dispatch to the configured 62-bit SFC key generator."""
    if sfc_name == "morton":
        return compute_morton_codes(pos, min_x, min_y, size)
    if sfc_name == "hilbert":
        return compute_hilbert_codes(pos, min_x, min_y, size)
    if sfc_name == "closed_hilbert" and compute_closed_hilbert_codes is not None:
        return compute_closed_hilbert_codes(pos, min_x, min_y, size)
    raise ValueError(f"Unknown or unavailable SFC: {sfc_name!r}")


def _build_tree(p_s, m_s, c_s, size, theta, spec):
    """Dispatch to the configured pre-order tree builder."""
    b = spec["builder"]
    use_bmax = spec.get("use_bmax", False)

    if b == "qt":
        return create_quadtree_sfc(p_s, m_s, c_s, size, theta)
    if b == "bvh_quartile":
        if use_bmax:
            return create_bvh_quartile_4ary(p_s, m_s, theta, use_bmax=True)
        return create_bvh_quartile_4ary(p_s, m_s, theta)
    if b == "bvh_sah":
        if use_bmax:
            return create_bvh_sah_4ary(p_s, m_s, theta, use_bmax=True)
        return create_bvh_sah_4ary(p_s, m_s, theta)
    if b == "bvh_sfc" and create_bvh_sfc_4ary is not None:
        return create_bvh_sfc_4ary(p_s, m_s, c_s, theta, use_bmax=use_bmax)
    raise ValueError(f"Unknown or unavailable builder: {b!r}")


def _build_and_eval(pos, vel, masses, theta, spec, return_orig_order=True):
    """
    Executes one self-gravity force evaluation (bounds + SFC sort + tree build + traversal).
    Returns (acc_orig_or_sorted, pe, t_total_s, t_trav_s).
    """
    t0 = time.perf_counter()
    min_x, min_y, size = compute_bounds(pos)

    if spec["builder"] == "bh2":
        tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
        t_tr0 = time.perf_counter()
        acc, pe = get_accelerations_and_pe_bh2(tree, pos, masses, size, theta, G, SOFTENING)
        t_tr1 = time.perf_counter()
        return acc, pe, (t_tr1 - t0), (t_tr1 - t_tr0)

    codes = _compute_sfc_codes(spec["sfc"], pos, min_x, min_y, size)
    p_s, _, m_s, c_s, order = argsort_and_permute(pos, vel, masses, codes)
    tree = _build_tree(p_s, m_s, c_s, size, theta, spec)

    t_tr0 = time.perf_counter()
    acc_s, pe = get_accelerations_and_pe_preorder(tree, p_s, m_s, G, SOFTENING)
    t_tr1 = time.perf_counter()
    t_total = t_tr1 - t0
    t_trav = t_tr1 - t_tr0

    if not return_orig_order:
        return acc_s, pe, t_total, t_trav

    acc_orig = np.empty_like(acc_s)
    acc_orig[order] = acc_s
    return acc_orig, pe, t_total, t_trav


def warmup_and_verify(active_keys=None):
    """Compiles active Numba kernels and checks BF-subset + dyadic equivalences."""
    keys_to_warm = list(active_keys) if active_keys is not None else list(SOLVERS.keys())
    pos, vel, masses, _ = build_initial_condition("black_hole", 128, seed=42)
    idx_all = np.arange(len(masses), dtype=np.int64)
    a_bf, _ = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
    a_sub = get_accelerations_bf_subset(pos, masses, idx_all, G, SOFTENING)
    _ = get_log_halo_accel_and_pe(pos, masses, DOMAIN_CENTER, DOMAIN_CENTER, HALO_V0, HALO_RC)

    sub_err = np.max(np.linalg.norm(a_sub - a_bf, axis=1) / np.linalg.norm(a_bf, axis=1))
    assert sub_err < 1e-13, f"Subset BF kernel mismatch: {sub_err:.3e}"

    accs = {}
    for key in keys_to_warm:
        accs[key], _, _, _ = _build_and_eval(pos, vel, masses, 0.5, SOLVERS[key])

    parts = [f"Warmup OK ({len(keys_to_warm)} solvers) | BF-subset err={sub_err:.2e}"]

    # Verify dyadic quadtree equivalence across whichever QT variants are active
    qt_keys = [k for k in ("bh2", "morton_qt", "hilbert_qt", "closed_hilbert_qt") if k in accs]
    if len(qt_keys) >= 2:
        ref = accs[qt_keys[0]]
        ref_norm = np.linalg.norm(ref, axis=1)
        diffs = [
            f"{k}={np.max(np.linalg.norm(accs[k] - ref, axis=1) / ref_norm):.2e}"
            for k in qt_keys[1:]
        ]
        parts.append(f"QT vs {qt_keys[0]}: " + ", ".join(diffs))

    # Verify dyadic SFC-BVH equivalence across whichever SFC-BVH curves are active
    sfc_bvh_keys = [
        k for k in ("hilbert_bvh_sfc", "morton_bvh_sfc", "closed_hilbert_bvh_sfc") if k in accs
    ]
    if len(sfc_bvh_keys) >= 2:
        ref = accs[sfc_bvh_keys[0]]
        ref_norm = np.linalg.norm(ref, axis=1)
        diffs = [
            f"{k}={np.max(np.linalg.norm(accs[k] - ref, axis=1) / ref_norm):.2e}"
            for k in sfc_bvh_keys[1:]
        ]
        parts.append(f"SFC-BVH vs {sfc_bvh_keys[0]}: " + ", ".join(diffs))

    print(" | ".join(parts))


# =============================================================================
# Suite 1: Static Force Error vs. Theta
# =============================================================================
def run_force_error_suite(
    num_bodies=2000, ic="black_hole", selected_solvers=None, tag="", seed=42
):
    ic = canonical_ic_name(ic)
    ic_label = IC_DISPLAY_NAMES[ic]
    keys = _keys_for_suite(selected_solvers, "in_force")
    print(f"\n[Suite 1] Static Force Error vs. theta (N={num_bodies:,}, ic={ic}, solvers={keys})")

    theta_vals = np.linspace(0.05, 1.25, 45)
    pos, vel, masses, _ = build_initial_condition(ic, num_bodies, seed=seed)

    a_exact, pe_exact = get_accelerations_and_pe_bf(pos, masses, G, SOFTENING)
    a_exact_norm = np.linalg.norm(a_exact, axis=1)

    results = {
        k: {m: np.empty(len(theta_vals)) for m in ("rms", "p99", "max", "pe")}
        for k in keys
    }

    for i, th in enumerate(theta_vals):
        for k in keys:
            a_app, pe_app, _, _ = _build_and_eval(pos, vel, masses, float(th), SOLVERS[k])
            rel = np.linalg.norm(a_app - a_exact, axis=1) / a_exact_norm
            results[k]["rms"][i] = np.sqrt(np.mean(rel * rel))
            results[k]["p99"][i] = np.percentile(rel, 99)
            results[k]["max"][i] = np.max(rel)
            results[k]["pe"][i] = abs(pe_app - pe_exact) / abs(pe_exact)

    sfx = _suffix(ic, tag)
    save_dict = {"theta": theta_vals, "N": num_bodies, "solvers": np.array(keys)}
    for k in keys:
        for m, arr in results[k].items():
            save_dict[f"{k}_{m}"] = arr
    np.savez(FIGURES_OUT_DIR / f"accuracy_force_{sfx}.npz", **save_dict)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)
    for k in keys:
        s = SOLVERS[k]
        ax1.semilogy(
            theta_vals, results[k]["rms"], color=s["color"], ls=s["ls"],
            lw=1.8, label=s["label"],
        )
        ax2.semilogy(
            theta_vals, results[k]["p99"], color=s["color"], ls=s["ls"],
            lw=1.8, label=s["label"],
        )

    anchor_key = "morton_qt" if "morton_qt" in keys else keys[0]
    ref_mask = (theta_vals >= 0.10) & (theta_vals <= 0.65)
    anch = np.argmin(np.abs(theta_vals - 0.35))
    ref_curve = results[anchor_key]["rms"][anch] * (theta_vals[ref_mask] / theta_vals[anch]) ** 2
    ax1.semilogy(theta_vals[ref_mask], ref_curve, ":", color="black", lw=1.4, label=r"$\propto \theta^2$")

    theta_crit = 1.0 / np.sqrt(2.0)
    for ax in (ax1, ax2):
        ax.axvline(
            theta_crit, color="0.2", ls="--", lw=1.1, alpha=0.7,
            label=r"$\theta = 1/\sqrt{2}$",
        )
        ax.set_xlabel(r"Opening angle $\theta$", fontsize=12)
        ax.grid(True, which="both", ls="--", alpha=0.4)

    ax1.set_ylabel(r"RMS relative force error $\epsilon_{\mathrm{RMS}}$", fontsize=11.5)
    ax1.set_title(rf"RMS Force Error ($N={num_bodies:,}$, {ic_label})", fontsize=12.5)
    ax1.legend(fontsize=8.4, loc="lower right")

    ax2.set_ylabel(r"99th-percentile relative force error $\epsilon_{99\%}$", fontsize=11.5)
    ax2.set_title(rf"99th-Percentile Force Error ($N={num_bodies:,}$, {ic_label})", fontsize=12.5)
    ax2.legend(fontsize=8.4, loc="lower right")

    plt.tight_layout()
    out = FIGURES_OUT_DIR / f"accuracy_force_vs_theta_{sfx}.pdf"
    plt.savefig(out, bbox_inches="tight")
    print(f"  Saved {out}")


# =============================================================================
# Suite 2: Force Error vs. Performance (Pareto Frontier)
# =============================================================================
def run_pareto_suite(
    num_bodies=20000,
    sample_size=2000,
    num_trials=None,
    ic="black_hole",
    selected_solvers=None,
    tag="",
    seed=42,
):
    ic = canonical_ic_name(ic)
    ic_label = IC_DISPLAY_NAMES[ic]
    keys = _keys_for_suite(selected_solvers, "in_pareto")
    if num_trials is None:
        # Smallest multiple of len(keys) that gives >= 5 trials for stable medians
        k_len = len(keys)
        num_trials = k_len * max(1, (5 + k_len - 1) // k_len)

    print(
        f"\n[Suite 2] Pareto Frontier: Error vs. Runtime "
        f"(N={num_bodies:,}, M_ref={min(sample_size, num_bodies):,}, "
        f"trials={num_trials}, ic={ic}, solvers={keys})"
    )

    theta_vals = np.array([
        0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
        0.55, 0.60, 0.70, 0.80, 0.90, 1.05, 1.20,
    ])
    pos, vel, masses, _ = build_initial_condition(ic, num_bodies, seed=seed)

    rng = np.random.default_rng(123)
    if sample_size >= num_bodies:
        sample_idx = np.arange(num_bodies, dtype=np.int64)
    else:
        others = rng.choice(
            np.arange(1, num_bodies, dtype=np.int64),
            size=sample_size - 1,
            replace=False,
        )
        sample_idx = np.concatenate(([0], np.sort(others)))

    a_ref = get_accelerations_bf_subset(pos, masses, sample_idx, G, SOFTENING)
    a_ref_norm = np.linalg.norm(a_ref, axis=1)

    n_th = len(theta_vals)
    rms_err = {k: np.empty(n_th) for k in keys}
    p99_err = {k: np.empty(n_th) for k in keys}
    t_full_med = {k: np.empty(n_th) for k in keys}
    t_trav_med = {k: np.empty(n_th) for k in keys}

    # Cyclic Latin-square execution orders cancel thermal / CPU-boost drift
    orders = [keys[r:] + keys[:r] for r in range(len(keys))]

    print(f"{'theta':>6} | " + " | ".join(f"{k[:13]:>13} (ms/err)" for k in keys))
    for i, th in enumerate(theta_vals):
        full_samples = {k: [] for k in keys}
        trav_samples = {k: [] for k in keys}

        for trial in range(num_trials):
            order = orders[trial % len(orders)]
            for k in order:
                need_err = (trial == 0)
                a_app, _, t_full, t_trav = _build_and_eval(
                    pos, vel, masses, float(th), SOLVERS[k], return_orig_order=need_err
                )
                full_samples[k].append(t_full * 1e3)
                trav_samples[k].append(t_trav * 1e3)
                if need_err:
                    rel = np.linalg.norm(a_app[sample_idx] - a_ref, axis=1) / a_ref_norm
                    rms_err[k][i] = np.sqrt(np.mean(rel * rel))
                    p99_err[k][i] = np.percentile(rel, 99)

        row_parts = []
        for k in keys:
            t_full_med[k][i] = np.median(full_samples[k])
            t_trav_med[k][i] = np.median(trav_samples[k])
            row_parts.append(f"{t_full_med[k][i]:5.1f}/{rms_err[k][i]:.1e}")
        print(f"{th:6.2f} | " + " | ".join(row_parts))

    sfx = _suffix(ic, tag)
    save_dict = {
        "theta": theta_vals,
        "N": num_bodies,
        "M_ref": len(sample_idx),
        "solvers": np.array(keys),
    }
    for k in keys:
        save_dict[f"{k}_rms"] = rms_err[k]
        save_dict[f"{k}_p99"] = p99_err[k]
        save_dict[f"{k}_t_full_ms"] = t_full_med[k]
        save_dict[f"{k}_t_trav_ms"] = t_trav_med[k]
    np.savez(FIGURES_OUT_DIR / f"accuracy_pareto_N{num_bodies}_{sfx}.npz", **save_dict)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    for k in keys:
        s = SOLVERS[k]
        ax1.loglog(
            t_full_med[k], rms_err[k], marker=s["marker"], color=s["color"],
            ls=s["ls"], ms=4.5, lw=1.6, label=s["label"],
        )
        ax2.loglog(
            t_full_med[k], p99_err[k], marker=s["marker"], color=s["color"],
            ls=s["ls"], ms=4.5, lw=1.6, label=s["label"],
        )

    anchor_key = "morton_qt" if "morton_qt" in keys else keys[0]
    anchor_color = SOLVERS[anchor_key]["color"]
    for target_th in (0.25, 0.50, 0.80):
        idx = np.argmin(np.abs(theta_vals - target_th))
        ax1.annotate(
            rf"$\theta={theta_vals[idx]:.2f}$",
            xy=(t_full_med[anchor_key][idx], rms_err[anchor_key][idx]),
            xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=anchor_color,
        )

    for ax, title, ylabel in [
        (
            ax1,
            rf"Pareto Frontier: RMS Error ($N={num_bodies:,}$, {ic_label})",
            r"RMS relative force error $\epsilon_{\mathrm{RMS}}$",
        ),
        (
            ax2,
            rf"Pareto Frontier: 99th-Pct Error ($N={num_bodies:,}$, {ic_label})",
            r"99th-pct relative force error $\epsilon_{99\%}$",
        ),
    ]:
        ax.set_xlabel("Median full-timestep time (ms)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.set_title(title, fontsize=12.0)
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(fontsize=8.1, loc="upper right")

    plt.tight_layout()
    out = FIGURES_OUT_DIR / f"accuracy_pareto_N{num_bodies}_{sfx}.pdf"
    plt.savefig(out, bbox_inches="tight")
    print(f"  Saved {out}")


# =============================================================================
# Suite 3: Dynamical Energy & Momentum Drift over (theta, dt)
# =============================================================================
def _measure_dynamical_drift(
    base_pos, base_vel, base_masses, halo_params, E0, p0_norm,
    theta, substeps, diag_interval, n_checkpoints, spec,
):
    """Advances one solver for T = n_checkpoints * diag_interval and evaluates exact E(t_k)."""
    pos = base_pos.copy()
    vel = base_vel.copy()
    masses = base_masses.copy()
    dt = diag_interval / substeps

    sq_rel_e = np.empty(n_checkpoints, dtype=np.float64)
    for k in range(n_checkpoints):
        for _ in range(substeps):
            min_x, min_y, size = compute_bounds(pos)
            if spec["builder"] == "bh2":
                tree = create_quadtree_bh2(pos, masses, min_x, min_y, size)
                accel, _ = get_accelerations_and_pe_bh2(
                    tree, pos, masses, size, theta, G, SOFTENING
                )
            else:
                codes = _compute_sfc_codes(spec["sfc"], pos, min_x, min_y, size)
                pos, vel, masses, codes, _ = argsort_and_permute(pos, vel, masses, codes)
                tree = _build_tree(pos, masses, codes, size, theta, spec)
                accel, _ = get_accelerations_and_pe_preorder(tree, pos, masses, G, SOFTENING)

            if halo_params is not None:
                cx, cy, v0, rc = halo_params
                a_halo, _ = get_log_halo_accel_and_pe(pos, masses, cx, cy, v0, rc)
                accel = accel + a_halo

            step_symplectic_euler(pos, vel, accel, dt)

        E_k = compute_exact_energy(pos, vel, masses, halo_params=halo_params)
        rel = (E_k - E0) / abs(E0)
        sq_rel_e[k] = rel * rel

    p_end = np.linalg.norm(np.sum(masses[:, None] * vel, axis=0))
    return float(np.sqrt(np.mean(sq_rel_e))), float(p_end / max(p0_norm, 1e-30))


def run_energy_surface_suite(
    num_bodies=500, ic="black_hole", selected_solvers=None, tag="", seed=42
):
    ic = canonical_ic_name(ic)
    ic_label = IC_DISPLAY_NAMES[ic]
    keys = _keys_for_suite(selected_solvers, "in_energy")
    print(
        f"\n[Suite 3] Dynamical Energy & Momentum Drift over (theta, dt) "
        f"(N={num_bodies:,}, ic={ic}, solvers={keys})"
    )

    diag_interval = 0.05
    n_checkpoints = 10  # T_total = 0.50
    substeps_arr = np.array([2, 3, 4, 6, 8, 12, 16, 25, 40, 60], dtype=np.int64)
    dt_vals = diag_interval / substeps_arr
    theta_vals = np.linspace(0.10, 1.00, 10)

    base_pos, base_vel, base_masses, halo_params = build_initial_condition(
        ic, num_bodies, seed=seed
    )
    E0 = compute_exact_energy(base_pos, base_vel, base_masses, halo_params=halo_params)
    p0_norm = float(np.sum(base_masses * np.linalg.norm(base_vel, axis=1)))

    e_grids = {k: np.empty((len(dt_vals), len(theta_vals))) for k in keys}
    p_grids = {k: np.empty((len(dt_vals), len(theta_vals))) for k in keys}

    for k in keys:
        t0 = time.perf_counter()
        for i, m_sub in enumerate(substeps_arr):
            for j, th in enumerate(theta_vals):
                e_rms, p_rel = _measure_dynamical_drift(
                    base_pos, base_vel, base_masses, halo_params, E0, p0_norm,
                    float(th), int(m_sub), diag_interval, n_checkpoints, SOLVERS[k],
                )
                e_grids[k][i, j] = e_rms
                p_grids[k][i, j] = p_rel
        print(f"  Completed {k} in {time.perf_counter() - t0:.1f} s")

    sfx = _suffix(ic, tag)
    save_dict = {
        "theta": theta_vals,
        "dt": dt_vals,
        "N": num_bodies,
        "solvers": np.array(keys),
    }
    for k in keys:
        save_dict[f"{k}_energy_rms"] = e_grids[k]
        save_dict[f"{k}_momentum_rel"] = p_grids[k]
    np.savez(FIGURES_OUT_DIR / f"accuracy_energy_grid_{sfx}.npz", **save_dict)

    TH, LOG_DT = np.meshgrid(theta_vals, np.log10(dt_vals))
    log_e = {k: np.log10(np.maximum(e_grids[k], 1e-16)) for k in keys}
    vmin = min(np.min(arr) for arr in log_e.values())
    vmax = max(np.max(arr) for arr in log_e.values())
    levels = np.linspace(vmin, vmax, 18)

    n_sol = len(keys)
    if n_sol <= 3:
        nrows, ncols = 1, n_sol
        figsize = (5.2 * ncols, 4.8)
    elif n_sol == 4:
        nrows, ncols = 2, 2
        figsize = (10.8, 8.6)
    else:
        ncols = 3
        nrows = (n_sol + ncols - 1) // ncols
        figsize = (14.4, 4.4 * nrows)

    fig, axes_2d = plt.subplots(
        nrows, ncols, figsize=figsize, sharex=True, sharey=True, squeeze=False
    )
    axes_flat = axes_2d.ravel()

    cf = None
    for idx, k in enumerate(keys):
        ax = axes_flat[idx]
        cf = ax.contourf(TH, LOG_DT, log_e[k], levels=levels, cmap=cm.viridis)
        cs = ax.contour(TH, LOG_DT, log_e[k], levels=8, colors="white", linewidths=0.75, alpha=0.85)
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
        ax.axvline(1.0 / np.sqrt(2.0), color="crimson", ls="--", lw=1.2)
        ax.set_title(SOLVERS[k]["label"], fontsize=11.5)

    for idx in range(n_sol, nrows * ncols):
        axes_flat[idx].set_visible(False)

    # Label left column and bottom-most visible panel in each column
    for r in range(nrows):
        if r * ncols < n_sol:
            axes_2d[r, 0].set_ylabel(r"$\log_{10}(\Delta t)$", fontsize=11)
    for c in range(ncols):
        for r in range(nrows - 1, -1, -1):
            if r * ncols + c < n_sol:
                axes_2d[r, c].set_xlabel(r"Opening angle $\theta$", fontsize=11)
                axes_2d[r, c].tick_params(labelbottom=True)
                break

    fig.suptitle(
        rf"Dynamical RMS Energy Drift ($N={num_bodies:,}$, $T=0.50$, {ic_label})",
        fontsize=13,
        y=0.98,
    )
    fig.subplots_adjust(right=0.88, top=0.90, wspace=0.14, hspace=0.22)
    cbar_ax = fig.add_axes([0.90, 0.12, 0.022, 0.76])
    fig.colorbar(cf, cax=cbar_ax, label=r"$\log_{10}(\epsilon_{E,\mathrm{rms}})$")

    out = FIGURES_OUT_DIR / f"accuracy_energy_contours_{sfx}.pdf"
    plt.savefig(out, bbox_inches="tight")
    print(f"  Saved {out}")


# =============================================================================
# Interactive Menu & CLI Entry Point
# =============================================================================
def _prompt_interactive():
    """Interactive console menu used when run without CLI arguments (e.g. Spyder Run)."""
    print("Available initial conditions:")
    for idx, name in enumerate(IC_CHOICES, start=1):
        print(f"  [{idx}] {name:<15} - {IC_DISPLAY_NAMES[name]}")

    raw_ic = input(f"Select IC [1-{len(IC_CHOICES)} or name, default=black_hole]: ").strip()
    if not raw_ic:
        ic = "black_hole"
    elif raw_ic.isdigit() and 1 <= int(raw_ic) <= len(IC_CHOICES):
        ic = IC_CHOICES[int(raw_ic) - 1]
    else:
        ic = canonical_ic_name(raw_ic)

    print("\nAvailable solvers:")
    all_keys = list(SOLVERS.keys())
    for idx, k in enumerate(all_keys, start=1):
        print(f"  [{idx:2d}] {k:<23} - {SOLVERS[k]['label']}")
    print("Presets: default | closed_hilbert | all  (or comma-separated indices/names)")
    raw_solvers = input("Select solvers [default=default]: ").strip()
    selected_solvers = resolve_solver_selection(raw_solvers)

    print("\nSuites: all | force | pareto | energy (comma-separated allowed)")
    raw_suites = input("Run suites [default=all]: ").strip().lower()
    if not raw_suites or raw_suites == "all":
        run_force = run_pareto = run_energy = True
    else:
        chosen = {s.strip() for s in raw_suites.split(",") if s.strip()}
        valid = {"force", "pareto", "energy"}
        if not chosen.issubset(valid):
            raise ValueError(f"Invalid suite selection: {chosen - valid}")
        run_force = "force" in chosen
        run_pareto = "pareto" in chosen
        run_energy = "energy" in chosen

    force_n, pareto_n, energy_n = 2000, 20000, 500
    if run_force:
        raw = input(f"Suite 1 (Force) N [default={force_n}]: ").strip()
        if raw:
            force_n = int(raw)
    if run_pareto:
        raw = input(f"Suite 2 (Pareto) N [default={pareto_n}]: ").strip()
        if raw:
            pareto_n = int(raw)
    if run_energy:
        raw = input(f"Suite 3 (Energy) N [default={energy_n}]: ").strip()
        if raw:
            energy_n = int(raw)

    default_tag = "closed_hilbert" if raw_solvers.lower() == "closed_hilbert" else ""
    prompt_tag = f"Output filename tag [default={default_tag or 'none'}]: "
    raw_tag = input(prompt_tag).strip()
    tag = raw_tag if raw_tag else default_tag

    return ic, selected_solvers, run_force, run_pareto, run_energy, force_n, pareto_n, energy_n, tag


if __name__ == "__main__":
    all_ic_inputs = list(IC_CHOICES) + list(IC_ALIASES.keys())
    parser = argparse.ArgumentParser(description="Unified Barnes-Hut / BVH accuracy suite.")
    parser.add_argument("--ic", "--dist", dest="ic", choices=all_ic_inputs, default="black_hole")
    parser.add_argument(
        "--solvers",
        default="default",
        help="Solver preset ('default', 'closed_hilbert', 'all') or comma-separated keys/indices.",
    )
    parser.add_argument("--tag", default="", help="Optional suffix appended to output filenames.")
    parser.add_argument("--force", action="store_true", help="Run Suite 1 (force error vs theta)")
    parser.add_argument("--pareto", action="store_true", help="Run Suite 2 (error vs runtime Pareto)")
    parser.add_argument("--energy", action="store_true", help="Run Suite 3 ((theta, dt) energy grid)")
    parser.add_argument("--force-n", type=int, default=2000)
    parser.add_argument("--pareto-n", type=int, default=20000)
    parser.add_argument("--pareto-sample", type=int, default=2000)
    parser.add_argument("--energy-n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)

    if len(sys.argv) == 1:
        try:
            (
                ic, selected_solvers, do_force, do_pareto, do_energy,
                force_n, pareto_n, energy_n, tag,
            ) = _prompt_interactive()
            pareto_sample = 2000
            seed = 42
        except EOFError:
            ic = "black_hole"
            selected_solvers = None
            do_force = do_pareto = do_energy = True
            force_n, pareto_n, pareto_sample, energy_n, seed, tag = 2000, 20000, 2000, 500, 42, ""
    else:
        args = parser.parse_args()
        ic = canonical_ic_name(args.ic)
        selected_solvers = resolve_solver_selection(args.solvers)
        run_all = not (args.force or args.pareto or args.energy)
        do_force = run_all or args.force
        do_pareto = run_all or args.pareto
        do_energy = run_all or args.energy
        force_n = args.force_n
        pareto_n = args.pareto_n
        pareto_sample = args.pareto_sample
        energy_n = args.energy_n
        seed = args.seed
        tag = args.tag

    # Collect union of solvers actually needed across selected suites for JIT warm-up
    active_union = []
    for do_flag, suite_flag in (
        (do_force, "in_force"),
        (do_pareto, "in_pareto"),
        (do_energy, "in_energy"),
    ):
        if do_flag:
            for k in _keys_for_suite(selected_solvers, suite_flag):
                if k not in active_union:
                    active_union.append(k)

    warmup_and_verify(active_keys=active_union)

    if do_force:
        run_force_error_suite(
            num_bodies=force_n, ic=ic, selected_solvers=selected_solvers, tag=tag, seed=seed
        )
    if do_pareto:
        run_pareto_suite(
            num_bodies=pareto_n,
            sample_size=pareto_sample,
            ic=ic,
            selected_solvers=selected_solvers,
            tag=tag,
            seed=seed,
        )
    if do_energy:
        run_energy_surface_suite(
            num_bodies=energy_n, ic=ic, selected_solvers=selected_solvers, tag=tag, seed=seed
        )

    plt.show()