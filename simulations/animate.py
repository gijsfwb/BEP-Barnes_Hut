"""Parameterized Matplotlib animation runner for all N-body solvers and ICs.

Supported initial conditions:
- "black_hole"     : Central black hole + orbiting stars (original toy model)
- "kuzmin_halo"    : Equilibrium Kuzmin disk + static logarithmic dark-matter halo
- "kuzmin_self"    : Purely self-gravitating Kuzmin disk (no external halo)
- "merger_headon"  : 20:1 unequal-mass Kuzmin merger, head-on (impact_param=0.0)
- "merger_grazing" : 20:1 unequal-mass Kuzmin merger, grazing (impact_param=7.5)

Supported solvers:
- "bf"           : Exact O(N^2) brute-force
- "bh2"          : Baseline 7-column flat-array quadtree
- "morton_sort"  : Morton sorting + BH2 quadtree
- "morton_opt"   : Morton sorting + 5-column pre-order quadtree
- "morton_refit" : Morton pre-order quadtree with temporal-coherence refitting
- "hilbert_opt"  : Hilbert sorting + 5-column pre-order quadtree
- "bvh_4ary"     : Hilbert sorting + 4-ary quartile BVH
- "bvh_sah"      : Hilbert sorting + 4-ary 1D-SAH BVH
- "bvh_sfc"      : Hilbert sorting + 4-ary SFC bit-split BVH (if available)
"""

import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from nbody.constants import BLACK_HOLE_MASS, DOMAIN_CENTER, DT, G, SOFTENING, THETA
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
from nbody.integrators import (
    compute_bounds,
    compute_kinetic_energy,
    compute_padded_bounds,
    compute_total_momentum,
    step_symplectic_euler,
)
from nbody.sfc import sort_bodies_by_hilbert, sort_bodies_by_morton
from nbody.trees import (
    create_bvh_quartile_4ary,
    create_bvh_sah_4ary,
    create_quadtree_bh2,
    create_quadtree_sfc,
    create_quadtree_sfc_with_ranges,
    refit_quadtree,
)

try:
    from nbody.trees import create_bvh_sfc_4ary
except ImportError:
    create_bvh_sfc_4ary = None

IC_CHOICES = (
    "black_hole",
    "kuzmin_halo",
    "kuzmin_self",
    "merger_headon",
    "merger_grazing",
)

SOLVER_CHOICES = (
    "bf",
    "bh2",
    "morton_sort",
    "morton_opt",
    "morton_refit",
    "hilbert_opt",
    "bvh_4ary",
    "bvh_sah",
) + (("bvh_sfc",) if create_bvh_sfc_4ary is not None else ())

# Shared logarithmic halo parameters so IC and external force stay synchronized
HALO_V0 = 12.0
HALO_RC = 7.5


def build_initial_condition(ic, num_bodies, seed=42):
    """Return (pos, vel, masses, halo_params, axis_limits) for the chosen IC."""
    if ic == "black_hole":
        pos, vel, masses = generate_initial_state(
            num_bodies, seed=seed, black_hole_mass=BLACK_HOLE_MASS, g_const=G
        )
        return pos, vel, masses, None, (-5.0, 105.0)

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
        return pos, vel, masses, halo_params, (-5.0, 105.0)

    if ic == "kuzmin_self":
        pos, vel, masses = generate_kuzmin_disk(
            num_bodies,
            seed=seed,
            center=(DOMAIN_CENTER, DOMAIN_CENTER),
            halo_v0=0.0,
            g_const=G,
        )
        return pos, vel, masses, None, (-5.0, 105.0)

    if ic == "merger_headon":
        pos, vel, masses = generate_kuzmin_merger_20to1(
            num_bodies,
            seed=seed,
            impact_param=0.0,
            center=(DOMAIN_CENTER, DOMAIN_CENTER),
            g_const=G,
        )
        return pos, vel, masses, None, (-10.0, 110.0)

    if ic == "merger_grazing":
        pos, vel, masses = generate_kuzmin_merger_20to1(
            num_bodies,
            seed=seed,
            impact_param=7.5,
            center=(DOMAIN_CENTER, DOMAIN_CENTER),
            g_const=G,
        )
        return pos, vel, masses, None, (-10.0, 110.0)

    raise ValueError(f"Unknown IC: {ic!r}. Choose from {IC_CHOICES}.")


def run_animation(
    solver="hilbert_opt",
    ic="black_hole",
    num_bodies=1000,
    theta=THETA,
    dt=DT,
    steps=1000,
    rebuild_every=5,
    substeps=1,
    seed=42,
):
    pos, vel, masses, halo_params, (lim_lo, lim_hi) = build_initial_condition(
        ic, num_bodies, seed=seed
    )
    min_x0, min_y0, box_size0 = compute_padded_bounds(pos, pad=5.0)

    state = {
        "pos": pos,
        "vel": vel,
        "masses": masses,
        "step": 0,
        "tree": None,
        "node_ranges": None,
        "refit_bounds": (min_x0, min_y0, box_size0),
    }

    base_size = float(np.clip(2500.0 / max(num_bodies, 1), 0.6, 3.5))
    mass_max = float(np.max(masses))
    is_merger = ic in ("merger_headon", "merger_grazing")
    is_bh = ic == "black_hole"

    fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor="black")
    ax.set_facecolor("black")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    scatter = ax.scatter(
        pos[:, 0], pos[:, 1], s=base_size, c="#d9ebff", alpha=0.75, linewidths=0
    )
    info_text = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, color="white",
        fontsize=9, va="top", family="monospace",
    )

    def _step_once():
        p, v, m = state["pos"], state["vel"], state["masses"]
        step = state["step"]

        if solver == "bf":
            accel, pe = get_accelerations_and_pe_bf(p, m, G, SOFTENING)
        elif solver == "bh2":
            min_x, min_y, size = compute_bounds(p)
            tree = create_quadtree_bh2(p, m, min_x, min_y, size)
            accel, pe = get_accelerations_and_pe_bh2(tree, p, m, size, theta, G, SOFTENING)
        elif solver == "morton_sort":
            min_x, min_y, size = compute_bounds(p)
            p, v, m, _ = sort_bodies_by_morton(p, v, m, min_x, min_y, size)
            tree = create_quadtree_bh2(p, m, min_x, min_y, size)
            accel, pe = get_accelerations_and_pe_bh2(tree, p, m, size, theta, G, SOFTENING)
        elif solver == "morton_opt":
            min_x, min_y, size = compute_bounds(p)
            p, v, m, codes = sort_bodies_by_morton(p, v, m, min_x, min_y, size)
            tree = create_quadtree_sfc(p, m, codes, size, theta)
            accel, pe = get_accelerations_and_pe_preorder(tree, p, m, G, SOFTENING)
        elif solver == "morton_refit":
            min_x, min_y, box_size = state["refit_bounds"]
            if step % rebuild_every == 0 or state["tree"] is None:
                cur_min_x, cur_min_y = np.min(p, axis=0)
                cur_max_x, cur_max_y = np.max(p, axis=0)
                if (
                    cur_min_x < min_x + 1.0
                    or cur_min_y < min_y + 1.0
                    or cur_max_x > min_x + box_size - 1.0
                    or cur_max_y > min_y + box_size - 1.0
                ):
                    min_x, min_y, box_size = compute_padded_bounds(p, pad=5.0)
                    state["refit_bounds"] = (min_x, min_y, box_size)
                p, v, m, codes = sort_bodies_by_morton(p, v, m, min_x, min_y, box_size)
                state["tree"], state["node_ranges"] = create_quadtree_sfc_with_ranges(
                    p, m, codes, box_size, theta
                )
            else:
                refit_quadtree(state["tree"], state["node_ranges"], p, m)
            accel, pe = get_accelerations_and_pe_preorder(state["tree"], p, m, G, SOFTENING)
        elif solver == "hilbert_opt":
            min_x, min_y, size = compute_bounds(p)
            p, v, m, codes = sort_bodies_by_hilbert(p, v, m, min_x, min_y, size)
            tree = create_quadtree_sfc(p, m, codes, size, theta)
            accel, pe = get_accelerations_and_pe_preorder(tree, p, m, G, SOFTENING)
        elif solver == "bvh_4ary":
            min_x, min_y, size = compute_bounds(p)
            p, v, m, _ = sort_bodies_by_hilbert(p, v, m, min_x, min_y, size)
            tree = create_bvh_quartile_4ary(p, m, theta)
            accel, pe = get_accelerations_and_pe_preorder(tree, p, m, G, SOFTENING)
        elif solver == "bvh_sah":
            min_x, min_y, size = compute_bounds(p)
            p, v, m, _ = sort_bodies_by_hilbert(p, v, m, min_x, min_y, size)
            tree = create_bvh_sah_4ary(p, m, theta)
            accel, pe = get_accelerations_and_pe_preorder(tree, p, m, G, SOFTENING)
        elif solver == "bvh_sfc" and create_bvh_sfc_4ary is not None:
            min_x, min_y, size = compute_bounds(p)
            p, v, m, codes = sort_bodies_by_hilbert(p, v, m, min_x, min_y, size)
            tree = create_bvh_sfc_4ary(p, m, codes, theta)
            accel, pe = get_accelerations_and_pe_preorder(tree, p, m, G, SOFTENING)
        else:
            raise ValueError(f"Unknown solver: {solver!r}")

        if halo_params is not None:
            cx, cy, v0, rc = halo_params
            a_halo, pe_halo = get_log_halo_accel_and_pe(p, m, cx, cy, v0, rc)
            accel = accel + a_halo
            pe = pe + pe_halo

        step_symplectic_euler(p, v, accel, dt)
        state["pos"], state["vel"], state["masses"] = p, v, m
        state["step"] = step + 1
        return pe

    def update(_frame):
        pe = 0.0
        for _ in range(substeps):
            pe = _step_once()

        p, v, m = state["pos"], state["vel"], state["masses"]
        scatter.set_offsets(p)

        if is_bh:
            bh_mask = m > 0.5 * BLACK_HOLE_MASS
            sizes = np.where(bh_mask, 35.0, base_size)
            colors = np.where(
                bh_mask[:, None],
                np.array([1.0, 0.85, 0.2, 1.0]),
                np.array([0.85, 0.92, 1.0, 0.75]),
            )
            scatter.set_sizes(sizes)
            scatter.set_facecolors(colors)
        elif is_merger:
            # Satellite particles have 1/4 the mass of primary particles -> invariant under SFC sorting
            sat_mask = m < 0.5 * mass_max
            colors = np.where(
                sat_mask[:, None],
                np.array([1.0, 0.62, 0.18, 0.90]),
                np.array([0.78, 0.88, 1.0, 0.70]),
            )
            scatter.set_facecolors(colors)

        ke = compute_kinetic_energy(v, m)
        px, py = compute_total_momentum(v, m)
        info_text.set_text(
            f"IC: {ic} | N = {num_bodies} | Solver: {solver}\n"
            f"Step: {state['step']} (t = {state['step'] * dt:.2f}, theta = {theta})\n"
            f"K = {ke:10.1f} | U = {pe:10.1f} | E = {ke + pe:10.1f}\n"
            f"|P| = {np.hypot(px, py):.3e}"
        )
        return scatter, info_text

    ani = animation.FuncAnimation(fig, update, frames=steps, interval=20, blit=False)
    plt.show()
    return ani


def _prompt_interactive():
    """Interactive console menu used when run without CLI arguments (e.g. Spyder Run)."""
    print("Available initial conditions:")
    for idx, name in enumerate(IC_CHOICES, start=1):
        print(f"  [{idx}] {name}")
    raw_ic = input(f"Select IC [1-{len(IC_CHOICES)} or name, default=black_hole]: ").strip()
    if not raw_ic:
        ic = "black_hole"
    elif raw_ic.isdigit() and 1 <= int(raw_ic) <= len(IC_CHOICES):
        ic = IC_CHOICES[int(raw_ic) - 1]
    elif raw_ic in IC_CHOICES:
        ic = raw_ic
    else:
        raise ValueError(f"Invalid IC selection: {raw_ic!r}")

    default_n = 3000 if ic.startswith("merger") else 1000
    raw_n = input(f"Number of bodies N [default={default_n}]: ").strip()
    num_bodies = int(raw_n) if raw_n else default_n

    print("Available solvers:", ", ".join(SOLVER_CHOICES))
    raw_solver = input("Solver [default=hilbert_opt]: ").strip()
    solver = raw_solver if raw_solver else "hilbert_opt"
    if solver not in SOLVER_CHOICES:
        raise ValueError(f"Invalid solver selection: {solver!r}")

    return ic, num_bodies, solver


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 2D Barnes-Hut N-body animation.")
    parser.add_argument("--ic", default="black_hole", choices=IC_CHOICES)
    parser.add_argument("--solver", default="hilbert_opt", choices=SOLVER_CHOICES)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--theta", type=float, default=THETA)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    if len(sys.argv) == 1:
        try:
            chosen_ic, chosen_n, chosen_solver = _prompt_interactive()
            ani = run_animation(
                solver=chosen_solver,
                ic=chosen_ic,
                num_bodies=chosen_n,
            )
        except EOFError:
            ani = run_animation()
    else:
        args = parser.parse_args()
        ani = run_animation(
            solver=args.solver,
            ic=args.ic,
            num_bodies=args.n,
            theta=args.theta,
            dt=args.dt,
            steps=args.steps,
            substeps=args.substeps,
            seed=args.seed,
        )