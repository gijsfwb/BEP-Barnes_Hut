"""Parameterized Matplotlib animation runner for all N-body solver variants.

Supported solvers:
    - "bf"           : Exact O(N^2) brute-force
    - "bh2"          : Baseline 7-column flat-array quadtree
    - "morton_sort"  : Morton sorting + BH2 quadtree
    - "morton_opt"   : Morton sorting + 5-column pre-order quadtree
    - "morton_refit" : Morton pre-order quadtree with temporal-coherence refitting
    - "hilbert_opt"  : Hilbert sorting + 5-column pre-order quadtree
    - "bvh_4ary"     : Hilbert sorting + 4-ary quartile BVH
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from nbody.constants import BLACK_HOLE_MASS, DT, G, SOFTENING, THETA
from nbody.forces import (
    get_accelerations_and_pe_bf,
    get_accelerations_and_pe_bh2,
    get_accelerations_and_pe_preorder,
)
from nbody.initial_conditions import generate_initial_state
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
    create_quadtree_bh2,
    create_quadtree_sfc,
    create_quadtree_sfc_with_ranges,
    refit_quadtree,
)


def run_animation(
    solver="morton_opt",
    num_bodies=1000,
    theta=THETA,
    dt=DT,
    steps=1000,
    rebuild_every=5,
    substeps=1,
):
    pos, vel, masses = generate_initial_state(num_bodies, black_hole_mass=BLACK_HOLE_MASS, g_const=G)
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

    fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor="black")
    ax.set_facecolor("black")
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)
    ax.set_aspect("equal")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    scatter = ax.scatter(pos[:, 0], pos[:, 1], s=2.0, c="white")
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
                state["tree"], state["node_ranges"] = create_quadtree_sfc_with_ranges(p, m, codes, box_size, theta)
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
        else:
            raise ValueError(f"Unknown solver: {solver!r}")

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

        bh_mask = m > 0.5 * BLACK_HOLE_MASS
        sizes = np.where(bh_mask, 35.0, 2.0)
        colors = np.where(bh_mask[:, None], np.array([1.0, 0.85, 0.2]), np.array([0.85, 0.92, 1.0]))
        scatter.set_sizes(sizes)
        scatter.set_facecolors(colors)

        ke = compute_kinetic_energy(v, m)
        px, py = compute_total_momentum(v, m)
        info_text.set_text(
            f"Solver: {solver} | Step: {state['step']}\n"
            f"K = {ke:10.1f} | U = {pe:10.1f} | E = {ke + pe:10.1f}\n"
            f"|P| = {np.hypot(px, py):.3e}"
        )
        return scatter, info_text

    ani = animation.FuncAnimation(fig, update, frames=steps, interval=20, blit=False)
    plt.show()
    return ani


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 2D Barnes-Hut N-body animation.")
    parser.add_argument(
        "--solver",
        default="morton_opt",
        choices=["bf", "bh2", "morton_sort", "morton_opt", "morton_refit", "hilbert_opt", "bvh_4ary"],
    )
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--theta", type=float, default=THETA)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    run_animation(solver=args.solver, num_bodies=args.n, theta=args.theta, dt=args.dt, steps=args.steps)
