# BEP-Barnes_Hut

Modular 2D gravitational $N$-body simulation and benchmarking suite for the Barnes-Hut algorithm and space-filling curve (Morton / Hilbert) optimizations.

## Setup (One-Time per Machine)

From the repository root (or inside Spyder's IPython console):

```bash
pip install -e .
```

This installs the local `nbody` package in editable mode so every script in `benchmarks/`, `simulations/`, and `tests/` imports cleanly from `nbody` without `sys.path` boilerplate.

## Package Layout

- `nbody/constants.py` — Default simulation parameters and tree column indices.
- `nbody/initial_conditions.py` — `generate_initial_state()` (central black hole at `(50, 50)` + orbiting stars with zero net momentum).
- `nbody/sfc.py` — 31-bit SW-start Morton & Hilbert indexing and body permutation kernels.
- `nbody/trees.py` — 7-column BH2 quadtree, 5-column pre-order SFC quadtree, temporal-coherence refitting, and 4-ary quartile BVH.
- `nbody/forces.py` — Exact $O(N^2)$ brute-force, 7-column BH2 stack traversal, and 5-column stackless pre-order traversal.
- `nbody/integrators.py` — Bounding box utilities, symplectic Euler, Velocity Verlet, and conservation diagnostics.
- `benchmarks/` — Scaling, Morton variants, Morton vs. Hilbert, phase breakdowns, force error, and 3D $(\theta, \Delta t)$ accuracy surface.
- `simulations/animate.py` — Parameterized Matplotlib animation runner supporting all solver variants.
- `tests/test_equivalence.py` — Machine-precision verification across all tree/force implementations.
