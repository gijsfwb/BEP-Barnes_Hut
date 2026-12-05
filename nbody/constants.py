"""Shared physical defaults and tree memory-layout column indices.

Numba compiles imported module-level integer constants as compile-time literals,
so sharing these indices across ``trees.py`` and ``forces.py`` incurs zero
runtime overhead.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_OUT_DIR = PROJECT_ROOT / "Figures"  


# Default Simulation Parameters
DEFAULT_NUM_BODIES = 1000
THETA = 0.5
DT = 0.01
G = 1.0
SOFTENING = 0.1
BLACK_HOLE_MASS = 5000.0
DOMAIN_CENTER = 50.0

# ---------------------------------------------------------------------------
# Original Flat-Array Barnes-Hut (BH2) Tree Layout: shape (num_nodes, 7)
# ---------------------------------------------------------------------------
BH2_MASS_IDX = 0
BH2_COM_X_IDX = 1
BH2_COM_Y_IDX = 2
BH2_CHILD_0_IDX = 3  # SW (east=0, north=0)
BH2_CHILD_1_IDX = 4  # SE (east=1, north=0)
BH2_CHILD_2_IDX = 5  # NW (east=0, north=1)
BH2_CHILD_3_IDX = 6  # NE (east=1, north=1)
BH2_NUM_COLS = 7
BH2_MAX_DEPTH = 40

# ---------------------------------------------------------------------------
# Compact Pre-Order Tree Layout (Morton, Hilbert, Refit, BVH): shape (num_nodes, 5)
# ---------------------------------------------------------------------------
MASS_IDX = 0
COM_X_IDX = 1
COM_Y_IDX = 2
CRIT_R2_IDX = 3  # Precomputed (node_width / theta)^2
SKIP_IDX = 4     # Index of the next node in pre-order if this subtree is skipped
PREORDER_NUM_COLS = 5

# 31-bit per axis quantization -> 62-bit SFC keys
SFC_BITS = 31
