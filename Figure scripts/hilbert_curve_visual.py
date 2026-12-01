import numpy as np
import matplotlib.pyplot as plt

# Match thesis figure typography
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'


def hilbert_to_xy(h, bits):
    """
    Maps 1D Hilbert indices `h` in [0, 4^bits - 1] to 2D integer grid coordinates
    (ix, iy) in [0, 2^bits - 1]^2, starting in the SW quadrant:
    SW (0) -> NW (1) -> NE (2) -> SE (3).
    """
    ix = np.zeros_like(h, dtype=np.int64)
    iy = np.zeros_like(h, dtype=np.int64)
    t = h.astype(np.int64, copy=True)

    for k in range(bits):
        s = 1 << k
        rx = (t >> 1) & 1
        ry = (t ^ rx) & 1

        # Apply sub-quadrant rotation/reflection where ry == 0
        mask_rot = (ry == 0)
        mask_inv = mask_rot & (rx == 1)
        ix[mask_inv] = (s - 1) - ix[mask_inv]
        iy[mask_inv] = (s - 1) - iy[mask_inv]

        tmp = ix[mask_rot].copy()
        ix[mask_rot] = iy[mask_rot]
        iy[mask_rot] = tmp

        ix += s * rx
        iy += s * ry
        t >>= 2

    return ix, iy


def compute_hilbert_grid(bits):
    """
    Generates a (2^bits x 2^bits) array of Hilbert indices in SW -> NW -> NE -> SE
    order, where row 0 is the bottom edge (y = 0) and column 0 is the left edge (x = 0).
    """
    n = 1 << bits
    h = np.arange(n * n, dtype=np.int64)
    ix, iy = hilbert_to_xy(h, bits)
    grid = np.empty((n, n), dtype=np.int64)
    grid[iy, ix] = h
    return grid


# ==========================================
# FIGURE 1: First 4 Iterations of the Hilbert Curve
# ==========================================
fig1, axes = plt.subplots(2, 2, figsize=(6.5, 6.5))
axes = axes.flatten()

line_widths = [3.6, 2.2, 1.3, 0.75]
curve_color = '#b84a4a'
bg_color = '#f4fcfd'
border_color = '#888888'

for idx, k in enumerate(range(1, 5)):
    ax = axes[idx]
    n = 1 << k
    h = np.arange(n * n, dtype=np.int64)
    ix, iy = hilbert_to_xy(h, k)

    # Cell centers in [0, 1]^2 with y increasing upward (SW -> NW -> NE -> SE)
    x = (ix + 0.5) / n
    y = (iy + 0.5) / n

    ax.plot(
        x, y,
        color=curve_color,
        linewidth=line_widths[idx],
        solid_joinstyle='miter',
        solid_capstyle='butt'
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect('equal')
    ax.set_facecolor(bg_color)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(rf"Iteration ${k}$ (${n} \times {n}$)", fontsize=11, pad=6)

    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(0.9)

plt.subplots_adjust(wspace=0.22, hspace=0.26)
fig1.savefig('hilbert_iterations.pdf', bbox_inches='tight')


# ==========================================
# FIGURE 2: High-Depth 2D Hilbert Color Map (Blue -> Red)
# ==========================================
COLORMAP_BITS = 10  # 1024 x 1024 = 1,048,576 distinct Hilbert indices
n_pix = 1 << COLORMAP_BITS

hilbert_grid = compute_hilbert_grid(COLORMAP_BITS)
hilbert_norm = hilbert_grid.astype(np.float64) / float(n_pix * n_pix - 1)

fig2, ax2 = plt.subplots(figsize=(6.2, 5.4))

im = ax2.imshow(
    hilbert_norm,
    cmap='coolwarm',
    origin='lower',
    extent=[0.0, 1.0, 0.0, 1.0],
    interpolation='nearest',
    vmin=0.0,
    vmax=1.0
)

ax2.set_xlabel('$x$', fontsize=13)
ax2.set_ylabel('$y$', fontsize=13)
ax2.set_title(
    rf"2D Hilbert Order ($B = {COLORMAP_BITS}$, ${n_pix} \times {n_pix}$ grid)",
    fontsize=12,
    pad=8
)

cbar = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
cbar.set_ticklabels([
    r'$0.00$ (SW)',
    r'$0.25$ (NW)',
    r'$0.50$ (NE)',
    r'$0.75$ (SE)',
    r'$1.00$'
])
cbar.set_label(r'Normalized Hilbert index $h / (4^B - 1)$', fontsize=11)

fig2.savefig('hilbert_colormap.pdf', bbox_inches='tight', dpi=300)

plt.show()
print("Saved: hilbert_iterations.pdf and hilbert_colormap.pdf")