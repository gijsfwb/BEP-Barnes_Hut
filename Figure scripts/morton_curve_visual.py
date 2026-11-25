import numpy as np
import matplotlib.pyplot as plt

# Match thesis figure typography
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'


def morton_to_xy(z, bits):
    """
    De-interleaves 1D Morton indices `z` into 2D integer grid coordinates (ix, iy),
    where even bits encode ix (column) and odd bits encode iy (row).
    """
    ix = np.zeros_like(z, dtype=np.int64)
    iy = np.zeros_like(z, dtype=np.int64)
    for b in range(bits):
        ix |= ((z >> (2 * b)) & 1) << b
        iy |= ((z >> (2 * b + 1)) & 1) << b
    return ix, iy


def dilate_bits(v, bits):
    """Spreads the lower `bits` of integer array `v` into even bit positions."""
    res = np.zeros_like(v, dtype=np.uint64)
    for b in range(bits):
        res |= ((v >> b) & np.uint64(1)) << np.uint64(2 * b)
    return res


def compute_morton_grid(bits):
    """
    Generates a (2^bits x 2^bits) array of Morton indices in NW -> NE -> SW -> SE
    Z-order, where row 0 is the top edge and column 0 is the left edge.
    """
    n = 1 << bits
    coords = np.arange(n, dtype=np.uint64)
    dilated = dilate_bits(coords, bits)
    # Row (iy) occupies odd bit positions; column (ix) occupies even bit positions
    return (dilated[:, None] << np.uint64(1)) | dilated[None, :]


# ==========================================
# FIGURE 1: First 4 Iterations of the Z-Order Curve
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
    z = np.arange(n * n, dtype=np.int64)
    ix, iy = morton_to_xy(z, k)

    # Cell centers in [0, 1]^2 with y inverted so row 0 is at the top (literal Z)
    x = (ix + 0.5) / n
    y = 1 - (iy + 0.5) / n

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
fig1.savefig('z_order_iterations.pdf', bbox_inches='tight')


# ==========================================
# FIGURE 2: High-Depth 2D Morton Color Map (Blue -> Red)
# ==========================================
COLORMAP_BITS = 10  # 1024 x 1024 = 1,048,576 distinct Morton indices
n_pix = 1 << COLORMAP_BITS

morton_grid = compute_morton_grid(COLORMAP_BITS)
morton_norm = morton_grid.astype(np.float64) / float(n_pix * n_pix - 1)

fig2, ax2 = plt.subplots(figsize=(6.2, 5.4))

# 'coolwarm' transitions smoothly from blue (0) to red (1);
# 'RdBu_r' or 'bwr' are direct alternatives for higher contrast.
im = ax2.imshow(
    morton_norm,
    cmap='coolwarm',
    origin='upper',
    extent=[0.0, 1.0, 0.0, 1.0],
    interpolation='nearest',
    vmin=0.0,
    vmax=1.0
)

ax2.set_xlabel('$x$', fontsize=13)
ax2.set_ylabel('$y$', fontsize=13)
ax2.set_title(
    rf"2D Morton Order ($B = {COLORMAP_BITS}$, ${n_pix} \times {n_pix}$ grid)",
    fontsize=12,
    pad=8
)

cbar = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
cbar.set_ticklabels([
    r'$0.00$ (NW)',
    r'$0.25$ (NE)',
    r'$0.50$ (SW)',
    r'$0.75$ (SE)',
    r'$1.00$'
])
cbar.set_label(r'Normalized Morton index $z / (4^B - 1)$', fontsize=11)

fig2.savefig('z_order_colormap.pdf', bbox_inches='tight', dpi=300)

plt.show()
print("Saved: z_order_iterations.pdf and z_order_colormap.pdf")