import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

# Match thesis typography (Computer Modern serif)
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"


# 1. Base Class for Particles
class Particle:
    def __init__(self, x, y, mass, pid=None):
        self.x = x
        self.y = y
        self.mass = mass
        self.pid = pid


# 2. 1D Perimeter-SAH Split Helper (mirrors nbody.trees._find_best_split_1d_sah)
def _find_best_split_1d_sah_py(particles):
    n = len(particles)
    suf = [None] * n
    sx0 = sx1 = particles[-1].x
    sy0 = sy1 = particles[-1].y
    suf[-1] = (sx0, sx1, sy0, sy1)

    for i in range(n - 2, -1, -1):
        p = particles[i]
        if p.x < sx0:
            sx0 = p.x
        elif p.x > sx1:
            sx1 = p.x
        if p.y < sy0:
            sy0 = p.y
        elif p.y > sy1:
            sy1 = p.y
        suf[i] = (sx0, sx1, sy0, sy1)

    mid_target = n // 2
    if (sx1 - sx0) + (sy1 - sy0) <= 0.0:
        return mid_target

    px0 = px1 = particles[0].x
    py0 = py1 = particles[0].y
    best_split = mid_target
    best_cost = float("inf")

    for m in range(1, n):
        p_l = (px1 - px0) + (py1 - py0)
        rx0, rx1, ry0, ry1 = suf[m]
        p_r = (rx1 - rx0) + (ry1 - ry0)
        cost = m * p_l + (n - m) * p_r

        if cost < best_cost or (
            cost == best_cost and abs(m - mid_target) < abs(best_split - mid_target)
        ):
            best_cost = cost
            best_split = m

        p = particles[m]
        if p.x < px0:
            px0 = p.x
        elif p.x > px1:
            px1 = p.x
        if p.y < py0:
            py0 = p.y
        elif p.y > py1:
            py1 = p.y

    return best_split


# 3. 4-ary BVH Data Structure (supports mode="quartile" and mode="sah")
class BVHNode:
    def __init__(self, particles, depth=0):
        self.particles = particles
        self.depth = depth
        self.children = []

        self.total_mass = sum(p.mass for p in particles)
        self.com_x = sum(p.x * p.mass for p in particles) / self.total_mass
        self.com_y = sum(p.y * p.mass for p in particles) / self.total_mass

        self.x_min = min(p.x for p in particles)
        self.x_max = max(p.x for p in particles)
        self.y_min = min(p.y for p in particles)
        self.y_max = max(p.y for p in particles)
        self.s_box = max(self.x_max - self.x_min, self.y_max - self.y_min)

        self.plot_x = 0.0
        self.plot_y = 0.0

    def subdivide(self, mode="quartile"):
        count = len(self.particles)
        if count <= 1:
            return

        if mode == "quartile":
            k = 4 if count >= 4 else count
            ranges = [
                ((child_i * count) // k, ((child_i + 1) * count) // k)
                for child_i in range(k)
            ]
        elif mode == "sah":
            if count <= 4:
                ranges = [(i, i + 1) for i in range(count)]
            else:
                mid = _find_best_split_1d_sah_py(self.particles)
                ranges = []
                if mid > 1:
                    s1 = _find_best_split_1d_sah_py(self.particles[:mid])
                    ranges.extend([(0, s1), (s1, mid)])
                else:
                    ranges.append((0, mid))
                if count - mid > 1:
                    s3 = mid + _find_best_split_1d_sah_py(self.particles[mid:])
                    ranges.extend([(mid, s3), (s3, count)])
                else:
                    ranges.append((mid, count))
        else:
            raise ValueError(f"Unknown BVH mode: {mode!r}")

        for c_start, c_end in ranges:
            child = BVHNode(self.particles[c_start:c_end], depth=self.depth + 1)
            child.subdivide(mode=mode)
            self.children.append(child)


# 4. Space-Filling Curve Keys (Visual Conventions from Barnes Hut tree visual.py)
def morton_key_nw(x, y, bits=16):
    """Morton Z-order key on [0, 1)^2 starting in NW: NW (0) -> NE (1) -> SW (2) -> SE (3)."""
    n = 1 << bits
    ix = min(max(int(x * n), 0), n - 1)
    iy_top = min(max(int((1.0 - y) * n), 0), n - 1)
    z = 0
    for b in range(bits):
        z |= ((ix >> b) & 1) << (2 * b)
        z |= ((iy_top >> b) & 1) << (2 * b + 1)
    return z


def hilbert_key_sw(x, y, bits=16):
    """Hilbert curve key on [0, 1)^2 starting in SW: SW (0) -> NW (1) -> NE (2) -> SE (3)."""
    n = 1 << bits
    max_int = n - 1
    ix = min(max(int(x * n), 0), max_int)
    iy = min(max(int(y * n), 0), max_int)

    h = 0
    for k in range(bits - 1, -1, -1):
        rx = (ix >> k) & 1
        ry = (iy >> k) & 1
        quad = (3 * rx) ^ ry
        h = (h << 2) | quad

        if ry == 0:
            if rx == 1:
                ix ^= max_int
                iy ^= max_int
            ix, iy = iy, ix
    return h


def build_bvh(particles, mode="quartile"):
    root = BVHNode(particles, depth=0)
    root.subdivide(mode=mode)
    return root


def tree_summary(root):
    """Returns (total_nodes, leaf_count, max_depth)."""
    nodes = [0]
    leaves = [0]
    max_d = [0]

    def walk(node):
        nodes[0] += 1
        if node.depth > max_d[0]:
            max_d[0] = node.depth
        if not node.children:
            leaves[0] += 1
        else:
            for c in node.children:
                walk(c)

    walk(root)
    return nodes[0], leaves[0], max_d[0]


# 5. Plotting Helpers
DEPTH_COLORS = {
    0: "#555555",  # Root AABB (dashed)
    1: "#7e22ce",  # Depth 1 (purple)
    2: "#0284c7",  # Depth 2 (blue)
    3: "#d97706",  # Depth 3 (amber)
    4: "#059669",  # Depth 4+ (emerald)
}


def plot_bvh_aabbs(
    node,
    ax,
    lw_scale=1.0,
    show_com=True,
    com_size=7,
    com_lw=1.2,
    com_alpha=1.0,
    shade_depth1=False,
):
    """Recursively draws tight AABBs for all internal BVH nodes, styled by depth."""
    if len(node.particles) > 1:
        color = DEPTH_COLORS.get(node.depth, DEPTH_COLORS[4])
        if node.depth == 0:
            lw = 1.0 * lw_scale
            ls = "--"
            alpha = 0.75
            facecolor = "none"
        else:
            lw = max(0.55, (1.75 - 0.35 * (node.depth - 1)) * lw_scale)
            ls = "-"
            alpha = 0.88 if node.depth == 1 else 0.78
            facecolor = color if (shade_depth1 and node.depth == 1) else "none"

        w = node.x_max - node.x_min
        h = node.y_max - node.y_min

        if facecolor != "none":
            fill_rect = patches.Rectangle(
                (node.x_min, node.y_min),
                w,
                h,
                linewidth=0.0,
                facecolor=facecolor,
                alpha=0.09,
                zorder=1,
            )
            ax.add_patch(fill_rect)

        edge_rect = patches.Rectangle(
            (node.x_min, node.y_min),
            w,
            h,
            linewidth=lw,
            linestyle=ls,
            edgecolor=color,
            facecolor="none",
            alpha=alpha,
            zorder=2 + 0.1 * node.depth,
        )
        ax.add_patch(edge_rect)

        if show_com:
            ax.plot(
                node.com_x,
                node.com_y,
                "+",
                color="crimson",
                markersize=com_size,
                markeredgewidth=com_lw,
                alpha=com_alpha,
                zorder=4,
            )

    for child in node.children:
        plot_bvh_aabbs(
            child,
            ax,
            lw_scale=lw_scale,
            show_com=show_com,
            com_size=com_size,
            com_lw=com_lw,
            com_alpha=com_alpha,
            shade_depth1=shade_depth1,
        )


def save_bvh_subdivision_figure(
    root,
    particles,
    filename,
    numbered=True,
    show_sfc_path=True,
    shade_depth1=True,
    show_depth_legend=False,
    lw_scale=1.0,
    com_size=7,
    com_lw=1.2,
    com_alpha=1.0,
    mass_scale=85,
    edge_lw=1.0,
):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$", fontsize=14)
    ax.set_ylabel("$y$", fontsize=14)

    if show_sfc_path:
        ax.plot(
            [p.x for p in particles],
            [p.y for p in particles],
            linestyle=":",
            linewidth=1.0,
            color="#888888",
            alpha=0.75,
            zorder=1.5,
        )

    plot_bvh_aabbs(
        root,
        ax,
        lw_scale=lw_scale,
        show_com=True,
        com_size=com_size,
        com_lw=com_lw,
        com_alpha=com_alpha,
        shade_depth1=shade_depth1,
    )

    ax.scatter(
        [p.x for p in particles],
        [p.y for p in particles],
        s=[p.mass * mass_scale for p in particles],
        c="C0",
        edgecolors="black",
        linewidths=edge_lw,
        zorder=5,
    )

    if numbered:
        for p in particles:
            ax.annotate(
                f"${p.pid}$",
                (p.x, p.y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                color="black",
                bbox=dict(
                    boxstyle="round,pad=0.1",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.75,
                ),
                zorder=6,
            )

    if show_depth_legend:
        _, _, max_d = tree_summary(root)
        handles = [
            Line2D([0], [0], color=DEPTH_COLORS[0], lw=1.0, ls="--", label="Depth 0 (Root)"),
        ]
        for d in range(1, min(max_d, 5)):
            c = DEPTH_COLORS.get(d, DEPTH_COLORS[4])
            lw = max(0.7, (1.75 - 0.35 * (d - 1)) * lw_scale)
            lbl = f"Depth {d}+" if d == 4 and max_d > 5 else f"Depth {d}"
            handles.append(Line2D([0], [0], color=c, lw=lw, ls="-", label=lbl))
        ax.legend(
            handles=handles,
            loc="lower right",
            fontsize=8.2,
            framealpha=0.92,
            handlelength=1.8,
        )

    fig.savefig(filename, bbox_inches="tight")
    return fig


def save_bvh_tree_figure(root, filename, edge_prefix="Q"):
    leaf_counter = [0]
    max_tree_depth = [0]

    def assign_positions(node):
        node.plot_y = -node.depth * 1.15
        if node.depth > max_tree_depth[0]:
            max_tree_depth[0] = node.depth
        if not node.children:
            node.plot_x = leaf_counter[0] * 1.0
            leaf_counter[0] += 1
        else:
            for child in node.children:
                assign_positions(child)
            node.plot_x = 0.5 * (node.children[0].plot_x + node.children[-1].plot_x)

    assign_positions(root)

    total_leaves = leaf_counter[0]
    fig_h = max(4.4, 1.45 * max_tree_depth[0] + 1.5)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    ax.set_xlim(-0.7, total_leaves - 0.3)
    ax.set_ylim(-max_tree_depth[0] * 1.15 - 0.45, 0.45)
    ax.axis("off")

    box_w = 0.86
    box_h = 0.48
    font_sz = min(7.8, 115.0 / max(total_leaves, 1))

    def draw_node(node):
        if len(node.particles) == 1:
            pid = node.particles[0].pid
            label = (
                f"$\\mathbf{{Body\\ {pid}}}$\n"
                f"$M={node.total_mass:.1f}$\n"
                f"$({node.com_x:.2f},{node.com_y:.2f})$"
            )
            facecolor, edgecolor = "#eef6fc", "black"
        else:
            label = (
                f"$M={node.total_mass:.1f},\\ s={node.s_box:.2f}$\n"
                f"$({node.com_x:.2f},{node.com_y:.2f})$"
            )
            facecolor = "white"
            edgecolor = DEPTH_COLORS.get(node.depth, "black") if node.depth > 0 else "black"

        rect = patches.FancyBboxPatch(
            (node.plot_x - box_w / 2, node.plot_y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linestyle="-",
            linewidth=1.1 if node.depth == 1 else 0.9,
            zorder=3,
        )
        ax.add_patch(rect)

        ax.text(
            node.plot_x,
            node.plot_y,
            label,
            ha="center",
            va="center",
            fontsize=font_sz,
            color="black",
            linespacing=1.15,
            zorder=4,
        )

        for i, child in enumerate(node.children):
            x0, y0 = node.plot_x, node.plot_y - box_h / 2
            x1, y1 = child.plot_x, child.plot_y + box_h / 2
            ax.plot([x0, x1], [y0, y1], color="black", lw=0.85, zorder=1)

            mid_x = 0.38 * x0 + 0.62 * x1
            mid_y = 0.38 * y0 + 0.62 * y1
            prefix = edge_prefix if len(node.children) == 4 else "C"
            ax.text(
                mid_x,
                mid_y,
                f"${prefix}_{i + 1}$",
                fontsize=font_sz * 0.85,
                ha="center",
                va="center",
                bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none"),
                zorder=2,
            )
            draw_node(child)

    draw_node(root)
    fig.savefig(filename, bbox_inches="tight")
    return fig


# 6. Scene 1: 9 Bodies (identical coordinates to Barnes Hut tree visual.py)
coords_and_masses_random = [
    (0.72, 0.25, 1.3),  # SE
    (0.35, 0.82, 0.8),  # NW
    (0.19, 0.21, 0.6),  # SW
    (0.75, 0.78, 1.4),  # NE
    (0.14, 0.38, 0.7),  # SW
    (0.15, 0.85, 1.2),  # NW
    (0.36, 0.15, 1.0),  # SW
    (0.38, 0.62, 1.1),  # NW
    (0.12, 0.14, 0.9),  # SW
]

coords_hilbert_9 = sorted(coords_and_masses_random, key=lambda c: hilbert_key_sw(c[0], c[1]))
particles_hilbert_9 = [Particle(x, y, m, i + 1) for i, (x, y, m) in enumerate(coords_hilbert_9)]

coords_morton_9 = sorted(coords_and_masses_random, key=lambda c: morton_key_nw(c[0], c[1]))
particles_morton_9 = [Particle(x, y, m, i + 1) for i, (x, y, m) in enumerate(coords_morton_9)]

# A. Quartile BVH (9 bodies)
root_hilbert_q9 = build_bvh(particles_hilbert_9, mode="quartile")
save_bvh_subdivision_figure(
    root_hilbert_q9, particles_hilbert_9, "bvh_subdivision_hilbert.pdf",
    numbered=True, show_sfc_path=True, shade_depth1=True,
)
save_bvh_tree_figure(root_hilbert_q9, "bvh_tree_hilbert.pdf", edge_prefix="Q")

root_morton_q9 = build_bvh(particles_morton_9, mode="quartile")
save_bvh_subdivision_figure(
    root_morton_q9, particles_morton_9, "bvh_subdivision_morton.pdf",
    numbered=True, show_sfc_path=True, shade_depth1=True,
)
save_bvh_tree_figure(root_morton_q9, "bvh_tree_morton.pdf", edge_prefix="Q")

# B. 1D-SAH BVH (9 bodies, Hilbert-sorted)
root_hilbert_sah9 = build_bvh(particles_hilbert_9, mode="sah")
save_bvh_subdivision_figure(
    root_hilbert_sah9, particles_hilbert_9, "bvh_sah_subdivision_hilbert.pdf",
    numbered=True, show_sfc_path=True, shade_depth1=True,
)
save_bvh_tree_figure(root_hilbert_sah9, "bvh_sah_tree_hilbert.pdf", edge_prefix="C")


# 7. Scene 2: 100 Bodies (identical seed and distribution to Barnes Hut tree visual.py)
rng = np.random.default_rng(42)
cluster_1 = rng.normal(loc=[0.32, 0.35], scale=0.10, size=(55, 2))
cluster_2 = rng.normal(loc=[0.74, 0.72], scale=0.07, size=(25, 2))
background = rng.uniform(low=0.03, high=0.97, size=(20, 2))
pts_100 = np.clip(np.vstack([cluster_1, cluster_2, background]), 0.02, 0.98)
masses_100 = rng.uniform(0.5, 1.5, size=100)
raw_100 = [(float(x), float(y), float(m)) for (x, y), m in zip(pts_100, masses_100)]

sorted_h_100 = sorted(raw_100, key=lambda c: hilbert_key_sw(c[0], c[1]))
particles_h_100 = [Particle(x, y, m) for x, y, m in sorted_h_100]

sorted_m_100 = sorted(raw_100, key=lambda c: morton_key_nw(c[0], c[1]))
particles_m_100 = [Particle(x, y, m) for x, y, m in sorted_m_100]

sub100_kwargs = dict(
    numbered=False,
    show_sfc_path=False,
    shade_depth1=False,
    show_depth_legend=True,
    lw_scale=0.85,
    com_size=4.5,
    com_lw=0.9,
    com_alpha=0.75,
    mass_scale=22,
    edge_lw=0.6,
)

# A. Quartile BVH (100 bodies)
root_h_q100 = build_bvh(particles_h_100, mode="quartile")
save_bvh_subdivision_figure(root_h_q100, particles_h_100, "bvh_subdivision_100_hilbert.pdf", **sub100_kwargs)

root_m_q100 = build_bvh(particles_m_100, mode="quartile")
save_bvh_subdivision_figure(root_m_q100, particles_m_100, "bvh_subdivision_100_morton.pdf", **sub100_kwargs)

# B. 1D-SAH BVH (100 bodies, Hilbert-sorted)
root_h_sah100 = build_bvh(particles_h_100, mode="sah")
save_bvh_subdivision_figure(root_h_sah100, particles_h_100, "bvh_sah_subdivision_100_hilbert.pdf", **sub100_kwargs)

for label, r in [
    ("9-body Quartile (Hilbert)", root_hilbert_q9),
    ("9-body 1D-SAH   (Hilbert)", root_hilbert_sah9),
    ("100-body Quartile (Hilbert)", root_h_q100),
    ("100-body 1D-SAH   (Hilbert)", root_h_sah100),
]:
    n_tot, n_leaf, max_d = tree_summary(r)
    print(f"{label:<28}: {n_tot:3d} nodes ({n_leaf:3d} leaves), max depth = {max_d}")

plt.show()