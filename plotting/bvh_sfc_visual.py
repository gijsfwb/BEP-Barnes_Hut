from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

# Match thesis typography (Computer Modern serif)
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"

OUT_DIR = Path(".")  # Change to Path("Figures") if running from the project root


# 1. Particle Class
class Particle:
    def __init__(self, x, y, mass, pid=None, code=0):
        self.x = x
        self.y = y
        self.mass = mass
        self.pid = pid
        self.code = code


# 2. Space-Filling Curve Key (Visual Convention from plotting/bvh_tree_visual.py)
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


# 3. 4-ary 2-Bit SFC BVH (matches nbody.trees.create_bvh_sfc_4ary)
class SFCBVHNode:
    def __init__(self, particles, depth=0, digit=None):
        self.particles = particles
        self.depth = depth
        self.digit = digit  # Base-4 digit q in {0, 1, 2, 3} at parent's split shift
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

    def subdivide(self):
        count = len(self.particles)
        if count <= 1:
            return

        diff = self.particles[0].code ^ self.particles[-1].code
        if diff == 0:
            # Degenerate case: identical quantized SFC keys -> balanced fallback
            k = 4 if count >= 4 else count
            groups = [
                (None, self.particles[(i * count) // k : ((i + 1) * count) // k])
                for i in range(k)
            ]
        else:
            shift = ((diff.bit_length() - 1) // 2) * 2
            buckets = ([], [], [], [])
            for p in self.particles:
                buckets[(p.code >> shift) & 3].append(p)
            groups = [(q, g) for q, g in enumerate(buckets) if g]

        for q, g in groups:
            child = SFCBVHNode(g, depth=self.depth + 1, digit=q)
            child.subdivide()
            self.children.append(child)


def build_sfc_bvh(particles):
    root = SFCBVHNode(particles, depth=0)
    root.subdivide()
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


# 4. Plotting Helpers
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
        max_internal_d = max_d - 1
        handles = [
            Line2D([0], [0], color=DEPTH_COLORS[0], lw=1.0, ls="--", label="Depth 0 (Root)"),
        ]
        for d in range(1, min(max_internal_d, 4) + 1):
            c = DEPTH_COLORS[d]
            lw = max(0.7, (1.75 - 0.35 * (d - 1)) * lw_scale)
            lbl = "Depth 4+" if (d == 4 and max_internal_d > 4) else f"Depth {d}"
            handles.append(Line2D([0], [0], color=c, lw=lw, ls="-", label=lbl))
        ax.legend(
            handles=handles,
            loc="lower right",
            fontsize=8.2,
            framealpha=0.92,
            handlelength=1.8,
        )

    fig.savefig(OUT_DIR / filename, bbox_inches="tight")
    return fig


def save_bvh_tree_figure(root, filename):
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
            edge_lbl = f"$q={child.digit}$" if child.digit is not None else f"$C_{i + 1}$"
            ax.text(
                mid_x,
                mid_y,
                edge_lbl,
                fontsize=font_sz * 0.85,
                ha="center",
                va="center",
                bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none"),
                zorder=2,
            )
            draw_node(child)

    draw_node(root)
    fig.savefig(OUT_DIR / filename, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 5. Scene 1: 9 Bodies (Hilbert SW-start)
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

    keyed_h9 = sorted(
        ((hilbert_key_sw(x, y), x, y, m) for x, y, m in coords_and_masses_random),
        key=lambda t: t[0],
    )
    particles_h9 = [
        Particle(x, y, m, pid=i + 1, code=code)
        for i, (code, x, y, m) in enumerate(keyed_h9)
    ]

    root_h9 = build_sfc_bvh(particles_h9)
    save_bvh_subdivision_figure(
        root_h9,
        particles_h9,
        "bvh_sfc_subdivision_hilbert.pdf",
        numbered=True,
        show_sfc_path=True,
        shade_depth1=True,
    )
    save_bvh_tree_figure(root_h9, "bvh_sfc_tree_hilbert.pdf")

    # 6. Scene 2: 100 Bodies (Subdivision Only)
    rng = np.random.default_rng(42)
    cluster_1 = rng.normal(loc=[0.32, 0.35], scale=0.10, size=(55, 2))
    cluster_2 = rng.normal(loc=[0.74, 0.72], scale=0.07, size=(25, 2))
    background = rng.uniform(low=0.03, high=0.97, size=(20, 2))
    pts_100 = np.clip(np.vstack([cluster_1, cluster_2, background]), 0.02, 0.98)
    masses_100 = rng.uniform(0.5, 1.5, size=100)

    keyed_h100 = sorted(
        (
            (hilbert_key_sw(float(x), float(y)), float(x), float(y), float(m))
            for (x, y), m in zip(pts_100, masses_100)
        ),
        key=lambda t: t[0],
    )
    particles_h100 = [
        Particle(x, y, m, code=code) for code, x, y, m in keyed_h100
    ]

    root_h100 = build_sfc_bvh(particles_h100)
    save_bvh_subdivision_figure(
        root_h100,
        particles_h100,
        "bvh_sfc_subdivision_100_hilbert.pdf",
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

    for label, r in [
        ("9-body 2-bit SFC BVH (Hilbert)", root_h9),
        ("100-body 2-bit SFC BVH (Hilbert)", root_h100),
    ]:
        n_tot, n_leaf, max_d = tree_summary(r)
        print(f"{label:<34}: {n_tot:3d} nodes ({n_leaf:3d} leaves), max depth = {max_d}")

    plt.show()