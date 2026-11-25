import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Use built-in LaTeX-style fonts (Computer Modern)
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'


# 1. Base Class for Particles
class Particle:
    def __init__(self, x, y, mass, pid=None):
        self.x = x
        self.y = y
        self.mass = mass
        self.pid = pid


# 2. Quadtree Data Structure
class QuadNode:
    def __init__(self, x_min, y_min, size, depth=0):
        self.x_min = x_min
        self.y_min = y_min
        self.size = size
        self.depth = depth
        self.particles = []
        self.children = []  # Always 0 (leaf) or 4 [NW, NE, SW, SE]
        self.total_mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0

        # Plotting coordinates
        self.plot_x = 0.0
        self.plot_y = 0.0

    def insert(self, p):
        if not (self.x_min <= p.x < self.x_min + self.size and
                self.y_min <= p.y < self.y_min + self.size):
            return False
        self.particles.append(p)
        return True

    def subdivide_and_compute(self):
        n_particles = len(self.particles)

        # Base Case 1: 0 particles -> Empty leaf cell
        if n_particles == 0:
            self.total_mass = 0.0
            return

        # Compute Total Mass and Center of Mass
        self.total_mass = sum(p.mass for p in self.particles)
        self.com_x = sum(p.x * p.mass for p in self.particles) / self.total_mass
        self.com_y = sum(p.y * p.mass for p in self.particles) / self.total_mass

        # Base Case 2: Exactly 1 particle -> Leaf cell (True Barnes-Hut stop condition)
        if n_particles == 1:
            return

        # Recursive Step: >1 particles -> Always split into 4 quadrants
        h = self.size / 2.0
        nw = QuadNode(self.x_min,     self.y_min + h, h, self.depth + 1)
        ne = QuadNode(self.x_min + h, self.y_min + h, h, self.depth + 1)
        sw = QuadNode(self.x_min,     self.y_min,     h, self.depth + 1)
        se = QuadNode(self.x_min + h, self.y_min,     h, self.depth + 1)

        for p in self.particles:
            if nw.insert(p): continue
            if ne.insert(p): continue
            if sw.insert(p): continue
            if se.insert(p): continue

        self.children = [nw, ne, sw, se]
        for child in self.children:
            child.subdivide_and_compute()


# 3. Space-Filling Curve Keys (Visual Conventions)
def morton_key_nw(x, y, bits=16):
    """
    Morton Z-order key on [0, 1)^2 starting in the NW quadrant:
    NW (0) -> NE (1) -> SW (2) -> SE (3).
    """
    n = 1 << bits
    ix = min(max(int(x * n), 0), n - 1)
    iy_top = min(max(int((1.0 - y) * n), 0), n - 1)
    z = 0
    for b in range(bits):
        z |= ((ix >> b) & 1) << (2 * b)
        z |= ((iy_top >> b) & 1) << (2 * b + 1)
    return z


def hilbert_key_sw(x, y, bits=16):
    """
    Hilbert curve key on [0, 1)^2 starting in the SW quadrant:
    SW (0) -> NW (1) -> NE (2) -> SE (3).
    """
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


# 4. Plotting Helpers
def build_tree(particles):
    root = QuadNode(0.0, 0.0, 1.0)
    for p in particles:
        root.insert(p)
    root.subdivide_and_compute()
    return root


def plot_boundary(node, ax, lw=1.1, show_com=True, com_size=7, com_lw=1.2, com_alpha=1.0):
    rect = patches.Rectangle((node.x_min, node.y_min), node.size, node.size,
                             linewidth=lw, edgecolor='purple', facecolor='none', alpha=0.85)
    ax.add_patch(rect)
    if show_com and len(node.particles) > 1:
        ax.plot(node.com_x, node.com_y, '+', color='crimson',
                markersize=com_size, markeredgewidth=com_lw, alpha=com_alpha, zorder=4)
    for child in node.children:
        plot_boundary(child, ax, lw=lw, show_com=show_com,
                      com_size=com_size, com_lw=com_lw, com_alpha=com_alpha)


def save_subdivision_figure(root, particles, filename, numbered=True,
                            lw=1.1, com_size=7, com_lw=1.2, com_alpha=1.0,
                            mass_scale=85, edge_lw=1.0):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_xlabel('$x$', fontsize=14)
    ax.set_ylabel('$y$', fontsize=14)

    plot_boundary(root, ax, lw=lw, show_com=True,
                  com_size=com_size, com_lw=com_lw, com_alpha=com_alpha)
    ax.scatter([p.x for p in particles], [p.y for p in particles],
               s=[p.mass * mass_scale for p in particles], c='C0',
               edgecolors='black', linewidths=edge_lw, zorder=5)

    if numbered:
        for p in particles:
            ax.annotate(
                f"${p.pid}$",
                (p.x, p.y),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=10,
                fontweight='bold',
                color='black',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none', alpha=0.75),
                zorder=6
            )

    fig.savefig(filename, bbox_inches='tight')
    return fig


def save_tree_figure(root, filename):
    leaf_counter = [0]
    max_tree_depth = [0]

    def assign_tree_positions(node):
        node.plot_y = -node.depth * 1.15
        if node.depth > max_tree_depth[0]:
            max_tree_depth[0] = node.depth
        if not node.children:
            node.plot_x = leaf_counter[0] * 1.0
            leaf_counter[0] += 1
        else:
            for child in node.children:
                assign_tree_positions(child)
            node.plot_x = 0.5 * (node.children[0].plot_x + node.children[-1].plot_x)

    assign_tree_positions(root)

    total_leaves = leaf_counter[0]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlim(-0.8, total_leaves - 0.2)
    ax.set_ylim(-max_tree_depth[0] * 1.15 - 0.5, 0.5)
    ax.axis('off')

    box_w = 0.86
    box_h = 0.44
    font_sz = min(7.0, 115.0 / max(total_leaves, 1))
    quad_labels = ['NW', 'NE', 'SW', 'SE']

    def draw_tree(node):
        if len(node.particles) == 0:
            label = "$M=0$\n$\\mathrm{empty}$"
            facecolor, edgecolor, ls, text_color = '#f5f5f5', '#888888', '--', '#555555'
        elif len(node.particles) == 1:
            pid = node.particles[0].pid
            label = f"$\\mathbf{{Body\\ {pid}}}$\n$M={node.total_mass:.1f}$\n$({node.com_x:.2f},{node.com_y:.2f})$"
            facecolor, edgecolor, ls, text_color = '#eef6fc', 'black', '-', 'black'
        else:
            label = f"$M={node.total_mass:.1f}$\n$({node.com_x:.2f},{node.com_y:.2f})$"
            facecolor, edgecolor, ls, text_color = 'white', 'black', '-', 'black'

        rect = patches.FancyBboxPatch(
            (node.plot_x - box_w / 2, node.plot_y - box_h / 2),
            box_w, box_h,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=facecolor, edgecolor=edgecolor, linestyle=ls, linewidth=0.9, zorder=3
        )
        ax.add_patch(rect)

        ax.text(node.plot_x, node.plot_y, label, ha='center', va='center',
                fontsize=font_sz, color=text_color, linespacing=1.1, zorder=4)

        if node.children:
            for i, child in enumerate(node.children):
                x0, y0 = node.plot_x, node.plot_y - box_h / 2
                x1, y1 = child.plot_x, child.plot_y + box_h / 2
                ax.plot([x0, x1], [y0, y1], color='black', lw=0.8, zorder=1)

                mid_x = 0.38 * x0 + 0.62 * x1
                mid_y = 0.38 * y0 + 0.62 * y1
                ax.text(mid_x, mid_y, quad_labels[i], fontsize=font_sz * 0.85,
                        ha='center', va='center',
                        bbox=dict(boxstyle='square,pad=0.04', facecolor='white', edgecolor='none'), zorder=2)

                draw_tree(child)

    draw_tree(root)
    fig.savefig(filename, bbox_inches='tight')
    return fig, total_leaves, max_tree_depth[0]


# 5. Setup Scene 1: 9 Bodies (Random, Morton NW, and Hilbert SW Orderings)
coords_and_masses_random = [
    (0.72, 0.25, 1.3),  # Body 1 (SE)
    (0.35, 0.82, 0.8),  # Body 2 (NW)
    (0.19, 0.21, 0.6),  # Body 3 (SW)
    (0.75, 0.78, 1.4),  # Body 4 (NE)
    (0.14, 0.38, 0.7),  # Body 5 (SW)
    (0.15, 0.85, 1.2),  # Body 6 (NW)
    (0.36, 0.15, 1.0),  # Body 7 (SW)
    (0.38, 0.62, 1.1),  # Body 8 (NW)
    (0.12, 0.14, 0.9),  # Body 9 (SW)
]

# A. Random Order
particles_random = [Particle(x, y, m, i + 1) for i, (x, y, m) in enumerate(coords_and_masses_random)]
root_random = build_tree(particles_random)
save_subdivision_figure(root_random, particles_random, 'barnes_hut_subdivision.pdf', numbered=True)
_, total_leaves, max_depth = save_tree_figure(root_random, 'barnes_hut_tree.pdf')

# B. Morton Order (NW -> NE -> SW -> SE)
coords_morton = sorted(coords_and_masses_random, key=lambda c: morton_key_nw(c[0], c[1]))
particles_morton = [Particle(x, y, m, i + 1) for i, (x, y, m) in enumerate(coords_morton)]
root_morton = build_tree(particles_morton)
save_subdivision_figure(root_morton, particles_morton, 'barnes_hut_subdivision_morton.pdf', numbered=True)
save_tree_figure(root_morton, 'barnes_hut_tree_morton.pdf')

# C. Hilbert Order (SW -> NW -> NE -> SE)
coords_hilbert = sorted(coords_and_masses_random, key=lambda c: hilbert_key_sw(c[0], c[1]))
particles_hilbert = [Particle(x, y, m, i + 1) for i, (x, y, m) in enumerate(coords_hilbert)]
root_hilbert = build_tree(particles_hilbert)
save_subdivision_figure(root_hilbert, particles_hilbert, 'barnes_hut_subdivision_hilbert.pdf', numbered=True)
save_tree_figure(root_hilbert, 'barnes_hut_tree_hilbert.pdf')


# 6. Setup Scene 2: Spatial Subdivision (100 Bodies, No Tree)
rng = np.random.default_rng(42)
cluster_1 = rng.normal(loc=[0.32, 0.35], scale=0.10, size=(55, 2))
cluster_2 = rng.normal(loc=[0.74, 0.72], scale=0.07, size=(25, 2))
background = rng.uniform(low=0.03, high=0.97, size=(20, 2))
pts_100 = np.clip(np.vstack([cluster_1, cluster_2, background]), 0.02, 0.98)
masses_100 = rng.uniform(0.5, 1.5, size=100)

particles_100 = [Particle(x, y, m) for (x, y), m in zip(pts_100, masses_100)]
root_100 = build_tree(particles_100)
save_subdivision_figure(
    root_100, particles_100, 'barnes_hut_subdivision_100.pdf',
    numbered=False, lw=0.75, com_size=4.5, com_lw=0.9, com_alpha=0.75,
    mass_scale=22, edge_lw=0.6
)

plt.show()
print(f"Done! 9-body tree has {total_leaves} leaf boxes across {max_depth} levels.")
print("Saved: barnes_hut_subdivision.pdf, barnes_hut_tree.pdf, "
      "barnes_hut_subdivision_morton.pdf, barnes_hut_tree_morton.pdf, "
      "barnes_hut_subdivision_hilbert.pdf, barnes_hut_tree_hilbert.pdf, "
      "and barnes_hut_subdivision_100.pdf")