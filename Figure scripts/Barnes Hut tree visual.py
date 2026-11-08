import os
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

    def subdivide_and_compute(self, max_depth=20):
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
        if n_particles == 1 or self.depth >= max_depth:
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
            child.subdivide_and_compute(max_depth)

# 3. Setup Scene 1: 9 Bodies (Produces a complete, exact 3-level tree where EVERY body is isolated)
coords_and_masses = [
    # NW quadrant (3 bodies -> splits to depth 2 & 3)
    (0.15, 0.85, 1.2),
    (0.35, 0.82, 0.8),
    (0.38, 0.62, 1.1),
    # NE quadrant (1 body -> stops immediately at depth 1!)
    (0.75, 0.78, 1.4),
    # SW quadrant (4 bodies in a cluster -> splits down to depth 3)
    (0.12, 0.14, 0.9),
    (0.19, 0.21, 0.6),
    (0.36, 0.15, 1.0),
    (0.14, 0.38, 0.7),
    # SE quadrant (1 body -> stops immediately at depth 1!)
    (0.72, 0.25, 1.3)
]

particles = [Particle(x, y, m, i + 1) for i, (x, y, m) in enumerate(coords_and_masses)]

root = QuadNode(0.0, 0.0, 1.0)
for p in particles:
    root.insert(p)
root.subdivide_and_compute()

# ==========================================
# FIGURE 1: Spatial Subdivision (9 Bodies, Numbered)
# ==========================================
fig1, ax1 = plt.subplots(figsize=(5.5, 5.5))
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.set_aspect('equal')
ax1.set_xlabel('$x$', fontsize=14)
ax1.set_ylabel('$y$', fontsize=14)

def plot_boundary(node, ax, lw=1.1, show_com=True, com_size=7):
    rect = patches.Rectangle((node.x_min, node.y_min), node.size, node.size,
                             linewidth=lw, edgecolor='purple', facecolor='none', alpha=0.85)
    ax.add_patch(rect)
    # Mark Center of Mass for internal nodes with more than 1 particle
    if show_com and len(node.particles) > 1:
        ax1.plot(node.com_x, node.com_y, '+', color='crimson',
                 markersize=com_size, markeredgewidth=1.2, zorder=4) if ax is ax1 else \
        ax.plot(node.com_x, node.com_y, '+', color='crimson',
                markersize=com_size, markeredgewidth=0.9, alpha=0.75, zorder=4)
    for child in node.children:
        plot_boundary(child, ax, lw=lw, show_com=show_com, com_size=com_size)

plot_boundary(root, ax1, lw=1.1, show_com=True, com_size=7)
ax1.scatter([p.x for p in particles], [p.y for p in particles],
            s=[p.mass * 85 for p in particles], c='C0', edgecolors='black', zorder=5)

# Number each particle in the 9-body spatial subdivision
for p in particles:
    ax1.annotate(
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

fig1.savefig('barnes_hut_subdivision.pdf', bbox_inches='tight')

# ==========================================
# FIGURE 2: Full Exact Tree (9 Bodies, Numbered)
# ==========================================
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
        # Center parent horizontally above its 4 children
        node.plot_x = 0.5 * (node.children[0].plot_x + node.children[-1].plot_x)

assign_tree_positions(root)

total_leaves = leaf_counter[0]
fig2, ax2 = plt.subplots(figsize=(12, 5.5))
ax2.set_xlim(-0.8, total_leaves - 0.2)
ax2.set_ylim(-max_tree_depth[0] * 1.15 - 0.5, 0.5)
ax2.axis('off')

# Explicit data-coordinate box dimensions so text always fits inside
BOX_W = 0.86
BOX_H = 0.44

def draw_tree(node):
    # Draw explicit rectangle in data coordinates
    if len(node.particles) == 0:
        label = "$M=0$\n$\\mathrm{empty}$"
        facecolor, edgecolor, ls, text_color = '#f5f5f5', '#888888', '--', '#555555'
    elif len(node.particles) == 1:
        # Leaf with 1 particle (includes Body ID to match Figure 1)
        pid = node.particles[0].pid
        label = f"$\\mathbf{{Body\\ {pid}}}$\n$M={node.total_mass:.1f}$\n$({node.com_x:.2f},{node.com_y:.2f})$"
        facecolor, edgecolor, ls, text_color = '#eef6fc', 'black', '-', 'black'
    else:
        # Internal node (aggregates multiple particles)
        label = f"$M={node.total_mass:.1f}$\n$({node.com_x:.2f},{node.com_y:.2f})$"
        facecolor, edgecolor, ls, text_color = 'white', 'black', '-', 'black'

    rect = patches.FancyBboxPatch(
        (node.plot_x - BOX_W / 2, node.plot_y - BOX_H / 2),
        BOX_W, BOX_H,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=facecolor, edgecolor=edgecolor, linestyle=ls, linewidth=0.9, zorder=3
    )
    ax2.add_patch(rect)

    # Auto-scale font slightly based on total leaf count so it never overflows BOX_W
    font_sz = min(7.0, 115.0 / max(total_leaves, 1))
    ax2.text(node.plot_x, node.plot_y, label, ha='center', va='center',
             fontsize=font_sz, color=text_color, linespacing=1.1, zorder=4)

    if node.children:
        quad_labels = ['NW', 'NE', 'SW', 'SE']
        for i, child in enumerate(node.children):
            # Connect bottom of parent box to top of child box
            x0, y0 = node.plot_x, node.plot_y - BOX_H / 2
            x1, y1 = child.plot_x, child.plot_y + BOX_H / 2
            ax2.plot([x0, x1], [y0, y1], color='black', lw=0.8, zorder=1)
            
            # Place quadrant label (NW, NE, SW, SE) along the connecting line
            mid_x = 0.38 * x0 + 0.62 * x1
            mid_y = 0.38 * y0 + 0.62 * y1
            ax2.text(mid_x, mid_y, quad_labels[i], fontsize=font_sz * 0.85,
                     ha='center', va='center',
                     bbox=dict(boxstyle='square,pad=0.04', facecolor='white', edgecolor='none'), zorder=2)
            
            draw_tree(child)

draw_tree(root)
fig2.savefig('barnes_hut_tree.pdf', bbox_inches='tight')

# ==========================================
# FIGURE 3: Spatial Subdivision (100 Bodies, No Tree)
# ==========================================
rng = np.random.default_rng(42)

# Generate 100 bodies across two Gaussian clusters + a sparse background field
# to clearly demonstrate adaptive mesh refinement in dense vs. sparse regions.
cluster_1 = rng.normal(loc=[0.32, 0.35], scale=0.10, size=(55, 2))
cluster_2 = rng.normal(loc=[0.74, 0.72], scale=0.07, size=(25, 2))
background = rng.uniform(low=0.03, high=0.97, size=(20, 2))

coords_100 = np.vstack([cluster_1, cluster_2, background])
coords_100 = np.clip(coords_100, 0.02, 0.98)
masses_100 = rng.uniform(0.5, 1.5, size=100)

particles_100 = [Particle(x, y, m) for (x, y), m in zip(coords_100, masses_100)]

root_100 = QuadNode(0.0, 0.0, 1.0)
for p in particles_100:
    root_100.insert(p)
root_100.subdivide_and_compute()

fig3, ax3 = plt.subplots(figsize=(5.5, 5.5))
ax3.set_xlim(0, 1)
ax3.set_ylim(0, 1)
ax3.set_aspect('equal')
ax3.set_xlabel('$x$', fontsize=14)
ax3.set_ylabel('$y$', fontsize=14)

plot_boundary(root_100, ax3, lw=0.75, show_com=True, com_size=4.5)
ax3.scatter([p.x for p in particles_100], [p.y for p in particles_100],
            s=[p.mass * 22 for p in particles_100], c='C0', edgecolors='black',
            linewidths=0.6, zorder=5)

fig3.savefig('barnes_hut_subdivision_100.pdf', bbox_inches='tight')

plt.show()
print(f"Done! 9-body tree has {total_leaves} leaf boxes across {max_tree_depth[0]} levels.")
print("Saved: barnes_hut_subdivision.pdf, barnes_hut_tree.pdf, and barnes_hut_subdivision_100.pdf")