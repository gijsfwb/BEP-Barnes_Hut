import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'


class Particle:
    def __init__(self, x, y, mass, pid=None):
        self.x = x
        self.y = y
        self.mass = mass
        self.pid = pid


class QuadNode:
    def __init__(self, x_min, y_min, size, depth=0):
        self.x_min = x_min
        self.y_min = y_min
        self.size = size
        self.depth = depth
        self.particles = []
        self.children = []
        self.total_mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0

    def insert(self, p):
        if not (self.x_min <= p.x < self.x_min + self.size and
                self.y_min <= p.y < self.y_min + self.size):
            return False
        self.particles.append(p)
        return True

    def subdivide_and_compute(self):
        n_particles = len(self.particles)
        if n_particles == 0:
            self.total_mass = 0.0
            return
        self.total_mass = sum(p.mass for p in self.particles)
        self.com_x = sum(p.x * p.mass for p in self.particles) / self.total_mass
        self.com_y = sum(p.y * p.mass for p in self.particles) / self.total_mass
        if n_particles == 1:
            return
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


def plot_boundary(node, ax, lw=1.1, show_com=True, com_size=7, com_lw=1.2):
    rect = patches.Rectangle(
        (node.x_min, node.y_min), node.size, node.size,
        linewidth=lw, edgecolor='purple', facecolor='none', alpha=0.85, zorder=2
    )
    ax.add_patch(rect)
    if show_com and len(node.particles) > 1:
        ax.plot(node.com_x, node.com_y, '+', color='crimson',
                markersize=com_size, markeredgewidth=com_lw, zorder=4)
    for child in node.children:
        plot_boundary(child, ax, lw=lw, show_com=show_com, com_size=com_size, com_lw=com_lw)


def compute_visible_angle(px, py, node):
    corners = [
        (node.x_min, node.y_min),
        (node.x_min + node.size, node.y_min),
        (node.x_min + node.size, node.y_min + node.size),
        (node.x_min, node.y_min + node.size),
    ]
    ref_rad = np.arctan2(node.com_y - py, node.com_x - px)
    rel_angles = []
    for cx, cy in corners:
        ang = np.arctan2(cy - py, cx - px)
        diff = np.arctan2(np.sin(ang - ref_rad), np.cos(ang - ref_rad))
        rel_angles.append((diff, cx, cy))
    min_entry = min(rel_angles, key=lambda item: item[0])
    max_entry = max(rel_angles, key=lambda item: item[0])
    t1_deg = np.degrees(ref_rad + min_entry[0])
    t2_deg = np.degrees(ref_rad + max_entry[0])
    return t1_deg, t2_deg, (min_entry[1], min_entry[2]), (max_entry[1], max_entry[2])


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

particles = [Particle(x, y, m, i + 1) for i, (x, y, m) in enumerate(coords_and_masses_random)]
root = QuadNode(0.0, 0.0, 1.0)
for p in particles:
    root.insert(p)
root.subdivide_and_compute()

target_body = particles[3]      # Body 4 at (0.75, 0.78)
target_cell = root.children[2]  # SW quadrant [0, 0.5] x [0, 0.5]
t1_deg, t2_deg, c_min, c_max = compute_visible_angle(target_body.x, target_body.y, target_cell)

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal')
ax.set_xlabel('$x$', fontsize=14)
ax.set_ylabel('$y$', fontsize=14)

plot_boundary(root, ax, lw=1.1, show_com=True, com_size=7, com_lw=1.2)

cell_highlight = patches.Rectangle(
    (target_cell.x_min, target_cell.y_min), target_cell.size, target_cell.size,
    linewidth=1.8, edgecolor='#d97706', facecolor='#fef3c7', alpha=0.55, zorder=1
)
ax.add_patch(cell_highlight)

ax.scatter([target_body.x], [target_body.y], s=260, facecolors='none',
           edgecolors='#d97706', linewidths=1.8, zorder=6)

ax.scatter([p.x for p in particles], [p.y for p in particles],
           s=[p.mass * 85 for p in particles], c='C0',
           edgecolors='black', linewidths=1.0, zorder=5)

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
        zorder=7
    )

cone_wedge = patches.Wedge(
    (target_body.x, target_body.y), r=1.15, theta1=t1_deg, theta2=t2_deg,
    facecolor='#f59e0b', edgecolor='none', alpha=0.14, zorder=1
)
cone_wedge.set_clip_path(ax.patch)
ax.add_patch(cone_wedge)

for cx, cy in (c_min, c_max):
    ax.plot([target_body.x, cx], [target_body.y, cy],
            linestyle=':', linewidth=1.3, color='#b45309', zorder=3)

arc_radius = 0.19
angle_arc = patches.Arc(
    (target_body.x, target_body.y), width=2 * arc_radius, height=2 * arc_radius,
    angle=0.0, theta1=t1_deg, theta2=t2_deg,
    linewidth=1.5, color='#b45309', zorder=6
)
ax.add_patch(angle_arc)

mid_angle_rad = np.radians(0.5 * (t1_deg + t2_deg))
ax.text(
    target_body.x + (arc_radius + 0.055) * np.cos(mid_angle_rad),
    target_body.y + (arc_radius + 0.055) * np.sin(mid_angle_rad),
    r'$\alpha$', fontsize=13, color='#92400e', ha='center', va='center', zorder=7
)

ax.plot([target_body.x, target_cell.com_x], [target_body.y, target_cell.com_y],
        linestyle='--', linewidth=1.4, color='crimson', zorder=4)
ax.plot([target_cell.com_x], [target_cell.com_y], '+', color='crimson',
        markersize=9, markeredgewidth=1.8, zorder=6)

mid_dx = 0.52 * target_body.x + 0.48 * target_cell.com_x
mid_dy = 0.52 * target_body.y + 0.48 * target_cell.com_y
ax.text(
    mid_dx - 0.045, mid_dy + 0.045,
    r'$d$', fontsize=12, color='crimson',
    ha='center', va='center',
    bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none', alpha=0.8),
    zorder=7
)

ax.annotate(
    '', xy=(0.0, 0.518), xytext=(0.5, 0.518),
    arrowprops=dict(arrowstyle='<->', color='#92400e', lw=1.2, shrinkA=0, shrinkB=0),
    zorder=6
)
ax.text(
    0.25, 0.533, r'$s$', fontsize=12, color='#92400e',
    ha='center', va='bottom',
    bbox=dict(boxstyle='round,pad=0.08', facecolor='white', edgecolor='none', alpha=0.8),
    zorder=7
)

plt.savefig('barnes_hut_visible_angle.pdf', bbox_inches='tight')
plt.show()