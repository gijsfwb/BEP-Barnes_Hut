import matplotlib.pyplot as plt
import matplotlib.animation as animation
import math
import random

G = 1.0
SOFTENING = 0.1

class Body:
    def __init__(self, x, y, mass, vx=0.0, vy=0.0):
        self.x = x
        self.y = y
        self.mass = mass
        self.vx = vx
        self.vy = vy
        self.fx = 0.0
        self.fy = 0.0
        self.pe = 0.0  # Gravitational potential energy of this body

    def reset_force(self):
        self.fx = 0.0
        self.fy = 0.0
        self.pe = 0.0

    def update(self, dt):
        """Semi-implicit Euler integration (updates velocity first, then position)."""
        ax = self.fx / self.mass
        ay = self.fy / self.mass
        self.vx += ax * dt
        self.vy += ay * dt
        self.x += self.vx * dt
        self.y += self.vy * dt


class QuadNode:
    def __init__(self, x, y, size):
        self.x = x
        self.y = y
        self.size = size
        self.mass = 0.0
        self.cm_x = 0.0
        self.cm_y = 0.0
        self.body = None
        self.children = []

    def is_leaf(self):
        return len(self.children) == 0

    def insert(self, body):
        if self.body is None and self.is_leaf():
            self.body = body
            self.mass = body.mass
            self.cm_x = body.x
            self.cm_y = body.y
            return

        new_mass = self.mass + body.mass
        self.cm_x = (self.cm_x * self.mass + body.x * body.mass) / new_mass
        self.cm_y = (self.cm_y * self.mass + body.y * body.mass) / new_mass
        self.mass = new_mass

        if self.is_leaf():
            if self.size < 1e-4:
                return 
            
            self._subdivide()
            old_body = self.body
            self.body = None
            self._insert_into_child(old_body)

        self._insert_into_child(body)

    def _subdivide(self):
        q_size = self.size / 2.0
        offset = q_size / 2.0
        self.children = [
            QuadNode(self.x - offset, self.y + offset, q_size),
            QuadNode(self.x + offset, self.y + offset, q_size),
            QuadNode(self.x - offset, self.y - offset, q_size),
            QuadNode(self.x + offset, self.y - offset, q_size)
        ]

    def _insert_into_child(self, body):
        if body.x < self.x:
            if body.y > self.y:
                self.children[0].insert(body)
            else:
                self.children[2].insert(body)
        else:
            if body.y > self.y:
                self.children[1].insert(body)
            else:
                self.children[3].insert(body)


def calculate_force(node, body, theta=0.5):
    """Recursively calculates both force and potential energy via the QuadTree."""
    if node.mass == 0:
        return

    dx = node.cm_x - body.x
    dy = node.cm_y - body.y
    dist_sq = dx**2 + dy**2 + SOFTENING**2
    dist = math.sqrt(dist_sq)

    if node.is_leaf():
        if node.body is not body:
            f = (G * body.mass * node.mass) / dist_sq
            body.fx += f * (dx / dist)
            body.fy += f * (dy / dist)
            body.pe += -G * body.mass * node.mass / dist
    else:
        if (node.size / dist) < theta:
            f = (G * body.mass * node.mass) / dist_sq
            body.fx += f * (dx / dist)
            body.fy += f * (dy / dist)
            body.pe += -G * body.mass * node.mass / dist
        else:
            for child in node.children:
                calculate_force(child, body, theta)


def calculate_physics(bodies):
    """Calculates total momentum magnitude, kinetic energy, and potential energy."""
    px = sum(b.mass * b.vx for b in bodies)
    py = sum(b.mass * b.vy for b in bodies)
    p_mag = math.sqrt(px**2 + py**2)

    ke = sum(0.5 * b.mass * (b.vx**2 + b.vy**2) for b in bodies)
    # Divide by 2 because each pair interaction is counted twice across all bodies
    pe = 0.5 * sum(b.pe for b in bodies)

    return p_mag, ke, pe


if __name__ == "__main__":
    NUM_BODIES = 3000
    THETA = 0.5
    DT = 0.01
    STEPS = 1000
    BLACK_HOLE_MASS = 5000.0

    random.seed(42)
    bodies = []
    
    # 1. Central Black Hole
    bodies.append(Body(50.0, 50.0, BLACK_HOLE_MASS, 0.0, 0.0))

    # 2. Orbiting Stars
    for _ in range(NUM_BODIES - 1):
        angle = random.uniform(0, 2 * math.pi)
        dist = random.uniform(10, 45)
        
        x = 50.0 + math.cos(angle) * dist
        y = 50.0 + math.sin(angle) * dist
        mass = random.uniform(0.1, 2.0)

        v_mag = math.sqrt(G * BLACK_HOLE_MASS / dist)
        vx = -math.sin(angle) * v_mag
        vy = math.cos(angle) * v_mag

        bodies.append(Body(x, y, mass, vx, vy))

    # Balance the Black Hole's initial velocity so net system momentum starts at 0.0
    total_px = sum(b.mass * b.vx for b in bodies[1:])
    total_py = sum(b.mass * b.vy for b in bodies[1:])
    bodies[0].vx = -total_px / BLACK_HOLE_MASS
    bodies[0].vy = -total_py / BLACK_HOLE_MASS

    # Setup plot
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    sizes = [3 if b.mass < 1000 else 150 for b in bodies]
    colors = ['white' if b.mass < 1000 else 'orange' for b in bodies]
    scatter = ax.scatter([b.x for b in bodies], [b.y for b in bodies], 
                         s=sizes, c=colors, alpha=0.8)

    info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, color='cyan', 
                        fontsize=10, verticalalignment='top', fontfamily='monospace')

    def animate(frame):
        # 1. Build the dynamic QuadTree
        min_x = min(b.x for b in bodies)
        max_x = max(b.x for b in bodies)
        min_y = min(b.y for b in bodies)
        max_y = max(b.y for b in bodies)

        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0
        size = max(max_x - min_x, max_y - min_y) + 1.0

        root = QuadNode(cx, cy, size)
        for b in bodies:
            root.insert(b)

        # 2. Calculate forces and potential energy
        for b in bodies:
            b.reset_force()
            calculate_force(root, b, THETA)

        # 3. Update positions and velocities
        for b in bodies:
            b.update(DT)

        # 4. Compute conservation metrics
        p_mag, ke, pe = calculate_physics(bodies)
        total_energy = ke + pe

        # 5. Update visuals
        ax.set_title(f"Barnes-Hut N-Body (Step {frame})", color="white")
        scatter.set_offsets([[b.x, b.y] for b in bodies])
        
        info_text.set_text(
            f"Step      : {frame}\n"
            f"Momentum  : {p_mag:.4e}\n"
            f"Kinetic E : {ke:.4e}\n"
            f"Potential : {pe:.4e}\n"
            f"Total E   : {total_energy:.4e}"
        )
        return scatter, info_text

    ani = animation.FuncAnimation(fig, animate, frames=STEPS, interval=20, repeat=False)
    plt.show()