import numpy as np


import matplotlib.pyplot as plt
import matplotlib.animation as animation

NUM_BODIES = 3000
G = 1.0
SOFTENING = 0.1
DT = 0.01
STEPS = 5000
BLACK_HOLE_MASS = 5000.0


np.random.seed(42)
pos = np.zeros((NUM_BODIES, 2))
vel = np.zeros((NUM_BODIES, 2))
mass = np.zeros((NUM_BODIES, 1))

pos[0] = [50.0, 50.0]
vel[0] = [0.0, 0.0]
mass[0, 0] = BLACK_HOLE_MASS

angles = np.random.uniform(0, 2 * np.pi, NUM_BODIES - 1)
dists = np.random.uniform(10, 45, NUM_BODIES - 1)

pos[1:, 0] = 50.0 + np.cos(angles) * dists
pos[1:, 1] = 50.0 + np.sin(angles) * dists
mass[1:, 0] = np.random.uniform(0.1, 2.0, NUM_BODIES - 1)

v_mag = np.sqrt(G * BLACK_HOLE_MASS / dists)
vel[1:, 0] = -np.sin(angles) * v_mag
vel[1:, 1] = np.cos(angles) * v_mag

fig, ax = plt.subplots(figsize=(8, 8))
fig.patch.set_facecolor('black')
ax.set_facecolor('black')

sizes = np.where(mass.flatten() < 1000, 3, 150)
colors = np.where(mass.flatten() < 1000, 'white', 'orange')
scatter = ax.scatter([], [], s=[], c=[], alpha=0.8)

info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, color='cyan', 
                    fontsize=10, verticalalignment='top', fontfamily='monospace')

def calculate_physics(pos, vel, mass):
    momentum = np.sum(mass * vel, axis=0)
    p_mag = np.linalg.norm(momentum)
    ke = 0.5 * np.sum(mass * np.sum(vel**2, axis=1, keepdims=True))
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    r2 = np.sum(diff**2, axis=-1) + SOFTENING**2
    r = np.sqrt(r2)
    U_matrix = -G * np.dot(mass, mass.T) / r
    np.fill_diagonal(U_matrix, 0)
    pe = 0.5 * np.sum(U_matrix)
    return p_mag, ke, pe

def get_accelerations(pos, mass):
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    r2 = np.sum(diff**2, axis=-1) + SOFTENING**2
    r = np.sqrt(r2)
    f_mag = G * mass.T / (r2 * r)
    np.fill_diagonal(f_mag, 0)
    return np.sum(-diff * f_mag[..., np.newaxis], axis=1)

acc = get_accelerations(pos, mass)

def animate(frame):
    global pos, vel, acc
    
    for _ in range(5):
        pos += vel * DT + 0.5 * acc * (DT**2)
        new_acc = get_accelerations(pos, mass)
        vel += 0.5 * (acc + new_acc) * DT
        acc = new_acc
    
    p_mag, ke, pe = calculate_physics(pos, vel, mass)
    total_energy = ke + pe
    
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_title(f"Velocity Verlet N-Body (Frame {frame})", color="white")
    
    scatter.set_offsets(pos)
    scatter.set_sizes(sizes)
    scatter.set_color(colors)
    
    info_text.set_text(
        f"Frame     : {frame}\n"
        f"Momentum  : {p_mag:.4e}\n"
        f"Kinetic E : {ke:.4e}\n"
        f"Potential : {pe:.4e}\n"
        f"Total E   : {total_energy:.4e}"
    )
    return scatter, info_text

ani = animation.FuncAnimation(fig, animate, frames=STEPS, interval=20, repeat=False)
plt.show()