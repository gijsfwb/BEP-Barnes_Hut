"""Bounding-box utilities, symplectic time integrators, and conservation diagnostics."""

import numpy as np
from numba import njit


@njit
def compute_bounds(positions, margin=1.0):
    """Compute a square bounding box [min_x, min_x + size) x [min_y, min_y + size).

    Matches ``size = max(max_x - min_x, max_y - min_y) + margin`` used across
    the baseline and SFC Barnes-Hut scripts.
    """
    n = len(positions)
    min_x = positions[0, 0]
    max_x = min_x
    min_y = positions[0, 1]
    max_y = min_y

    for i in range(1, n):
        x = positions[i, 0]
        y = positions[i, 1]
        if x < min_x:
            min_x = x
        elif x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        elif y > max_y:
            max_y = y

    span_x = max_x - min_x
    span_y = max_y - min_y
    size = (span_x if span_x > span_y else span_y) + margin
    return min_x, min_y, size


@njit
def compute_padded_bounds(positions, pad=5.0):
    """Compute a symmetrically padded bounding box for temporal-coherence tree refitting."""
    n = len(positions)
    min_x = positions[0, 0]
    max_x = min_x
    min_y = positions[0, 1]
    max_y = min_y

    for i in range(1, n):
        x = positions[i, 0]
        y = positions[i, 1]
        if x < min_x:
            min_x = x
        elif x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        elif y > max_y:
            max_y = y

    min_x -= pad
    min_y -= pad
    max_x += pad
    max_y += pad
    span_x = max_x - min_x
    span_y = max_y - min_y
    size = span_x if span_x > span_y else span_y
    return min_x, min_y, size


@njit
def step_symplectic_euler(positions, velocities, accel, dt):
    """Advance velocities and positions in-place by one semi-implicit Euler step."""
    n = len(positions)
    for i in range(n):
        velocities[i, 0] += accel[i, 0] * dt
        velocities[i, 1] += accel[i, 1] * dt
        positions[i, 0] += velocities[i, 0] * dt
        positions[i, 1] += velocities[i, 1] * dt


@njit
def verlet_kick_drift(positions, velocities, accel, dt):
    """First half of Velocity Verlet: half-step kick followed by full-step drift."""
    half_dt = 0.5 * dt
    n = len(positions)
    for i in range(n):
        velocities[i, 0] += accel[i, 0] * half_dt
        velocities[i, 1] += accel[i, 1] * half_dt
        positions[i, 0] += velocities[i, 0] * dt
        positions[i, 1] += velocities[i, 1] * dt


@njit
def verlet_kick(velocities, accel, dt):
    """Second half of Velocity Verlet: half-step kick using updated accelerations."""
    half_dt = 0.5 * dt
    n = len(velocities)
    for i in range(n):
        velocities[i, 0] += accel[i, 0] * half_dt
        velocities[i, 1] += accel[i, 1] * half_dt


@njit
def compute_kinetic_energy(velocities, masses):
    """Compute total kinetic energy K = 0.5 * sum(m_i * ||v_i||^2)."""
    ke = 0.0
    for i in range(len(masses)):
        vx = velocities[i, 0]
        vy = velocities[i, 1]
        ke += 0.5 * masses[i] * (vx * vx + vy * vy)
    return ke


@njit
def compute_total_momentum(velocities, masses):
    """Compute net linear momentum vector (Px, Py)."""
    px = 0.0
    py = 0.0
    for i in range(len(masses)):
        m = masses[i]
        px += m * velocities[i, 0]
        py += m * velocities[i, 1]
    return px, py
