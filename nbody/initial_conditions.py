"""Initial condition generators for 2D gravitational N-body simulations."""

import numpy as np
from nbody.constants import BLACK_HOLE_MASS, DOMAIN_CENTER, G
from numba import njit


def generate_initial_state(
    num_bodies,
    seed=42,
    black_hole_mass=BLACK_HOLE_MASS,
    g_const=G,
):
    """Generate the central black hole at (50, 50) and orbiting stars with zero net momentum.

    Matches the exact initialization used across the thesis benchmark scripts.
    """
    np.random.seed(seed)
    positions = np.zeros((num_bodies, 2), dtype=np.float64)
    velocities = np.zeros((num_bodies, 2), dtype=np.float64)
    masses = np.zeros(num_bodies, dtype=np.float64)

    # 1. Central Black Hole
    positions[0] = [DOMAIN_CENTER, DOMAIN_CENTER]
    velocities[0] = [0.0, 0.0]
    masses[0] = black_hole_mass

    # 2. Orbiting Stars
    if num_bodies > 1:
        angles = np.random.uniform(0.0, 2.0 * np.pi, num_bodies - 1)
        dists = np.random.uniform(10.0, 45.0, num_bodies - 1)

        positions[1:, 0] = DOMAIN_CENTER + np.cos(angles) * dists
        positions[1:, 1] = DOMAIN_CENTER + np.sin(angles) * dists
        masses[1:] = np.random.uniform(0.1, 2.0, num_bodies - 1)

        v_mag = np.sqrt(g_const * black_hole_mass / dists)
        velocities[1:, 0] = -np.sin(angles) * v_mag
        velocities[1:, 1] = np.cos(angles) * v_mag

        # Zero net system momentum
        total_p = np.sum(masses[1:, np.newaxis] * velocities[1:], axis=0)
        velocities[0] = -total_p / black_hole_mass

    return positions, velocities, masses





"""Kuzmin disk, static logarithmic halo, and 20:1 galaxy merger ICs."""


def _kuzmin_kinematics(r, total_mass, scale_length, g_const, halo_v0, halo_rc):
    """Evaluate exact 2D Kuzmin + logarithmic halo kinematics at radii `r`.

    Returns (sigma, omega, kappa, v_c_sq, dln_kappa2_dlnr).
    """
    r2 = r * r
    a2 = scale_length * scale_length
    s2 = r2 + a2
    s = np.sqrt(s2)

    # Kuzmin surface density: Sigma(R) = a M / (2 pi (R^2 + a^2)^(3/2))
    sigma = (scale_length * total_mass) / (2.0 * np.pi * s2 * s)

    # Disk angular and epicyclic frequencies squared
    gm = g_const * total_mass
    omega2_d = gm / (s2 * s)
    kappa2_d = gm * (r2 + 4.0 * a2) / (s2 * s2 * s)
    r_dkappa2_dr_d = -gm * r2 * (3.0 * r2 + 18.0 * a2) / (s2 * s2 * s2 * s)

    # Optional static cored logarithmic halo: Phi_h(R) = 0.5 * v0^2 * ln(R^2 + Rc^2)
    if halo_v0 > 0.0:
        v0_sq = halo_v0 * halo_v0
        rc2 = halo_rc * halo_rc
        h2 = r2 + rc2
        omega2_h = v0_sq / h2
        kappa2_h = v0_sq * (2.0 * r2 + 4.0 * rc2) / (h2 * h2)
        r_dkappa2_dr_h = -v0_sq * r2 * (4.0 * r2 + 12.0 * rc2) / (h2 * h2 * h2)
    else:
        omega2_h = 0.0
        kappa2_h = 0.0
        r_dkappa2_dr_h = 0.0

    omega2 = omega2_d + omega2_h
    kappa2 = kappa2_d + kappa2_h
    v_c_sq = r2 * omega2
    dln_kappa2_dlnr = (r_dkappa2_dr_d + r_dkappa2_dr_h) / kappa2

    return sigma, np.sqrt(omega2), np.sqrt(kappa2), v_c_sq, dln_kappa2_dlnr


def generate_kuzmin_disk(
    num_bodies,
    seed=42,
    total_mass=2000.0,
    scale_length=5.0,
    r_max=45.0,
    center=(DOMAIN_CENTER, DOMAIN_CENTER),
    toomre_q=1.5,
    halo_v0=12.0,
    halo_rc=7.5,
    g_const=G,
    clockwise=False,
):
    """Generate an equilibrium 2D Kuzmin (Toomre n=1) stellar disk.

    Set `halo_v0=0.0` for a purely self-gravitating disk. When `halo_v0 > 0.0`,
    pair force evaluation with `get_log_halo_accel_and_pe` using matching
    (`center`, `halo_v0`, `halo_rc`).
    """
    rng = np.random.default_rng(seed)

    # 1. Inverse-CDF radial sampling truncated at r_max
    #    F(R) = 1 - a / sqrt(R^2 + a^2)
    a = float(scale_length)
    f_max = 1.0 - a / np.sqrt(r_max * r_max + a * a)
    u = rng.uniform(0.0, f_max, num_bodies)
    one_minus_u = 1.0 - u
    r = a * np.sqrt(1.0 / (one_minus_u * one_minus_u) - 1.0)
    angles = rng.uniform(0.0, 2.0 * np.pi, num_bodies)

    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    masses = np.full(num_bodies, total_mass / num_bodies, dtype=np.float64)
    positions = np.empty((num_bodies, 2), dtype=np.float64)
    positions[:, 0] = r * cos_a
    positions[:, 1] = r * sin_a

    # 2. Exact kinematics + Toomre-Q velocity dispersion + Jeans asymmetric drift
    sigma, omega, kappa, v_c_sq, dln_kappa2_dlnr = _kuzmin_kinematics(
        r, total_mass, a, g_const, halo_v0, halo_rc
    )

    if toomre_q > 0.0:
        sigma_r = (3.36 * g_const * sigma * toomre_q) / kappa
        sigma_phi = (kappa / (2.0 * omega)) * sigma_r

        # Exact logarithmic slope of f(R) = Sigma(R) * sigma_R(R)^2 ~ Sigma^3 / kappa^2
        dln_sigma_dlnr = -3.0 * (r * r) / (r * r + a * a)
        dln_f_dlnr = 3.0 * dln_sigma_dlnr - dln_kappa2_dlnr

        # Radial Jeans equation: v_c^2 - v_phi_mean^2 = sigma_R^2 * (sigma_phi^2/sigma_R^2 - 1 - dln f / dln R)
        drift = (sigma_r * sigma_r) * (
            (sigma_phi * sigma_phi) / np.maximum(sigma_r * sigma_r, 1e-30)
            - 1.0
            - dln_f_dlnr
        )
        v_phi_mean = np.sqrt(np.maximum(v_c_sq - drift, 0.0))

        v_r = rng.normal(0.0, sigma_r)
        v_phi = v_phi_mean + rng.normal(0.0, sigma_phi)
    else:
        v_r = np.zeros(num_bodies, dtype=np.float64)
        v_phi = np.sqrt(v_c_sq)

    if clockwise:
        v_phi = -v_phi

    velocities = np.empty((num_bodies, 2), dtype=np.float64)
    velocities[:, 0] = v_r * cos_a - v_phi * sin_a
    velocities[:, 1] = v_r * sin_a + v_phi * cos_a

    # 3. Remove finite-N CoM position and momentum drift, then shift to `center`
    positions -= np.mean(positions, axis=0)
    positions[:, 0] += center[0]
    positions[:, 1] += center[1]
    velocities -= np.mean(velocities, axis=0)

    return (
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(velocities, dtype=np.float64),
        np.ascontiguousarray(masses, dtype=np.float64),
    )


@njit
def get_log_halo_accel_and_pe(positions, masses, center_x, center_y, halo_v0, halo_rc):
    """External acceleration and potential energy from a static cored logarithmic halo.

    Potential: Phi_h(R) = 0.5 * v0^2 * ln(R^2 + Rc^2)
    Acceleration: a_h(r) = -v0^2 / (R^2 + Rc^2) * (r - r_center)
    """
    num_bodies = len(positions)
    accel = np.empty((num_bodies, 2), dtype=np.float64)
    v0_sq = halo_v0 * halo_v0
    rc_sq = halo_rc * halo_rc
    total_pe = 0.0

    for i in range(num_bodies):
        dx = positions[i, 0] - center_x
        dy = positions[i, 1] - center_y
        r2_plus_rc2 = dx * dx + dy * dy + rc_sq
        prefac = -v0_sq / r2_plus_rc2
        accel[i, 0] = prefac * dx
        accel[i, 1] = prefac * dy
        # External potential: NO factor of 1/2 across bodies
        total_pe += masses[i] * 0.5 * v0_sq * np.log(r2_plus_rc2)

    return accel, total_pe


def generate_kuzmin_merger_20to1(
    num_bodies=18000,
    seed=42,
    primary_mass=2000.0,
    primary_scale=5.0,
    impact_param=0.0,
    center=(DOMAIN_CENTER, DOMAIN_CENTER),
    toomre_q=1.5,
    g_const=G,
):
    """Generate a 2D 20:1 unequal-mass galaxy merger (Salmon & Warren 1994 Table II).

    Mass ratio 1 : 0.05, particle ratio 5 : 1, scale-length ratio 1 : 0.2,
    approaching along the diagonal x = y.
      - Pass `impact_param=0.0` for the exact head-on MAC stress test.
      - Pass `impact_param=1.5 * primary_scale` (e.g. 7.5) for a grazing tidal merger.
      - Pass `primary_mass=1.0, primary_scale=1.0, center=(0.0, 0.0)` to match
        Salmon & Warren's exact dimensionless units (M1=1, M2=0.05, a1=1, a2=0.2).
    """
    n_secondary = max(1, num_bodies // 6)
    n_primary = num_bodies - n_secondary

    m1 = float(primary_mass)
    m2 = 0.05 * m1
    a1 = float(primary_scale)
    a2 = 0.2 * a1

    # Self-gravitating disks (no static halo, since both galaxies move)
    # Truncate at 6*a so 6*a1 + 6*a2 = 7.2*a1 < 6.7*sqrt(2)*a1 = 9.48*a1 (clean gap)
    pos1, vel1, mass1 = generate_kuzmin_disk(
        n_primary,
        seed=seed,
        total_mass=m1,
        scale_length=a1,
        r_max=6.0 * a1,
        center=(0.0, 0.0),
        toomre_q=toomre_q,
        halo_v0=0.0,
        g_const=g_const,
    )
    pos2, vel2, mass2 = generate_kuzmin_disk(
        n_secondary,
        seed=seed + 1,
        total_mass=m2,
        scale_length=a2,
        r_max=6.0 * a2,
        center=(0.0, 0.0),
        toomre_q=toomre_q,
        halo_v0=0.0,
        g_const=g_const,
    )

    # Scale Salmon & Warren Table II relative position (6.7, 6.7) and velocity (-0.25, -0.25)
    v_scale = np.sqrt(g_const * m1 / a1)
    rel_pos = np.array([6.7 * a1, 6.7 * a1], dtype=np.float64)
    if impact_param != 0.0:
        # Offset perpendicular to the diagonal approach axis
        u_perp = np.array([1.0, -1.0], dtype=np.float64) / np.sqrt(2.0)
        rel_pos = rel_pos + impact_param * u_perp

    rel_vel = np.array([-0.25 * v_scale, -0.25 * v_scale], dtype=np.float64)

    # Place in the two-body CoM frame centered at `center`
    m_tot = m1 + m2
    c_vec = np.array(center, dtype=np.float64)
    pos1 += c_vec - (m2 / m_tot) * rel_pos
    pos2 += c_vec + (m1 / m_tot) * rel_pos
    vel1 += -(m2 / m_tot) * rel_vel
    vel2 += (m1 / m_tot) * rel_vel

    positions = np.vstack((pos1, pos2))
    velocities = np.vstack((vel1, vel2))
    masses = np.concatenate((mass1, mass2))

    # Exact floating-point momentum zeroing
    total_p = np.sum(masses[:, np.newaxis] * velocities, axis=0)
    velocities -= total_p / np.sum(masses)

    return (
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(velocities, dtype=np.float64),
        np.ascontiguousarray(masses, dtype=np.float64),
    )