"""Initial-state samplers: reusable building blocks.

Each system builds its own sample(key, n_traj, ...) by splitting the key and combining these,
e.g. Tavis-Cummings: spins all up + cavity in vacuum.
"""
from jax import numpy as jnp
from jax import random


def discrete_spins(key, n_traj, sz):
    """Discrete Wigner sampling (paper Eq. 17) of spin-1/2 polarized along +z or -z.

    sz: +1 (up) or -1 (down); a scalar for one spin, or an array with one entry per spin
        (e.g. jnp.ones(N), or central spin down + satellites up).
    s^x, s^y are independent fair coins +-1 and s^z = sz, so every sample has |s|^2 = 3.
    Returns shape (n_traj,) + shape(sz) + (3,): (n_traj, 3) for a scalar sz.
    """
    sz = jnp.asarray(sz, dtype=float)
    sxy = 2.0 * random.bernoulli(key, 0.5, (n_traj,) + sz.shape + (2,)) - 1.0   # True/False -> +1/-1
    szb = jnp.broadcast_to(sz, (n_traj,) + sz.shape)[..., None]
    return jnp.concatenate([sxy, szb], axis=-1)


def coherent(key, n_traj, alpha0=0.0):
    """Wigner sampling of coherent state(s) |alpha0>; alpha0 = 0 is the vacuum.

    Stored as real pairs (x, p) with alpha = x + i p. The Wigner function is
    W(alpha) ~ exp(-2 |alpha - alpha0|^2), so x and p are Gaussian with means Re/Im alpha0 and
    variance 1/4 each: <|alpha|^2> = |alpha0|^2 + 1/2, consistent with a^dag a -> |alpha|^2 - 1/2.
    alpha0: scalar for one mode or an array for several.
    Returns shape (n_traj,) + shape(alpha0) + (2,).
    """
    a0 = jnp.asarray(alpha0, dtype=complex)
    mean = jnp.stack([a0.real, a0.imag], axis=-1)
    z = random.normal(key, (n_traj,) + a0.shape + (2,))
    return mean + 0.5 * z
