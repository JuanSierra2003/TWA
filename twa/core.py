"""Generic midpoint (Stratonovich) integrator for the dissipative TWA, with hand-written fields.

Every system is written as a Stratonovich SDE for its classical state y:

    dy = f(y, params) dt + g(y, dW, params)

  * y can be one array (a single spin: shape (3,)) or a pytree of arrays, e.g.
    {"s": (N, 3), "a": (M, 2)} for N spins and M bosonic modes stored as alpha = x + i p.
  * f(y, params) returns the drift dy/dt, with the same structure as y.
  * g(y, dW, params) returns the noise part of the increment, same structure as y, linear in dW.
  * dW are standard Wiener increments drawn by the integrator: independent N(0, dt) numbers
    with shape `noise_shape` per trajectory. ALL rates and correlations (sqrt(gamma), the
    noise factor of a Gamma matrix, ...) go inside g; the integrator knows no physics.
  * params is a pytree (e.g. a dict) of the physical constants, passed as a normal argument:
    changing their values does not recompile.

f, g and the observables are passed as static arguments to jitted functions, so they are
compiled together with the integrator and need no @jit of their own. They must be pure and
traceable: jnp operations, no NumPy, no Python `if` on array values. Define them once (with
`def`, at top level): jit caches by function object, so a new function means a recompile.
"""
from functools import partial
from typing import Callable, NamedTuple

import jax
from jax import jit, lax, random, vmap
from jax import numpy as jnp
from jax.tree_util import tree_leaves, tree_map


class SDE(NamedTuple):
    """A system's stochastic equation of motion. Hashable, so it can be a static jit argument."""
    f: Callable           # f(y, params) -> dy/dt
    g: Callable           # g(y, dW, params) -> noise increment (linear in dW)
    noise_shape: tuple    # shape of dW for ONE trajectory, e.g. (2,) for one complex noise


def midpoint_step(sde, y, dW, dt, params, n_iter=5):
    """One implicit-midpoint step y -> y_next for ONE trajectory.

        y_next = y + f(y_mid) dt + g(y_mid, dW),   y_mid = (y + y_next) / 2

    Solved by fixed-point iteration from the guess y_next = y (n_iter passes; one pass is the
    explicit Euler/Ito step). Evaluating f and g at the midpoint selects the Stratonovich
    interpretation; for spins written as (field) x s, the converged step conserves |s| exactly.
    dW is fixed during the passes. Called inside the jitted `trajectory` and `ensemble`.
    """
    def body(y_next, _):
        y_mid = tree_map(lambda a, b: 0.5 * (a + b), y, y_next)
        drift = sde.f(y_mid, params)
        noise = sde.g(y_mid, dW, params)
        y_next = tree_map(lambda a, fa, ga: a + fa * dt + ga, y, drift, noise)
        return y_next, None
    y_next, _ = lax.scan(body, y, None, length=n_iter)
    return y_next


@partial(jit, static_argnames=("sde", "n_iter"))
def trajectory(sde, params, y0, time, key, n_iter=5):
    """Integrate ONE trajectory from y0 on the uniform grid `time`.

    Returns the states at every point of `time` (y0 included), with a leading time axis on
    every leaf: an array of shape (time.size, 3) for a single spin.
    """
    dt = jnp.diff(time).mean()

    def one_step(carry, _):
        y, key = carry
        key, sub = random.split(key)                     # fresh noise every step
        dW = random.normal(sub, sde.noise_shape) * jnp.sqrt(dt)
        y = midpoint_step(sde, y, dW, dt, params, n_iter)
        return (y, key), y

    _, ys = lax.scan(one_step, (y0, key), None, length=time.size - 1)
    return tree_map(lambda a0, a: jnp.concatenate([a0[None], a]), y0, ys)


@partial(jit, static_argnames=("sde", "obs", "n_iter"))
def ensemble(sde, params, y0, time, key, obs, n_iter=5):
    """Trajectory averages of observables.

    y0: initial states with a leading trajectory axis on every leaf, e.g. (n_traj, 3).
    obs(y, params): Weyl symbols of the operators for ONE trajectory's state -> (n_obs,).

    The time loop (lax.scan) carries the whole batch of states; the trajectory loop is a vmap
    inside each step, and only the averages are kept, so memory does not grow with the number
    of steps. Returns mean, err of shape (time.size, n_obs), err = std / sqrt(n_traj).
    """
    dt = jnp.diff(time).mean()
    n_traj = tree_leaves(y0)[0].shape[0]

    def one_traj_step(y, dW):                            # sde, dt, params shared by all
        return midpoint_step(sde, y, dW, dt, params, n_iter)
    batched_step = vmap(one_traj_step)
    batched_obs = vmap(lambda y: obs(y, params))

    def moments(y):
        o = batched_obs(y)                               # (n_traj, n_obs)
        return o.mean(0), (o**2).mean(0)

    def one_step(carry, _):
        y, key = carry
        key, sub = random.split(key)                     # fresh noise every step
        dW = random.normal(sub, (n_traj,) + sde.noise_shape) * jnp.sqrt(dt)
        y = batched_step(y, dW)
        return (y, key), moments(y)

    m0 = moments(y0)
    _, (m1, m2) = lax.scan(one_step, (y0, key), None, length=time.size - 1)
    mean = jnp.concatenate([m0[0][None], m1])
    mean2 = jnp.concatenate([m0[1][None], m2])
    err = jnp.sqrt(jnp.maximum(mean2 - mean**2, 0.0) / n_traj)
    return mean, err


def noise_factor(Gamma):
    """Matrix L with L @ L.T = Gamma, for a real symmetric positive-semidefinite Gamma.

    Works when Gamma is singular (e.g. rank-1 collective decay), where Cholesky fails.
    Correlated noise across jump channels i: (L @ z)_i with z independent standard normals.
    """
    w, U = jnp.linalg.eigh(Gamma)
    return U * jnp.sqrt(jnp.maximum(w, 0.0))      # tiny negative round-off eigenvalues -> 0
