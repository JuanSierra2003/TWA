"""Implicit-midpoint (Stratonovich) integrator for the dissipative TWA of spin-1/2.

Equation of motion of one classical spin (paper Eqs. 12, 19-21):
    ds/dt = 2 grad(H_eff) x s
Split the effective field 2 grad(H_eff) into a deterministic part and a noise part:
    ds = h_1(s) x s dt + h_2(dW) x s
    h_1(s)  = v + A s      v: coherent field (drive),  A s: dissipative drift field
    h_2(dW) = dW @ B       dW: the 2 noise increments (xi^x, xi^y integrated over dt), B: 2x3

Example, driven spin with decay (H = Omega sigma^x, L = sigma^-, rate gamma):
    v = (2 Omega, 0, 0)
    A = gamma/2 [[0,-1,0],[1,0,0],[0,0,0]]  ->  A s = (gamma/2) z_hat x s
    B = [[0,1,0],[-1,0,0]]                    ->  dW @ B = (-dW_y, dW_x, 0)
The torque of the drift field gives ds_z/dt = -(gamma/2)(s_x^2 + s_y^2) <= 0: decay to |down>.

Because every update is (field) x s, the length |s| is conserved exactly once the
midpoint iteration has converged, whatever v, A and B are. So |s| conservation tests the
integrator, not the physics: compare ensemble averages with exact results for that.
"""
from jax import numpy as jnp
from jax import random
from jax import jit
from jax import lax
from jax import vmap
from functools import partial


#Let us say \cdot(s) = 2\nabla H \times s
#Then s' = s + h_1(s) \times s dt + h_2(s, dW) \times s

# h_1(s) = v_{3x1} + A_{3x3} s_{3x1}, h_2(dW) = dW_{1x2} B_{2x3}

# `iter` sets the length of lax.scan, so it must be a Python int known at compile time:
# static_argnames makes jit recompile for each value instead of tracing it.
@partial(jit, static_argnames="iter")
def step(v: jnp.ndarray,
         A: jnp.ndarray,
         B: jnp.ndarray,
         x: jnp.ndarray,
         dW: jnp.ndarray,
         dt: float,
         iter: int = 5):
    """One Stratonovich step x -> x_next for ONE spin, x of shape (3,).

    Implicit midpoint rule:  x_next = x + h(x_mid) x x_mid,  x_mid = (x + x_next)/2.
    x_next appears on both sides, so it is found by fixed-point iteration: start from the
    guess x_next = x and substitute back `iter` times.
      * iter = 1 is the explicit Euler step (Ito, |s| grows); each extra pass shrinks the
        error by a factor ~ |h dt + dW B| ~ |dW|, so a few passes converge.
      * Converged: |x_next|^2 - |x|^2 = (x_next - x).(x_next + x) = 2 (h x x_mid).x_mid = 0.
      * Evaluating the field at the midpoint is what selects the Stratonovich interpretation.
    dW is drawn once per step by the caller; every pass reuses the same dW.
    """
    def aux_f(x_next, _):
        # midpoint between the old state x and the current guess for x_next
        x_mid = 0.5*(x+x_next)
        # deterministic torque (v + A x_mid) x x_mid, proportional to dt,
        # plus noise torque (dW B) x x_mid, proportional to dW ~ sqrt(dt)
        x_next = x + jnp.linalg.cross(v + A @ x_mid, x_mid) * dt + jnp.linalg.cross(dW @ B, x_mid)
        return x_next, None
    # carry = current guess for x_next, refined `iter` times; nothing is stacked (None)
    x_, _ = lax.scan(aux_f, x, None, iter)
    return x_

def mid_point(v: jnp.ndarray,
              A: jnp.ndarray,
              B: jnp.ndarray,
              x0: jnp.ndarray,
              time: jnp.ndarray,
              gamma: float,
              seed: int = 0000,
              iter: int = 5):
    """Integrate ONE trajectory from x0 on the uniform grid `time`.

    Each noise component has <xi(t) xi(t')> = gamma delta(t - t'), so its integral over one
    step, dW = int xi dt, is Gaussian with variance gamma*dt: dW = N(0,1) * sqrt(gamma*dt).
    All increments are generated up front, shape (n_steps, 2): fine for one trajectory, but
    for many trajectories use `ensemble`, which draws them step by step.
    Returns evol of shape (time.size - 1, 3): the states at time[1:] (x0 is not included).
    """
    # uniform grid assumed: the mean spacing is the step
    dt = jnp.diff(time).mean()
    key = random.key(seed)
    dW = random.normal(key, shape=(time.size-1, 2)) * jnp.sqrt(dt * gamma)
    # scan over the rows of dW: carry = current state, output = state after the step
    def aux_f(carry, x):
        x_next = step(v, A, B, carry, x, dt, iter)
        return x_next, x_next
    carry, evol = lax.scan(aux_f, x0, dW)

    return evol


# ---------------------------------------------------------------------------------------
# Ensemble of trajectories
# ---------------------------------------------------------------------------------------

def sample_discrete(key, n_traj, sz=1.0):
    """Discrete Wigner sampling of a spin-1/2 polarized along z (paper Eq. 17).

    s^x and s^y are independent fair coins +-1, s^z = sz (+1 for |up>, -1 for |down>).
    Every sample has |s|^2 = 3, the value of sigma_x^2 + sigma_y^2 + sigma_z^2.
    Returns an array of shape (n_traj, 3).
    """
    sxy = 2.0 * random.bernoulli(key, 0.5, (n_traj, 2)) - 1.0    # True/False -> +1/-1
    sz_col = jnp.full((n_traj, 1), sz)
    return jnp.concatenate([sxy, sz_col], axis=1)


@partial(jit, static_argnames=("obs", "iter"))
def ensemble(v, A, B, s0, time, gamma, key, obs, iter=5):
    """Trajectory averages of observables, for initial states s0 of shape (n_traj, 3).

    Loop order: the time loop (lax.scan) carries the whole batch of states, shape
    (n_traj, 3); the trajectory loop is a vmap inside each time step. Only the averages of
    the observables are kept at each step, so memory does not grow with the number of steps.
    Fresh noise is drawn at every step from a key carried by the scan.

    obs: function of ONE trajectory's state, shape (3,) -> (n_obs,), returning the Weyl
         symbols of the operators, e.g. s[2] for sigma^z. Define it once with `def` and
         reuse it: jit compiles once per function object, so a new lambda recompiles.
    Returns mean, err of shape (time.size, n_obs): the average at every point of `time`
    (t = time[0] included) and its statistical error std / sqrt(n_traj).
    """
    dt = jnp.diff(time).mean()
    n_traj = s0.shape[0]
    # step() acts on one trajectory: map it over axis 0 of x and dW, share v, A, B, dt
    batched_step = vmap(partial(step, iter=iter), in_axes=(None, None, None, 0, 0, None))
    batched_obs = vmap(obs)

    def moments(s):
        o = batched_obs(s)                        # (n_traj, n_obs)
        return o.mean(0), (o**2).mean(0)

    def one_step(carry, _):
        s, key = carry
        key, sub = random.split(key)              # new subkey every step -> independent noise
        dW = random.normal(sub, (n_traj, 2)) * jnp.sqrt(gamma * dt)
        s = batched_step(v, A, B, s, dW, dt)
        return (s, key), moments(s)

    m0 = moments(s0)
    _, (m1, m2) = lax.scan(one_step, (s0, key), None, length=time.size - 1)
    mean = jnp.concatenate([m0[0][None], m1])
    mean2 = jnp.concatenate([m0[1][None], m2])
    err = jnp.sqrt(jnp.maximum(mean2 - mean**2, 0.0) / n_traj)
    return mean, err
