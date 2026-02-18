"""Pure-functional JAX cart-pole environment.

Implements reset, step, and compute_fitness following Plank et al. (2024).
Semi-implicit Euler integration matching OpenAI Gym / existing implementations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ._types import CartPoleConfig, CartPoleState, Difficulty


def _compute_obs(state_4d: jnp.ndarray, config: CartPoleConfig) -> jnp.ndarray:
    """Extract observation from full state based on difficulty.

    Python-level branching on config.difficulty — fine since config is static.
    """
    if config.difficulty in (Difficulty.HARD, Difficulty.HARDEST):
        return state_4d[jnp.array([0, 2])]  # [x, theta]
    return state_4d


def reset(config: CartPoleConfig, key: jnp.ndarray) -> CartPoleState:
    """Reset environment to random initial state."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = jax.random.uniform(k1, (), minval=config.x_init_min, maxval=config.x_init_max)
    x_dot = jax.random.uniform(k2, (), minval=config.vel_init_min, maxval=config.vel_init_max)
    theta = jax.random.uniform(k3, (), minval=config.theta_init_min, maxval=config.theta_init_max)
    theta_dot = jax.random.uniform(k4, (), minval=config.vel_init_min, maxval=config.vel_init_max)

    state_4d = jnp.array([x, x_dot, theta, theta_dot])
    obs = _compute_obs(state_4d, config)

    return CartPoleState(
        state=state_4d,
        obs=obs,
        done=jnp.bool_(False),
        reward=jnp.float32(1.0),
        step_count=jnp.int32(0),
        do_nothing_count=jnp.int32(0),
    )


def step(config: CartPoleConfig, state: CartPoleState, action: jnp.ndarray) -> CartPoleState:
    """Single environment step with semi-implicit Euler integration.

    Force mapping:
        action 0 → -force_mag (left)
        action 1 → +force_mag (right)
        action 2 → 0 (do nothing, for 3-action modes)
    """
    x = state.state[0]
    x_dot = state.state[1]
    theta = state.state[2]
    theta_dot = state.state[3]

    # Force from action (jnp.where chain works for all modes)
    force = jnp.where(action == 0, -config.force_mag,
                      jnp.where(action == 1, config.force_mag, 0.0))

    # Physics
    costheta = jnp.cos(theta)
    sintheta = jnp.sin(theta)
    four_thirds = 4.0 / 3.0

    temp = (force + config.pole_mass * config.pole_length * theta_dot ** 2 * sintheta) / config.total_mass
    thetaacc = (config.gravity * sintheta - costheta * temp) / (
        config.pole_length * (four_thirds - config.pole_mass * costheta ** 2 / config.total_mass)
    )
    xacc = temp - config.pole_mass * config.pole_length * thetaacc * costheta / config.total_mass

    # Semi-implicit Euler: velocities first, then positions
    x_dot_new = x_dot + config.tau * xacc
    x_new = x + config.tau * x_dot_new
    theta_dot_new = theta_dot + config.tau * thetaacc
    theta_new = theta + config.tau * theta_dot_new

    new_state_4d = jnp.array([x_new, x_dot_new, theta_new, theta_dot_new])
    new_obs = _compute_obs(new_state_4d, config)
    new_step_count = state.step_count + jnp.where(state.done, 0, 1)

    # Track do-nothing actions (always tracked; only used for MEDIUM fitness)
    is_do_nothing = (action == 2).astype(jnp.int32)
    new_do_nothing = state.do_nothing_count + jnp.where(state.done, 0, is_do_nothing)

    # Termination
    terminated = (jnp.abs(x_new) > config.max_x) | (jnp.abs(theta_new) > config.max_theta)
    truncated = new_step_count >= config.max_steps
    done = terminated | truncated

    # Reward: +1 alive, 0 on termination, 0 if already done
    reward = jnp.where(terminated, 0.0, 1.0)
    reward = jnp.where(state.done, 0.0, reward)

    return CartPoleState(
        state=new_state_4d,
        obs=new_obs,
        done=done,
        reward=reward,
        step_count=new_step_count,
        do_nothing_count=new_do_nothing,
    )


def compute_fitness(config: CartPoleConfig, state: CartPoleState) -> jnp.ndarray:
    """Compute fitness from final episode state.

    EASY/HARD/HARDEST: fitness = step_count
    MEDIUM: if do_nothing_count / step_count > activity_threshold → step_count
            else → do_nothing_count / activity_threshold
    """
    t = state.step_count.astype(jnp.float32)
    d = state.do_nothing_count.astype(jnp.float32)
    a = config.activity_threshold

    if config.difficulty == Difficulty.MEDIUM:
        do_nothing_pct = d / jnp.maximum(t, 1.0)
        return jnp.where(do_nothing_pct >= a, t, d / a)

    return t
