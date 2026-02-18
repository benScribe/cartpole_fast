"""Rollout and evaluation utilities using jax.lax.scan and jax.vmap.

Works with any policy function: policy_fn(env_state, key) → action.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

from ._types import CartPoleConfig, CartPoleState
from .env import compute_fitness, reset, step


def rollout_episode(
    config: CartPoleConfig,
    policy_fn: Callable,
    key: jnp.ndarray,
) -> tuple[CartPoleState, jnp.ndarray]:
    """Run a single episode using lax.scan.

    Args:
        config: Environment configuration (static).
        policy_fn: policy_fn(env_state, key) → action (scalar int).
        key: PRNG key.

    Returns:
        (final_state, total_reward)
    """
    key, reset_key = jax.random.split(key)
    env_state = reset(config, reset_key)

    def scan_step(carry, _):
        env_state, total_reward, key = carry
        key, policy_key = jax.random.split(key)
        action = policy_fn(env_state, policy_key)
        next_state = step(config, env_state, action)
        total_reward = total_reward + next_state.reward * (1.0 - env_state.done.astype(jnp.float32))
        return (next_state, total_reward, key), None

    (final_state, total_reward, _), _ = jax.lax.scan(
        scan_step, (env_state, jnp.float32(0.0), key), None, length=config.max_steps,
    )
    return final_state, total_reward


def rollout_episode_with_trajectory(
    config: CartPoleConfig,
    policy_fn: Callable,
    key: jnp.ndarray,
) -> tuple[CartPoleState, jnp.ndarray, jnp.ndarray]:
    """Run a single episode, also returning the full state trajectory.

    Args:
        config: Environment configuration (static).
        policy_fn: policy_fn(env_state, key) → action (scalar int).
        key: PRNG key.

    Returns:
        (final_state, total_reward, trajectory[max_steps, 4])
    """
    key, reset_key = jax.random.split(key)
    env_state = reset(config, reset_key)

    def scan_step(carry, _):
        env_state, total_reward, key = carry
        key, policy_key = jax.random.split(key)
        action = policy_fn(env_state, policy_key)
        next_state = step(config, env_state, action)
        total_reward = total_reward + next_state.reward * (1.0 - env_state.done.astype(jnp.float32))
        return (next_state, total_reward, key), next_state.state

    (final_state, total_reward, _), trajectory = jax.lax.scan(
        scan_step, (env_state, jnp.float32(0.0), key), None, length=config.max_steps,
    )
    return final_state, total_reward, trajectory


def evaluate_trials(
    config: CartPoleConfig,
    policy_fn: Callable,
    key: jnp.ndarray,
    n_trials: int,
) -> jnp.ndarray:
    """Evaluate a policy over multiple trials, return mean fitness.

    Args:
        config: Environment configuration.
        policy_fn: policy_fn(env_state, key) → action.
        key: PRNG key.
        n_trials: Number of independent trials.

    Returns:
        Mean fitness (scalar).
    """
    keys = jax.random.split(key, n_trials)

    def single_trial(trial_key):
        final_state, _ = rollout_episode(config, policy_fn, trial_key)
        return compute_fitness(config, final_state)

    fitnesses = jax.vmap(single_trial)(keys)
    return jnp.mean(fitnesses)


def evaluate_population(
    config: CartPoleConfig,
    make_policy_fn: Callable,
    genotypes: jnp.ndarray,
    key: jnp.ndarray,
    n_trials: int,
) -> jnp.ndarray:
    """Evaluate a population of genotypes.

    Args:
        config: Environment configuration.
        make_policy_fn: make_policy_fn(genotype) → policy_fn.
        genotypes: [pop_size, genome_dim] array.
        key: PRNG key.
        n_trials: Trials per individual.

    Returns:
        fitness: [pop_size] mean fitness per individual.
    """
    pop_size = genotypes.shape[0]
    keys = jax.random.split(key, pop_size)

    def eval_one(genotype, ind_key):
        policy_fn = make_policy_fn(genotype)
        return evaluate_trials(config, policy_fn, ind_key, n_trials)

    return jax.vmap(eval_one)(genotypes, keys)
