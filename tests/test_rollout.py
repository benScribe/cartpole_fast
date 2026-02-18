"""Test rollout: scan accumulation, evaluate_trials vmap."""

import jax
import jax.numpy as jnp
import pytest

from cartpole_fast import (
    Difficulty,
    compute_fitness,
    evaluate_trials,
    make_config,
    rollout_episode,
    rollout_episode_with_trajectory,
)


@pytest.fixture
def config():
    return make_config(Difficulty.EASY, max_steps=100)


def random_policy(env_state, key):
    return jax.random.randint(key, (), 0, 2)


def test_rollout_returns_state_and_reward(config):
    key = jax.random.PRNGKey(0)
    final_state, total_reward = rollout_episode(config, random_policy, key)
    assert final_state.state.shape == (4,)
    assert float(total_reward) >= 0.0


def test_rollout_reward_matches_step_count():
    """Total reward should equal step_count for non-truncated episodes."""
    # Use shorter max_steps to ensure early termination via random policy
    short_config = make_config(Difficulty.EASY, max_steps=10000)
    key = jax.random.PRNGKey(42)
    final_state, total_reward = rollout_episode(short_config, random_policy, key)
    fitness = float(compute_fitness(short_config, final_state))
    # reward accumulates +1 per alive step; fitness = step_count
    # Terminal step gets reward=0, so total_reward = step_count - 1 (if terminated)
    # or exactly step_count (if truncated at max_steps)
    assert abs(float(total_reward) - fitness) <= 1.0


def test_rollout_with_trajectory_shape(config):
    key = jax.random.PRNGKey(0)
    final_state, total_reward, trajectory = rollout_episode_with_trajectory(
        config, random_policy, key,
    )
    assert trajectory.shape == (config.max_steps, 4)


def test_evaluate_trials_returns_scalar(config):
    key = jax.random.PRNGKey(0)
    mean_fitness = evaluate_trials(config, random_policy, key, n_trials=3)
    assert mean_fitness.shape == ()
    assert float(mean_fitness) >= 0.0


def test_evaluate_trials_different_keys_give_different_results():
    # Use longer max_steps so random policy doesn't always hit max
    long_config = make_config(Difficulty.EASY, max_steps=10000)
    f1 = evaluate_trials(long_config, random_policy, jax.random.PRNGKey(0), n_trials=5)
    f2 = evaluate_trials(long_config, random_policy, jax.random.PRNGKey(99), n_trials=5)
    # Very unlikely to be exactly equal with different keys
    assert not jnp.allclose(f1, f2)
