"""Test difficulty modes: obs_dim, n_actions, fitness computation."""

import jax
import jax.numpy as jnp
import pytest

from cartpole_fast import (
    CartPoleConfig,
    CartPoleState,
    Difficulty,
    compute_fitness,
    make_config,
    reset,
    step,
)


@pytest.mark.parametrize("difficulty,expected_obs,expected_actions", [
    (Difficulty.EASY, 4, 2),
    (Difficulty.MEDIUM, 4, 3),
    (Difficulty.HARD, 2, 3),
    (Difficulty.HARDEST, 2, 2),
])
def test_obs_dim_and_n_actions(difficulty, expected_obs, expected_actions):
    config = make_config(difficulty)
    assert config.obs_dim == expected_obs
    assert config.n_actions == expected_actions


def test_hard_obs_is_position_only():
    config = make_config(Difficulty.HARD)
    state = reset(config, jax.random.PRNGKey(0))
    # Obs should be [x, theta] (no velocities)
    assert state.obs.shape == (2,)
    x_full = float(state.state[0])
    theta_full = float(state.state[2])
    assert abs(float(state.obs[0]) - x_full) < 1e-6
    assert abs(float(state.obs[1]) - theta_full) < 1e-6


def test_easy_fitness_is_step_count():
    config = make_config(Difficulty.EASY)
    state = CartPoleState(
        state=jnp.zeros(4),
        obs=jnp.zeros(4),
        done=jnp.bool_(True),
        reward=jnp.float32(0.0),
        step_count=jnp.int32(500),
        do_nothing_count=jnp.int32(0),
    )
    assert float(compute_fitness(config, state)) == 500.0


def test_medium_fitness_high_do_nothing():
    """MEDIUM: do_nothing_count / step_count >= 0.75 → fitness = step_count."""
    config = make_config(Difficulty.MEDIUM)
    state = CartPoleState(
        state=jnp.zeros(4),
        obs=jnp.zeros(4),
        done=jnp.bool_(True),
        reward=jnp.float32(0.0),
        step_count=jnp.int32(1000),
        do_nothing_count=jnp.int32(800),  # 80% > 75%
    )
    assert float(compute_fitness(config, state)) == 1000.0


def test_medium_fitness_low_do_nothing():
    """MEDIUM: do_nothing_count / step_count < 0.75 → fitness = d / 0.75."""
    config = make_config(Difficulty.MEDIUM)
    state = CartPoleState(
        state=jnp.zeros(4),
        obs=jnp.zeros(4),
        done=jnp.bool_(True),
        reward=jnp.float32(0.0),
        step_count=jnp.int32(1000),
        do_nothing_count=jnp.int32(300),  # 30% < 75%
    )
    expected = 300.0 / 0.75  # = 400
    assert abs(float(compute_fitness(config, state)) - expected) < 1e-3


def test_medium_do_nothing_tracking():
    """MEDIUM mode increments do_nothing_count on action=2."""
    config = make_config(Difficulty.MEDIUM)
    state = reset(config, jax.random.PRNGKey(0))

    # Action 2 = do nothing
    s1 = step(config, state, jnp.int32(2))
    assert int(s1.do_nothing_count) == 1

    # Action 0 = not do nothing
    s2 = step(config, s1, jnp.int32(0))
    assert int(s2.do_nothing_count) == 1  # unchanged


def test_make_config_from_string():
    config = make_config("hard")
    assert config.difficulty == Difficulty.HARD
    assert config.obs_dim == 2
