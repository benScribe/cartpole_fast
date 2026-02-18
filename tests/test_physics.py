"""Test CartPole physics: single step, integration order, termination, force mapping."""

import jax
import jax.numpy as jnp
import pytest

from cartpole_fast import CartPoleConfig, Difficulty, reset, step


@pytest.fixture
def config():
    return CartPoleConfig(difficulty=Difficulty.EASY, max_steps=15000)


@pytest.fixture
def initial_state(config):
    return reset(config, jax.random.PRNGKey(0))


def test_reset_shapes(config, initial_state):
    assert initial_state.state.shape == (4,)
    assert initial_state.obs.shape == (4,)
    assert initial_state.done == False
    assert initial_state.step_count == 0
    assert initial_state.do_nothing_count == 0


def test_reset_within_bounds(config, initial_state):
    x, x_dot, theta, theta_dot = initial_state.state
    assert -1.2 <= float(x) <= 1.2
    assert -0.05 <= float(x_dot) <= 0.05
    assert -0.10475 <= float(theta) <= 0.10475
    assert -0.05 <= float(theta_dot) <= 0.05


def test_single_step_increments_count(config, initial_state):
    s1 = step(config, initial_state, jnp.int32(1))
    assert s1.step_count == 1


def test_force_mapping(config, initial_state):
    """action 0 → left, action 1 → right, action 2 → no force."""
    s_left = step(config, initial_state, jnp.int32(0))
    s_right = step(config, initial_state, jnp.int32(1))
    s_none = step(config, initial_state, jnp.int32(2))

    # Left force → negative x acceleration → x_dot decreases (or x_new smaller)
    # Right force → positive x acceleration → x_dot increases
    # Same initial state, so comparing x_dot:
    assert float(s_left.state[1]) < float(s_right.state[1])
    # No force → between left and right
    assert float(s_left.state[1]) < float(s_none.state[1]) < float(s_right.state[1])


def test_semi_implicit_euler_order(config, initial_state):
    """Velocity updates before position (semi-implicit Euler)."""
    s0 = initial_state
    x, x_dot, theta, theta_dot = s0.state
    tau = config.tau

    # Step with action=1 (right force)
    s1 = step(config, s0, jnp.int32(1))
    x_new, x_dot_new = float(s1.state[0]), float(s1.state[1])

    # Semi-implicit: x_new = x + tau * x_dot_NEW (not x_dot_old)
    expected_x = float(x) + tau * x_dot_new
    assert abs(x_new - expected_x) < 1e-5


def test_boundary_termination(config):
    """Episode terminates when cart or pole goes out of bounds."""
    # Create state near boundary
    state = reset(config, jax.random.PRNGKey(0))

    # Override state to be near x boundary
    near_boundary = state._replace(
        state=jnp.array([2.39, 1.0, 0.0, 0.0]),
        obs=jnp.array([2.39, 1.0, 0.0, 0.0]),
    )

    # Push right — should go over boundary
    s1 = step(config, near_boundary, jnp.int32(1))
    assert float(s1.done) == True


def test_reward_zero_on_termination(config):
    """Reward is 0 when terminated."""
    state = reset(config, jax.random.PRNGKey(0))
    near_boundary = state._replace(
        state=jnp.array([2.39, 1.0, 0.0, 0.0]),
        obs=jnp.array([2.39, 1.0, 0.0, 0.0]),
    )
    s1 = step(config, near_boundary, jnp.int32(1))
    assert float(s1.done) == True
    assert float(s1.reward) == 0.0


def test_reward_zero_after_done(config):
    """No reward accumulation after done."""
    state = reset(config, jax.random.PRNGKey(0))
    done_state = state._replace(
        done=jnp.bool_(True),
        state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        obs=jnp.array([0.0, 0.0, 0.0, 0.0]),
    )
    s1 = step(config, done_state, jnp.int32(0))
    assert float(s1.reward) == 0.0


def test_max_steps_truncation():
    """Episode truncates at max_steps."""
    config = CartPoleConfig(difficulty=Difficulty.EASY, max_steps=3)
    state = reset(config, jax.random.PRNGKey(0))

    for _ in range(3):
        state = step(config, state, jnp.int32(0))

    assert float(state.done) == True
