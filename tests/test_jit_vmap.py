"""Test JIT and vmap compatibility of core operations."""

import jax
import jax.numpy as jnp
import pytest

from cartpole_fast import (
    CartPoleConfig,
    Difficulty,
    EncoderType,
    encode,
    make_config,
    reset,
    rollout_episode,
    step,
)


@pytest.fixture
def config():
    return make_config(Difficulty.EASY, max_steps=50)


def test_jit_step(config):
    """step compiles under jit."""
    state = reset(config, jax.random.PRNGKey(0))
    jit_step = jax.jit(lambda s, a: step(config, s, a))
    s1 = jit_step(state, jnp.int32(1))
    assert s1.step_count == 1


def test_vmap_reset(config):
    """reset vmaps over keys."""
    keys = jax.random.split(jax.random.PRNGKey(0), 10)
    vmap_reset = jax.vmap(lambda k: reset(config, k))
    states = vmap_reset(keys)
    assert states.state.shape == (10, 4)
    assert states.done.shape == (10,)


def test_vmap_step(config):
    """step vmaps over states."""
    keys = jax.random.split(jax.random.PRNGKey(0), 5)
    states = jax.vmap(lambda k: reset(config, k))(keys)
    actions = jnp.array([0, 1, 0, 1, 0], dtype=jnp.int32)
    vmap_step = jax.vmap(lambda s, a: step(config, s, a))
    next_states = vmap_step(states, actions)
    assert next_states.state.shape == (5, 4)
    assert jnp.all(next_states.step_count == 1)


def test_jit_full_rollout(config):
    """Full rollout under jit."""
    def random_policy(env_state, key):
        return jax.random.randint(key, (), 0, 2)

    jit_rollout = jax.jit(lambda k: rollout_episode(config, random_policy, k))
    final_state, reward = jit_rollout(jax.random.PRNGKey(0))
    assert final_state.state.shape == (4,)
    assert float(reward) >= 0.0


@pytest.mark.parametrize("encoder_type", list(EncoderType))
def test_jit_encoder(encoder_type):
    """All encoders compile under jit."""
    obs_max = jnp.array([2.4, 5.0, 0.2095, 5.0])
    obs = jnp.array([0.5, -0.3, 0.1, -0.8])
    T = 10
    max_spikes = 20.0

    jit_encode = jax.jit(lambda o, k: encode(o, encoder_type, T, max_spikes, obs_max, k))
    spikes = jit_encode(obs, jax.random.PRNGKey(0))
    from cartpole_fast import encoded_dim
    assert spikes.shape == (T, encoded_dim(4, encoder_type))


def test_vmap_rollout(config):
    """vmap rollout over multiple keys."""
    def random_policy(env_state, key):
        return jax.random.randint(key, (), 0, 2)

    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    vmap_rollout = jax.vmap(lambda k: rollout_episode(config, random_policy, k))
    final_states, rewards = vmap_rollout(keys)
    assert final_states.state.shape == (4, 4)
    assert rewards.shape == (4,)
