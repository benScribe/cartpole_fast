"""Test spike encoders: shapes, rate bounds, binary output, determinism."""

import jax
import jax.numpy as jnp
import pytest

from cartpole_fast import EncoderType, encode, encoded_dim
from cartpole_fast.encoding import (
    argyle3_rates,
    argyle4_rates,
    encode_spike_ff4_raw,
    spike_ff2_rates,
    spike_ff4_rates,
)


OBS_DIM = 4
T = 10
MAX_SPIKES = 20.0
OBS_MAX = jnp.array([2.4, 5.0, 0.2095, 5.0])


@pytest.mark.parametrize("encoder_type,expected_mult", [
    (EncoderType.SPIKE_FF_2, 2),
    (EncoderType.SPIKE_FF_4, 4),
    (EncoderType.ARGYLE_3, 3),
    (EncoderType.ARGYLE_4, 4),
])
def test_encoded_dim(encoder_type, expected_mult):
    assert encoded_dim(OBS_DIM, encoder_type) == OBS_DIM * expected_mult


@pytest.mark.parametrize("encoder_type", list(EncoderType))
def test_encode_output_shape(encoder_type):
    obs = jnp.array([0.5, -0.3, 0.1, -0.8])
    key = jax.random.PRNGKey(0)
    spikes = encode(obs, encoder_type, T, MAX_SPIKES, OBS_MAX, key)
    expected_dim = encoded_dim(OBS_DIM, encoder_type)
    assert spikes.shape == (T, expected_dim)


@pytest.mark.parametrize("rate_fn,n_per_dim", [
    (spike_ff2_rates, 2),
    (argyle3_rates, 3),
    (argyle4_rates, 4),
])
def test_rates_in_01(rate_fn, n_per_dim):
    """FF-2, Argyle-3/4 rates should be in [0, 1] for normalized input."""
    obs = jnp.array([0.5, -0.3, 0.1, -0.8])
    rates = rate_fn(obs)
    assert rates.shape == (OBS_DIM * n_per_dim,)
    assert float(jnp.min(rates)) >= -1e-6
    assert float(jnp.max(rates)) <= 1.0 + 1e-6


def test_spike_ff4_rates_shape_and_non_negative():
    """FF-4 rates can exceed 1.0 (clamped during spike prob calc), but must be >= 0."""
    obs = jnp.array([0.5, -0.3, 0.1, -0.8])
    rates = spike_ff4_rates(obs)
    assert rates.shape == (OBS_DIM * 4,)
    assert float(jnp.min(rates)) >= -1e-6


@pytest.mark.parametrize("encoder_type", list(EncoderType))
def test_spikes_are_binary(encoder_type):
    obs = jnp.array([0.5, -0.3, 0.1, -0.8])
    key = jax.random.PRNGKey(42)
    spikes = encode(obs, encoder_type, T, MAX_SPIKES, OBS_MAX, key)
    unique = jnp.unique(spikes)
    # Only 0.0 and 1.0
    for val in unique:
        assert float(val) in (0.0, 1.0)


@pytest.mark.parametrize("encoder_type", list(EncoderType))
def test_deterministic_with_same_key(encoder_type):
    obs = jnp.array([0.5, -0.3, 0.1, -0.8])
    key = jax.random.PRNGKey(123)
    s1 = encode(obs, encoder_type, T, MAX_SPIKES, OBS_MAX, key)
    s2 = encode(obs, encoder_type, T, MAX_SPIKES, OBS_MAX, key)
    assert jnp.allclose(s1, s2)


def test_spike_ff4_raw_shape():
    obs = jnp.array([1.5, -0.3, 0.05, -2.0])
    key = jax.random.PRNGKey(0)
    spikes = encode_spike_ff4_raw(obs, T, MAX_SPIKES, OBS_MAX, key)
    assert spikes.shape == (T, OBS_DIM * 4)


def test_spike_ff4_raw_binary():
    obs = jnp.array([1.5, -0.3, 0.05, -2.0])
    key = jax.random.PRNGKey(0)
    spikes = encode_spike_ff4_raw(obs, T, MAX_SPIKES, OBS_MAX, key)
    unique = jnp.unique(spikes)
    for val in unique:
        assert float(val) in (0.0, 1.0)
