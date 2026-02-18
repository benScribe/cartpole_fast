"""Spike encoders from Plank et al. (2024).

Implements Spike-FF-2, Spike-FF-4, Argyle-3, Argyle-4 encoders plus a
unified encode() function that handles normalization and Bernoulli sampling.
"""

from __future__ import annotations

from enum import Enum, auto

import jax
import jax.numpy as jnp


class EncoderType(Enum):
    SPIKE_FF_2 = auto()
    SPIKE_FF_4 = auto()
    ARGYLE_3 = auto()
    ARGYLE_4 = auto()


# --- Rate computation (normalized obs in [-1, 1] → rates) ---


def spike_ff2_rates(normalized_obs: jnp.ndarray) -> jnp.ndarray:
    """Spike-FF-2: flip-flop encoder, 2 neurons per dimension.

    Positive bin = max(0, val), negative bin = max(0, -val).
    Input: [obs_dim] in [-1, 1]. Output: [obs_dim * 2].
    """
    pos = jnp.maximum(0.0, normalized_obs)
    neg = jnp.maximum(0.0, -normalized_obs)
    return jnp.stack([neg, pos], axis=-1).reshape(-1)


def spike_ff4_rates(normalized_obs: jnp.ndarray) -> jnp.ndarray:
    """Spike-FF-4: 4-bin flip-flop at boundaries [-0.5, 0, 0.5].

    Input: [obs_dim] in [-1, 1]. Output: [obs_dim * 4].
    """
    vals = normalized_obs
    bin1 = jnp.where(vals < -0.5, jnp.abs(vals) * 2.0, 0.0)
    bin2 = jnp.where((vals >= -0.5) & (vals < 0.0), jnp.abs(vals + 0.5) * 2.0, 0.0)
    bin3 = jnp.where((vals >= 0.0) & (vals < 0.5), jnp.abs(0.5 - vals) * 2.0, 0.0)
    bin4 = jnp.where(vals >= 0.5, jnp.abs(vals - 0.5) * 2.0, 0.0)
    return jnp.stack([bin1, bin2, bin3, bin4], axis=-1).reshape(-1)


def argyle3_rates(normalized_obs: jnp.ndarray) -> jnp.ndarray:
    """Argyle-3: 3 neurons per dimension.

    bin0 = proportional to |negative value|
    bin2 = proportional to |positive value|
    bin1 = complement (1 - max(bin0, bin2))
    Input: [obs_dim] in [-1, 1]. Output: [obs_dim * 3].
    """
    bin0 = jnp.maximum(0.0, -normalized_obs)
    bin2 = jnp.maximum(0.0, normalized_obs)
    bin1 = 1.0 - jnp.maximum(bin0, bin2)
    return jnp.stack([bin0, bin1, bin2], axis=-1).reshape(-1)


def argyle4_rates(normalized_obs: jnp.ndarray) -> jnp.ndarray:
    """Argyle-4: triangular kernels at centers [-1, -1/3, 1/3, 1].

    4 neurons per dimension, 9 total spikes distributed to 2 of 4.
    Input: [obs_dim] in [-1, 1]. Output: [obs_dim * 4].
    """
    centers = jnp.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
    width = 2.0 / 3.0  # spacing between centers
    # Triangular kernel: max(0, 1 - |val - center| / width)
    vals = normalized_obs[..., None]  # [obs_dim, 1]
    rates = jnp.maximum(0.0, 1.0 - jnp.abs(vals - centers) / width)  # [obs_dim, 4]
    return rates.reshape(-1)


# --- Rate function registry ---

_RATE_FNS = {
    EncoderType.SPIKE_FF_2: spike_ff2_rates,
    EncoderType.SPIKE_FF_4: spike_ff4_rates,
    EncoderType.ARGYLE_3: argyle3_rates,
    EncoderType.ARGYLE_4: argyle4_rates,
}

_NEURONS_PER_DIM = {
    EncoderType.SPIKE_FF_2: 2,
    EncoderType.SPIKE_FF_4: 4,
    EncoderType.ARGYLE_3: 3,
    EncoderType.ARGYLE_4: 4,
}


def encoded_dim(obs_dim: int, encoder_type: EncoderType) -> int:
    """Return the encoded dimension for a given obs_dim and encoder type."""
    return obs_dim * _NEURONS_PER_DIM[encoder_type]


# --- Spike-FF-4 raw-first encoding (DevNCA pattern) ---


def encode_spike_ff4_raw(
    observations: jnp.ndarray,
    T: int,
    max_spikes: float,
    obs_max: jnp.ndarray,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Spike-FF-4 encoding: bin on RAW obs, THEN normalize by obs_max.

    This ordering is critical — normalizing first collapses the signal
    for small-range observations like theta.

    Args:
        observations: [obs_dim] raw observation vector.
        T: Number of timesteps.
        max_spikes: Maximum expected spike rate scaling.
        obs_max: [obs_dim] normalization maxima.
        key: PRNG key.

    Returns:
        spikes: [T, obs_dim * 4]
    """
    vals = observations
    bin1 = jnp.where(vals < -0.5, jnp.abs(vals) * 2.0, 0.0)
    bin2 = jnp.where((vals >= -0.5) & (vals < 0.0), jnp.abs(vals + 0.5) * 2.0, 0.0)
    bin3 = jnp.where((vals >= 0.0) & (vals < 0.5), jnp.abs(0.5 - vals) * 2.0, 0.0)
    bin4 = jnp.where(vals >= 0.5, jnp.abs(vals - 0.5) * 2.0, 0.0)

    # Normalize each bin by its dimension's max_val
    bin1 = jnp.minimum(bin1 / obs_max, 1.0)
    bin2 = jnp.minimum(bin2 / obs_max, 1.0)
    bin3 = jnp.minimum(bin3 / obs_max, 1.0)
    bin4 = jnp.minimum(bin4 / obs_max, 1.0)

    rates = jnp.stack([bin1, bin2, bin3, bin4], axis=-1).reshape(-1)
    spike_probs = jnp.clip(rates * max_spikes / T, 0.0, 1.0)

    keys = jax.random.split(key, T)
    spikes = jax.vmap(
        lambda k: jax.random.bernoulli(k, spike_probs).astype(jnp.float32),
    )(keys)
    return spikes  # [T, obs_dim * 4]


# --- Unified encoder ---


def encode(
    obs: jnp.ndarray,
    encoder_type: EncoderType,
    T: int,
    max_spikes: float,
    obs_max: jnp.ndarray,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Unified spike encoding: normalize → rates → Bernoulli spikes.

    Args:
        obs: [obs_dim] raw observation vector.
        encoder_type: Which encoder to use.
        T: Number of timesteps.
        max_spikes: Rate scaling factor.
        obs_max: [obs_dim] normalization bounds.
        key: PRNG key.

    Returns:
        spikes: [T, encoded_dim]
    """
    normalized = jnp.clip(obs / obs_max, -1.0, 1.0)
    rate_fn = _RATE_FNS[encoder_type]
    rates = rate_fn(normalized)

    spike_probs = jnp.clip(rates * max_spikes / T, 0.0, 1.0)
    keys = jax.random.split(key, T)
    spikes = jax.vmap(
        lambda k: jax.random.bernoulli(k, spike_probs).astype(jnp.float32),
    )(keys)
    return spikes  # [T, encoded_dim]
