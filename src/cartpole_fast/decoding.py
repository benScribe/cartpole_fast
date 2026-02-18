"""Output decoders for SNN spike counts."""

from __future__ import annotations

import jax.numpy as jnp


def decode_vote(output_spike_counts: jnp.ndarray, T: int) -> jnp.ndarray:
    """Vote decoding: argmax over output neurons.

    Works for 2 or 3 output neurons (2-action or 3-action modes).

    Args:
        output_spike_counts: [n_output] spike counts.
        T: Number of timesteps (unused, kept for API consistency).

    Returns:
        Discrete action (scalar int).
    """
    return jnp.argmax(output_spike_counts)


def decode_rate_difference(output_spike_counts: jnp.ndarray, T: int) -> jnp.ndarray:
    """Rate-difference decoding for 2-output continuous control.

    action = clip((counts[1] - counts[0]) / T, -1, 1)

    Args:
        output_spike_counts: [2] spike counts from output neurons.
        T: Number of timesteps for normalization.

    Returns:
        Scalar action in [-1, 1].
    """
    rate_diff = (output_spike_counts[1] - output_spike_counts[0]) / T
    return jnp.clip(rate_diff, -1.0, 1.0)
