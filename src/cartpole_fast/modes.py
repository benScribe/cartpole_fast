"""Configuration factory and benchmark constants for Plank et al. (2024) modes."""

from __future__ import annotations

import jax.numpy as jnp

from ._types import CartPoleConfig, Difficulty

# Target fitness values from Plank et al. (2024)
TARGET_FITNESS: dict[Difficulty, int] = {
    Difficulty.EASY: 14250,
    Difficulty.MEDIUM: 12000,
    Difficulty.HARD: 9000,
    Difficulty.HARDEST: 6000,
}

# Observation normalization bounds per difficulty
OBS_MAX: dict[Difficulty, jnp.ndarray] = {
    Difficulty.EASY: jnp.array([2.4, 5.0, 0.2095, 5.0]),
    Difficulty.MEDIUM: jnp.array([2.4, 5.0, 0.2095, 5.0]),
    Difficulty.HARD: jnp.array([2.4, 0.2095]),
    Difficulty.HARDEST: jnp.array([2.4, 0.2095]),
}


def make_config(
    difficulty: Difficulty | str = Difficulty.EASY,
    max_steps: int = 15000,
    **overrides,
) -> CartPoleConfig:
    """Create a CartPoleConfig for a given difficulty.

    Args:
        difficulty: Difficulty enum or string name (e.g. "EASY").
        max_steps: Maximum episode length.
        **overrides: Override any CartPoleConfig field.

    Returns:
        Frozen CartPoleConfig instance.
    """
    if isinstance(difficulty, str):
        difficulty = Difficulty[difficulty.upper()]
    return CartPoleConfig(difficulty=difficulty, max_steps=max_steps, **overrides)
