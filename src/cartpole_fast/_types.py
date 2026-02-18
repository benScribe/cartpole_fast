"""State, configuration, and difficulty types for CartPole."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import NamedTuple

import jax.numpy as jnp


class Difficulty(Enum):
    """Plank et al. (2024) benchmark difficulty levels."""
    EASY = auto()
    MEDIUM = auto()
    HARD = auto()
    HARDEST = auto()


class CartPoleState(NamedTuple):
    """Pure-functional cart-pole state."""
    state: jnp.ndarray           # [4] — x, x_dot, theta, theta_dot
    obs: jnp.ndarray             # [obs_dim] — difficulty-dependent observation
    done: jnp.ndarray            # scalar bool
    reward: jnp.ndarray          # scalar float
    step_count: jnp.ndarray      # scalar int
    do_nothing_count: jnp.ndarray  # scalar int (tracked for MEDIUM)


@dataclass(frozen=True)
class CartPoleConfig:
    """Cart-pole environment configuration.

    Physics constants match Plank et al. (2024) / OpenAI Gym.
    Treat as static — captured in closures, not traced by JAX.
    """
    difficulty: Difficulty = Difficulty.EASY
    max_steps: int = 15000

    # Physics
    tau: float = 0.02
    gravity: float = 9.8
    force_mag: float = 10.0
    pole_length: float = 0.5
    pole_mass: float = 0.1
    cart_mass: float = 1.0

    # Bounds
    max_x: float = 2.4
    max_theta: float = 0.2095  # ~12 degrees

    # Init ranges
    x_init_min: float = -1.2
    x_init_max: float = 1.2
    theta_init_min: float = -0.10475
    theta_init_max: float = 0.10475
    vel_init_min: float = -0.05
    vel_init_max: float = 0.05

    # MEDIUM activity threshold
    activity_threshold: float = 0.75

    @property
    def total_mass(self) -> float:
        return self.cart_mass + self.pole_mass

    @property
    def obs_dim(self) -> int:
        if self.difficulty in (Difficulty.HARD, Difficulty.HARDEST):
            return 2
        return 4

    @property
    def n_actions(self) -> int:
        if self.difficulty in (Difficulty.MEDIUM, Difficulty.HARD):
            return 3
        return 2
