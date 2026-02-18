"""cartpole_fast — JAX-accelerated cart-pole with neuromorphic benchmark suite.

Organized in three layers:
  1. Core: CartPoleState, CartPoleConfig, Difficulty, reset, step, compute_fitness, make_config
  2. Neuromorphic: EncoderType, encode, encode_spike_ff4_raw, decode_vote, decode_rate_difference
  3. Utilities: rollout_episode, evaluate_trials, evaluate_population, render helpers
"""

__version__ = "0.1.0"

# --- Layer 1: Core Environment ---
from ._types import CartPoleConfig, CartPoleState, Difficulty
from .env import compute_fitness, reset, step
from .modes import OBS_MAX, TARGET_FITNESS, make_config

# --- Layer 2: Neuromorphic (optional) ---
from .encoding import (
    EncoderType,
    argyle3_rates,
    argyle4_rates,
    encode,
    encode_spike_ff4_raw,
    encoded_dim,
    spike_ff2_rates,
    spike_ff4_rates,
)
from .decoding import decode_rate_difference, decode_vote

# --- Layer 3: Utilities ---
from .rollout import (
    evaluate_population,
    evaluate_trials,
    rollout_episode,
    rollout_episode_with_trajectory,
)
from .render import (
    RenderConfig,
    render_episode,
    render_episode_gif,
    render_frame,
    render_top_k,
    save_gif,
)

__all__ = [
    # Core
    "CartPoleConfig",
    "CartPoleState",
    "Difficulty",
    "reset",
    "step",
    "compute_fitness",
    "make_config",
    "TARGET_FITNESS",
    "OBS_MAX",
    # Neuromorphic
    "EncoderType",
    "encode",
    "encode_spike_ff4_raw",
    "encoded_dim",
    "spike_ff2_rates",
    "spike_ff4_rates",
    "argyle3_rates",
    "argyle4_rates",
    "decode_vote",
    "decode_rate_difference",
    # Utilities
    "rollout_episode",
    "rollout_episode_with_trajectory",
    "evaluate_trials",
    "evaluate_population",
    "RenderConfig",
    "render_frame",
    "render_episode",
    "render_episode_gif",
    "render_top_k",
    "save_gif",
]
