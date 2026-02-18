"""Random policy demo: rollout + GIF rendering.

Usage: uv run --with Pillow python examples/random_policy.py
"""

import jax
import jax.numpy as jnp

import cartpole_fast as cp

# Create EASY config with shorter episode for quick demo
config = cp.make_config("EASY", max_steps=500)

# Random policy: pick action 0 or 1 uniformly
def random_policy(env_state, key):
    return jax.random.randint(key, (), 0, config.n_actions)

# Rollout with trajectory for rendering
key = jax.random.PRNGKey(42)
final_state, total_reward, trajectory = cp.rollout_episode_with_trajectory(
    config, random_policy, key,
)

print(f"Episode finished: steps={int(final_state.step_count)}, reward={float(total_reward):.0f}")

# Render GIF
render_cfg = cp.RenderConfig(width=600, height=400, fps=50, frame_skip=2)
path = cp.render_episode_gif(trajectory, config, "random_cartpole.gif", render_cfg)
print(f"Saved GIF to {path}")
