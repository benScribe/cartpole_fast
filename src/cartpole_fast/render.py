"""Post-hoc GIF rendering for CartPole episodes.

PIL-based rendering outside JIT. Two-pass pattern: fast fitness evaluation
first, then render pass for top-K candidates.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._types import CartPoleConfig


# Physics timing: each env step = tau seconds
_DEFAULT_TAU = 0.02  # 50 sim steps per second of sim time


@dataclass
class RenderConfig:
    """Rendering configuration."""
    width: int = 600
    height: int = 400
    fps: int = 50
    frame_skip: int = 2
    real_time: bool = False
    output_dir: str = "renders"

    @property
    def effective_frame_skip(self) -> int:
        if self.real_time:
            # Auto-compute: at tau=0.02, 50 sim steps/sec real time
            # At fps=50, skip=1 for real-time
            return max(1, round(1.0 / (self.fps * _DEFAULT_TAU)))
        return self.frame_skip

    @property
    def frame_duration_ms(self) -> int:
        return max(20, 1000 // self.fps)


def render_frame(
    state_4d: np.ndarray,
    config: CartPoleConfig,
    render_config: RenderConfig,
    step_num: int = 0,
) -> "Image.Image":
    """Render a single CartPole frame as a PIL Image.

    Args:
        state_4d: [4] array — x, x_dot, theta, theta_dot.
        config: CartPole environment config.
        render_config: Rendering config.
        step_num: Current step number for overlay text.

    Returns:
        PIL Image.
    """
    from PIL import Image, ImageDraw

    w, h = render_config.width, render_config.height
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    x, x_dot, theta, theta_dot = float(state_4d[0]), float(state_4d[1]), float(state_4d[2]), float(state_4d[3])

    # Coordinate transform: map world x ∈ [-2.4, 2.4] to pixel space
    track_y = h * 0.65  # track position (from top)
    scale = (w - 80) / (2 * config.max_x)  # pixels per world unit
    center_x = w / 2

    # Cart position in pixels
    cart_px = center_x + x * scale
    cart_w, cart_h = 50, 30

    # --- Draw track ---
    draw.line([(40, track_y), (w - 40, track_y)], fill=(180, 180, 180), width=2)

    # Track bounds (red dashed)
    left_bound = center_x + (-config.max_x) * scale
    right_bound = center_x + config.max_x * scale
    for dy in range(-5, 6):
        if dy % 2 == 0:
            draw.line([(left_bound, track_y + dy * 3), (left_bound, track_y + dy * 3 + 2)], fill=(220, 50, 50), width=2)
            draw.line([(right_bound, track_y + dy * 3), (right_bound, track_y + dy * 3 + 2)], fill=(220, 50, 50), width=2)

    # --- Draw cart ---
    cart_left = cart_px - cart_w / 2
    cart_top = track_y - cart_h
    draw.rectangle(
        [cart_left, cart_top, cart_left + cart_w, track_y],
        fill=(65, 105, 225),
        outline=(40, 70, 160),
        width=2,
    )

    # --- Draw pole ---
    pole_length_px = 100  # visual length
    pole_base_x = cart_px
    pole_base_y = track_y - cart_h
    pole_tip_x = pole_base_x + pole_length_px * np.sin(theta)
    pole_tip_y = pole_base_y - pole_length_px * np.cos(theta)

    draw.line(
        [(pole_base_x, pole_base_y), (pole_tip_x, pole_tip_y)],
        fill=(200, 50, 50),
        width=4,
    )

    # Pole tip marker
    r = 5
    draw.ellipse(
        [pole_tip_x - r, pole_tip_y - r, pole_tip_x + r, pole_tip_y + r],
        fill=(200, 50, 50),
    )

    # Pivot point
    r2 = 4
    draw.ellipse(
        [pole_base_x - r2, pole_base_y - r2, pole_base_x + r2, pole_base_y + r2],
        fill=(40, 40, 40),
    )

    # --- State text overlay ---
    text = f"t={step_num}  x={x:.2f}  θ={theta:.3f}"
    draw.text((10, 10), text, fill=(0, 0, 0))

    return img


def render_episode(
    trajectory: np.ndarray,
    config: CartPoleConfig,
    render_config: RenderConfig | None = None,
) -> list:
    """Render a full episode trajectory to a list of PIL Images.

    Args:
        trajectory: [n_steps, 4] state trajectory.
        config: CartPole environment config.
        render_config: Rendering config (uses defaults if None).

    Returns:
        List of PIL Image frames.
    """
    if render_config is None:
        render_config = RenderConfig()

    trajectory_np = np.array(trajectory)
    frame_skip = render_config.effective_frame_skip

    # Truncate at first termination (cart or pole out of bounds)
    x = trajectory_np[:, 0]
    theta = trajectory_np[:, 2]
    terminated = (np.abs(x) > config.max_x) | (np.abs(theta) > config.max_theta)
    done_indices = np.where(terminated)[0]
    if len(done_indices) > 0:
        # Include the failure frame, then stop
        n_steps = int(done_indices[0]) + 1
    else:
        n_steps = trajectory_np.shape[0]

    frames = []
    for t in range(0, n_steps, frame_skip):
        frame = render_frame(trajectory_np[t], config, render_config, step_num=t)
        frames.append(frame)

    return frames


def save_gif(
    frames: list,
    path: str | Path,
    render_config: RenderConfig | None = None,
) -> str:
    """Save frames as an animated GIF.

    Args:
        frames: List of PIL Image frames.
        path: Output file path.
        render_config: Rendering config for frame duration.

    Returns:
        Path string.
    """
    if render_config is None:
        render_config = RenderConfig()

    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    duration = render_config.frame_duration_ms
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
    )
    return path


def render_episode_gif(
    trajectory: np.ndarray,
    config: CartPoleConfig,
    path: str | Path,
    render_config: RenderConfig | None = None,
) -> str:
    """Convenience: render episode trajectory → save GIF.

    Args:
        trajectory: [n_steps, 4] state trajectory.
        config: CartPole environment config.
        path: Output GIF path.
        render_config: Rendering config.

    Returns:
        Path string.
    """
    frames = render_episode(trajectory, config, render_config)
    return save_gif(frames, path, render_config)


def render_top_k(
    trajectories: np.ndarray,
    fitnesses: np.ndarray,
    config: CartPoleConfig,
    render_config: RenderConfig | None = None,
    k: int = 1,
    generation: int = 0,
) -> list[str]:
    """Render GIFs for the top-K individuals by fitness.

    Args:
        trajectories: [pop_size, n_steps, 4] trajectories.
        fitnesses: [pop_size] fitness values.
        config: CartPole environment config.
        render_config: Rendering config.
        k: Number of top individuals to render.
        generation: Generation number for filenames.

    Returns:
        List of GIF file paths.
    """
    if render_config is None:
        render_config = RenderConfig()

    fitnesses_np = np.array(fitnesses)
    top_indices = np.argsort(fitnesses_np)[-k:][::-1]

    paths = []
    for rank, idx in enumerate(top_indices):
        traj = np.array(trajectories[idx])
        frames = render_episode(traj, config, render_config)
        out_dir = Path(render_config.output_dir)
        path = out_dir / f"gen{generation:04d}_rank{rank}.gif"
        save_gif(frames, path, render_config)
        paths.append(str(path))

    return paths
