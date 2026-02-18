"""Parity tests: cartpole_fast vs gymnasium CartPole-v1.

Requires gymnasium (skips gracefully if not installed).
"""

import math

import jax.numpy as jnp
import pytest

from cartpole_fast import CartPoleConfig, Difficulty, step
from cartpole_fast._types import CartPoleState

gymnasium = pytest.importorskip("gymnasium")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_state(x: float, x_dot: float, theta: float, theta_dot: float) -> CartPoleState:
    """Build a CartPoleState from raw floats (EASY mode, full obs)."""
    s = jnp.array([x, x_dot, theta, theta_dot], dtype=jnp.float32)
    return CartPoleState(
        state=s,
        obs=s,
        done=jnp.bool_(False),
        reward=jnp.float32(1.0),
        step_count=jnp.int32(0),
        do_nothing_count=jnp.int32(0),
    )


def _gym_env():
    """Create a gymnasium CartPole with semi-implicit Euler."""
    env = gymnasium.make("CartPole-v1")
    inner = env.unwrapped
    inner.kinematics_integrator = "semi-implicit euler"
    return env, inner


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

GYM_THETA_THRESHOLD = 12 * 2 * math.pi / 360  # ~0.20943951...

# Config matching gymnasium defaults exactly
CFG = CartPoleConfig(
    difficulty=Difficulty.EASY,
    max_steps=500,
    tau=0.02,
    gravity=9.8,
    force_mag=10.0,
    pole_length=0.5,
    pole_mass=0.1,
    cart_mass=1.0,
    max_x=2.4,
    max_theta=GYM_THETA_THRESHOLD,
)


class TestConstantsMatch:
    """Verify all physics constants match gymnasium."""

    def test_gravity(self):
        _, inner = _gym_env()
        assert CFG.gravity == inner.gravity

    def test_cart_mass(self):
        _, inner = _gym_env()
        assert CFG.cart_mass == inner.masscart

    def test_pole_mass(self):
        _, inner = _gym_env()
        assert CFG.pole_mass == inner.masspole

    def test_pole_length(self):
        _, inner = _gym_env()
        assert CFG.pole_length == inner.length

    def test_total_mass(self):
        _, inner = _gym_env()
        assert CFG.total_mass == inner.total_mass

    def test_force_mag(self):
        _, inner = _gym_env()
        assert CFG.force_mag == inner.force_mag

    def test_tau(self):
        _, inner = _gym_env()
        assert CFG.tau == inner.tau

    def test_x_threshold(self):
        _, inner = _gym_env()
        assert CFG.max_x == inner.x_threshold

    def test_theta_threshold(self):
        _, inner = _gym_env()
        assert abs(CFG.max_theta - inner.theta_threshold_radians) < 1e-10


class TestAccelerationParity:
    """Same state + action → identical temp, thetaacc, xacc."""

    @pytest.mark.parametrize("x, x_dot, theta, theta_dot, action", [
        (0.0, 0.0, 0.0, 0.0, 1),
        (0.0, 0.0, 0.0, 0.0, 0),
        (0.5, -0.3, 0.1, 0.2, 1),
        (-1.0, 0.5, -0.05, -0.1, 0),
        (0.0, 0.0, 0.15, 1.0, 1),
    ])
    def test_accelerations(self, x, x_dot, theta, theta_dot, action):
        """Compute accelerations manually for both and compare."""
        force = 10.0 if action == 1 else -10.0
        costheta = math.cos(theta)
        sintheta = math.sin(theta)

        # Gymnasium formula
        polemass_length = 0.1 * 0.5  # masspole * length
        total_mass = 1.1
        gravity = 9.8
        length = 0.5

        gym_temp = (force + polemass_length * theta_dot ** 2 * sintheta) / total_mass
        gym_thetaacc = (gravity * sintheta - costheta * gym_temp) / (
            length * (4.0 / 3.0 - 0.1 * costheta ** 2 / total_mass)
        )
        gym_xacc = gym_temp - polemass_length * gym_thetaacc * costheta / total_mass

        # Our formula (via step, extract accelerations from velocity change)
        state = _make_state(x, x_dot, theta, theta_dot)
        s1 = step(CFG, state, jnp.int32(action))

        our_xacc = (float(s1.state[1]) - x_dot) / CFG.tau
        our_thetaacc = (float(s1.state[3]) - theta_dot) / CFG.tau

        assert abs(our_xacc - gym_xacc) < 1e-4, f"xacc: ours={our_xacc}, gym={gym_xacc}"
        assert abs(our_thetaacc - gym_thetaacc) < 1e-4, f"thetaacc: ours={our_thetaacc}, gym={gym_thetaacc}"


class TestStepParity:
    """Full state after one step matches gymnasium (semi-implicit Euler)."""

    @pytest.mark.parametrize("init_state, action", [
        ((0.0, 0.0, 0.0, 0.0), 1),
        ((0.0, 0.0, 0.0, 0.0), 0),
        ((0.5, -0.3, 0.1, 0.2), 1),
        ((-1.0, 0.5, -0.05, -0.1), 0),
    ])
    def test_single_step(self, init_state, action):
        env, inner = _gym_env()
        env.reset()

        # Force gymnasium into our initial state
        inner.state = list(init_state)

        gym_obs, _, gym_terminated, gym_truncated, _ = env.step(action)

        # Our step
        our_state = _make_state(*init_state)
        our_s1 = step(CFG, our_state, jnp.int32(action))

        for i, name in enumerate(["x", "x_dot", "theta", "theta_dot"]):
            ours = float(our_s1.state[i])
            theirs = float(gym_obs[i])
            assert abs(ours - theirs) < 1e-5, (
                f"{name}: ours={ours}, gym={theirs}, diff={abs(ours - theirs)}"
            )


class TestMultiStepTrajectory:
    """50 steps with deterministic actions — error must not accumulate."""

    def test_trajectory(self):
        env, inner = _gym_env()
        env.reset()

        init = (0.0, 0.0, 0.05, 0.0)
        inner.state = list(init)
        our_state = _make_state(*init)

        # Deterministic action pattern: alternate push right/left
        for t in range(50):
            action = t % 2

            gym_obs, _, gym_terminated, gym_truncated, _ = env.step(action)
            our_state = step(CFG, our_state, jnp.int32(action))

            if gym_terminated or gym_truncated:
                # Both should terminate at the same step
                assert bool(our_state.done), f"Gym terminated at step {t+1} but ours didn't"
                break

            for i, name in enumerate(["x", "x_dot", "theta", "theta_dot"]):
                ours = float(our_state.state[i])
                theirs = float(gym_obs[i])
                assert abs(ours - theirs) < 1e-4, (
                    f"Step {t+1}, {name}: ours={ours}, gym={theirs}, diff={abs(ours - theirs)}"
                )


class TestTerminationParity:
    """Both terminate at the same boundaries."""

    def test_x_boundary(self):
        """Cart past x_threshold → both terminate."""
        env, inner = _gym_env()
        env.reset()

        # Place cart just inside boundary, moving fast toward it
        init = (2.35, 2.0, 0.0, 0.0)
        inner.state = list(init)
        our_state = _make_state(*init)

        # Push right to cross boundary
        _, _, gym_terminated, _, _ = env.step(1)
        our_s1 = step(CFG, our_state, jnp.int32(1))

        assert gym_terminated == bool(our_s1.done), (
            f"x boundary: gym_terminated={gym_terminated}, ours={bool(our_s1.done)}"
        )

    def test_theta_boundary(self):
        """Pole past theta_threshold → both terminate."""
        env, inner = _gym_env()
        env.reset()

        # Place pole near angle limit with angular velocity
        init = (0.0, 0.0, 0.20, 0.5)
        inner.state = list(init)
        our_state = _make_state(*init)

        _, _, gym_terminated, _, _ = env.step(1)
        our_s1 = step(CFG, our_state, jnp.int32(1))

        assert gym_terminated == bool(our_s1.done), (
            f"theta boundary: gym_terminated={gym_terminated}, ours={bool(our_s1.done)}"
        )
