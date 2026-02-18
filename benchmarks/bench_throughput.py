"""cartpole_fast throughput benchmark.

Three scenarios with random policy, compared against gymnasium (vectorized):
  A. Single-env sequential steps (10,000 steps via lax.scan)
  B. Batched parallel rollouts (vmap over N envs)
  C. Population evaluation (pop=200, trials=20 = 4,000 rollouts)

Gymnasium uses SyncVectorEnv (make_vec) for fair vectorized comparison.

Usage:
  uv run --with gymnasium benchmarks/bench_throughput.py
  uv run --with gymnasium benchmarks/bench_throughput.py --max-envs 10000
  python benchmarks/bench_throughput.py   # inside Modal container
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp

import cartpole_fast as cf

ALL_BATCH_SIZES = [1, 10, 100, 1_000, 10_000, 100_000]


# ---------------------------------------------------------------------------
# Benchmarking helpers
# ---------------------------------------------------------------------------

def _bench_jax(fn, n_iter: int = 10) -> float:
    """Time a JAX function: 1 warmup, n_iter timed, return median seconds."""
    result = fn()
    jax.tree.map(lambda x: x.block_until_ready(), result)

    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        result = fn()
        jax.tree.map(lambda x: x.block_until_ready(), result)
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def _bench_python(fn, n_iter: int = 10) -> float:
    """Time a pure-Python function: 1 warmup, n_iter timed, return median seconds."""
    fn()  # warmup
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def _device_label() -> str:
    """Human-readable device string for output header."""
    device = jax.devices()[0]
    kind = getattr(device, "device_kind", "")
    if kind:
        return f"{device.platform.upper()} ({kind})"
    return f"{device.platform.upper()} ({device})"


# ---------------------------------------------------------------------------
# Gymnasium baseline helpers (using vectorized envs)
# ---------------------------------------------------------------------------

def _gym_sequential_steps(n_steps: int) -> None:
    """Run n_steps in a single gymnasium CartPole."""
    import gymnasium as gym
    env = gym.make("CartPole-v1")
    env.reset(seed=0)
    for _ in range(n_steps):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    env.close()


def _gym_vectorized_rollout(n_envs: int, n_steps: int) -> None:
    """Run n_envs x n_steps using gymnasium SyncVectorEnv."""
    import gymnasium as gym
    envs = gym.make_vec("CartPole-v1", num_envs=n_envs, vectorization_mode="sync")
    envs.reset(seed=0)
    for _ in range(n_steps):
        actions = envs.action_space.sample()
        envs.step(actions)  # auto-resets terminated envs
    envs.close()


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------

def _config_with_steps(config: cf.CartPoleConfig, n_steps: int) -> cf.CartPoleConfig:
    """Return config with overridden max_steps."""
    return replace(config, max_steps=n_steps)


# ---------------------------------------------------------------------------
# cartpole_fast benchmark functions
# ---------------------------------------------------------------------------

def _random_policy(env_state: cf.CartPoleState, key: jnp.ndarray) -> jnp.ndarray:
    return jax.random.randint(key, (), 0, 2)


def bench_a_sequential(config: cf.CartPoleConfig, n_steps: int = 10_000, n_iter: int = 10) -> dict:
    """A. Single-env sequential steps."""
    key = jax.random.key(0)
    scan_config = _config_with_steps(config, n_steps)

    @jax.jit
    def jax_run():
        return cf.rollout_episode(scan_config, _random_policy, key)

    jax_secs = _bench_jax(jax_run, n_iter)
    jax_steps_sec = n_steps / jax_secs

    gym_secs = _bench_python(lambda: _gym_sequential_steps(n_steps), n_iter)
    gym_steps_sec = n_steps / gym_secs

    return {
        "scenario": "A. Single-env sequential",
        "n_steps": n_steps,
        "jax_ms": jax_secs * 1000,
        "jax_steps_sec": jax_steps_sec,
        "gym_ms": gym_secs * 1000,
        "gym_steps_sec": gym_steps_sec,
        "speedup": gym_secs / jax_secs,
    }


def bench_b_batched(
    config: cf.CartPoleConfig,
    n_steps: int = 1_000,
    n_iter: int = 10,
    max_envs: int = 100_000,
) -> list[dict]:
    """B. Batched parallel rollouts using vectorized gymnasium."""
    key = jax.random.key(42)
    rollout_config = _config_with_steps(config, n_steps)
    results = []
    batch_sizes = [n for n in ALL_BATCH_SIZES if n <= max_envs]

    for n_envs in batch_sizes:
        print(f"  N={n_envs:>7,}...", end=" ", flush=True)
        keys = jax.device_put(jax.random.split(key, n_envs))

        @jax.jit
        def jax_batched(keys=keys):
            def single(k):
                return cf.rollout_episode(rollout_config, _random_policy, k)
            return jax.vmap(single)(keys)

        # OOM-safe: if vmap fails at this size, skip all larger sizes
        try:
            jax_secs = _bench_jax(jax_batched, n_iter)
        except (RuntimeError, Exception) as e:
            if "out of memory" in str(e).lower() or "resource" in str(e).lower():
                print(f"OOM at N={n_envs:,}, skipping larger sizes")
                break
            raise

        total_steps = n_envs * n_steps
        jax_steps_sec = total_steps / jax_secs

        # Gymnasium vectorized: run up to 1,000 envs, extrapolate beyond
        gym_secs = None
        gym_steps_sec = None
        gym_extrapolated = False
        if n_envs <= 1_000:
            gym_n_iter = n_iter if n_envs <= 100 else 3
            gym_secs = _bench_python(
                lambda ne=n_envs: _gym_vectorized_rollout(ne, n_steps), gym_n_iter
            )
            gym_steps_sec = total_steps / gym_secs
        else:
            # Extrapolate from N=1,000 (gymnasium SyncVectorEnv scales ~linearly)
            prev = next((r for r in results if r["n_envs"] == 1_000), None)
            if prev and prev["gym_ms"] is not None:
                gym_secs = prev["gym_ms"] / 1000 * (n_envs / 1_000)
                gym_steps_sec = total_steps / gym_secs
                gym_extrapolated = True

        speedup = gym_secs / jax_secs if gym_secs else None
        print(f"jax={jax_secs*1000:.1f}ms", end="")
        if gym_secs:
            print(f"  gym={gym_secs*1000:.1f}ms  {speedup:.0f}x")
        else:
            print()

        results.append({
            "n_envs": n_envs,
            "total_steps": total_steps,
            "jax_ms": jax_secs * 1000,
            "jax_steps_sec": jax_steps_sec,
            "gym_ms": gym_secs * 1000 if gym_secs else None,
            "gym_steps_sec": gym_steps_sec,
            "gym_extrapolated": gym_extrapolated,
            "speedup": speedup,
        })

    return results


def bench_c_population(
    config: cf.CartPoleConfig,
    pop_size: int = 200,
    n_trials: int = 20,
    n_steps: int = 1_000,
    n_iter: int = 10,
) -> dict:
    """C. Population evaluation (the real use case)."""
    key = jax.random.key(99)
    total_rollouts = pop_size * n_trials
    total_steps = total_rollouts * n_steps

    rollout_config = _config_with_steps(config, n_steps)
    keys = jax.device_put(jax.random.split(key, total_rollouts))

    @jax.jit
    def jax_pop_eval(keys=keys):
        def single(k):
            return cf.rollout_episode(rollout_config, _random_policy, k)
        return jax.vmap(single)(keys)

    jax_secs = _bench_jax(jax_pop_eval, n_iter)
    jax_secs_per_1m = jax_secs / (total_steps / 1_000_000)

    # Gymnasium vectorized: 4000 envs x 1000 steps (1 warmup + 2 timed)
    def gym_pop():
        _gym_vectorized_rollout(total_rollouts, n_steps)

    gym_secs = _bench_python(gym_pop, n_iter=2)
    gym_secs_per_1m = gym_secs / (total_steps / 1_000_000)

    return {
        "scenario": "C. Population eval",
        "pop_size": pop_size,
        "n_trials": n_trials,
        "total_rollouts": total_rollouts,
        "n_steps": n_steps,
        "total_steps": total_steps,
        "jax_secs": jax_secs,
        "jax_secs_per_1m": jax_secs_per_1m,
        "gym_secs": gym_secs,
        "gym_secs_per_1m": gym_secs_per_1m,
        "speedup": gym_secs / jax_secs,
    }


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _fmt_steps_sec(s: float) -> str:
    if s >= 1e9:
        return f"{s / 1e9:.1f}B"
    if s >= 1e6:
        return f"{s / 1e6:.1f}M"
    if s >= 1e3:
        return f"{s / 1e3:.1f}K"
    return f"{s:.0f}"


def format_results(result_a: dict, results_b: list[dict], result_c: dict) -> str:
    lines = []
    lines.append(f"cartpole_fast Benchmark — {_device_label()}")
    lines.append("=" * 60)
    lines.append("")

    # A
    a = result_a
    lines.append(f"A. Single-env ({a['n_steps']:,} steps)")
    lines.append(f"  cartpole_fast:  {a['jax_ms']:.1f} ms   ({_fmt_steps_sec(a['jax_steps_sec'])} steps/sec)")
    lines.append(f"  gymnasium:      {a['gym_ms']:.1f} ms   ({_fmt_steps_sec(a['gym_steps_sec'])} steps/sec)")
    lines.append(f"  Speedup: {a['speedup']:.1f}x")
    lines.append("")

    # B
    if results_b:
        n_steps_per = results_b[0]["total_steps"] // max(results_b[0]["n_envs"], 1)
        lines.append(f"B. Batched rollouts ({n_steps_per:,} steps/env)")
        lines.append(f"  {'N envs':>9s} | {'cartpole_fast':>13s} | {'gymnasium':>13s} | {'Speedup':>7s}")
        lines.append(f"  {'-' * 9}-+-{'-' * 13}-+-{'-' * 13}-+-{'-' * 7}")
        for r in results_b:
            n = f"{r['n_envs']:>9,}"
            jms = f"{r['jax_ms']:.1f} ms"
            if r["gym_ms"] is not None:
                prefix = "(ext) " if r.get("gym_extrapolated") else ""
                gms = f"{prefix}{r['gym_ms']:.1f} ms"
            else:
                gms = "-"
            sp = f"{r['speedup']:.1f}x" if r["speedup"] else "-"
            lines.append(f"  {n} | {jms:>13s} | {gms:>13s} | {sp:>7s}")
        lines.append("")

    # C
    c = result_c
    lines.append(f"C. Population eval (pop={c['pop_size']}, trials={c['n_trials']}, "
                 f"{c['total_rollouts']:,} rollouts x {c['n_steps']:,} steps)")
    lines.append(f"  cartpole_fast:  {c['jax_secs']:.3f} s   ({c['jax_secs_per_1m']:.4f} secs/1M steps)")
    lines.append(f"  gymnasium:      {c['gym_secs']:.3f} s   ({c['gym_secs_per_1m']:.4f} secs/1M steps)")
    lines.append(f"  Speedup: {c['speedup']:.1f}x")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all(max_envs: int = 100_000) -> dict[str, Any]:
    """Run all benchmarks, return structured results + formatted text."""
    config = cf.make_config("easy")

    print(f"Device: {_device_label()}")
    print()

    print("Running benchmark A (single-env sequential)...")
    result_a = bench_a_sequential(config)

    print("Running benchmark B (batched rollouts)...")
    results_b = bench_b_batched(config, max_envs=max_envs)

    print("Running benchmark C (population eval)...")
    result_c = bench_c_population(config)

    text = format_results(result_a, results_b, result_c)

    return {
        "device": str(jax.devices()[0]),
        "a": result_a,
        "b": results_b,
        "c": result_c,
        "text": text,
    }


def main():
    parser = argparse.ArgumentParser(description="cartpole_fast throughput benchmark")
    parser.add_argument(
        "--max-envs",
        type=int,
        default=100_000,
        help="Maximum number of parallel envs for batch benchmark (default: 100000)",
    )
    args = parser.parse_args()

    results = run_all(max_envs=args.max_envs)
    print()
    print(results["text"])

    # Also dump JSON for programmatic use
    json_path = "benchmarks/results.json"
    try:
        def _convert(obj):
            if hasattr(obj, "item"):
                return obj.item()
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_convert(v) for v in obj]
            return obj

        with open(json_path, "w") as f:
            json.dump(_convert(results), f, indent=2)
        print(f"\nJSON results saved to {json_path}")
    except Exception as e:
        print(f"\nCould not save JSON: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
