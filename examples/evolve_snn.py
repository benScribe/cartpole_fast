"""Full neuromorphic baseline: Izhikevich SNN + CMA-ES on CartPole.

Self-contained example — all SNN components are inlined (no devnca_jax dependency).

SNN architecture and encoding pipeline adapted from DevNCA (Gaskin, ALife 2025).
Neuron model: Izhikevich (2003) "Simple Model of Spiking Neurons".
Benchmark: Plank, Rizzo, White & Schuman (2024) "The Cart-Pole Application
           as a Benchmark for Neuromorphic Computing".

Usage: uv run --with "evosax Pillow" python examples/evolve_snn.py
"""

from __future__ import annotations

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
from evosax.algorithms import CMA_ES

import cartpole_fast as cp


# ============================================================================
# SNN Types
# ============================================================================

class NeuronState(NamedTuple):
    v: jnp.ndarray       # membrane potential [neurons]
    u: jnp.ndarray       # recovery variable [neurons]
    traces: jnp.ndarray  # spike traces [neurons]


class NeuronParams(NamedTuple):
    a: jnp.ndarray  # [neurons]
    b: jnp.ndarray  # [neurons]
    c: jnp.ndarray  # [neurons]
    d: jnp.ndarray  # [neurons]


# ============================================================================
# Izhikevich Neuron Dynamics
# ============================================================================

def izhikevich_step(
    state: NeuronState,
    I: jnp.ndarray,
    params: NeuronParams,
    trace_decay: float = 0.95,
    dt: float = 1.0,
) -> tuple[NeuronState, jnp.ndarray]:
    """Single timestep: dv = dt*(0.04v² + 5v + 140 - u + I), du = dt*a(bv - u).

    Spike threshold: v >= 30 → reset to c, u += d.
    """
    v, u, traces = state.v, state.u, state.traces

    dv = dt * (0.04 * v ** 2 + 5.0 * v + 140.0 - u + I)
    du = dt * params.a * (params.b * v - u)

    v_new = v + dv
    u_new = u + du

    spikes = (v_new >= 30.0).astype(jnp.float32)
    v_reset = jnp.where(spikes, params.c, v_new)
    u_reset = jnp.where(spikes, u_new + params.d, u_new)
    traces_new = trace_decay * traces + spikes

    return NeuronState(v_reset, u_reset, traces_new), spikes


# ============================================================================
# Layer Construction
# ============================================================================

def make_layer_params(n_neurons: int, layer_type: str, exc_ratio: float = 0.8) -> NeuronParams:
    """Create per-neuron Izhikevich parameters.

    RS (excitatory): a=0.02, b=0.2, c=-65, d=8
    FS (inhibitory): a=0.1,  b=0.25, c=-65, d=2
    """
    if layer_type in ("input", "output"):
        return NeuronParams(
            a=jnp.full(n_neurons, 0.02),
            b=jnp.full(n_neurons, 0.2),
            c=jnp.full(n_neurons, -65.0),
            d=jnp.full(n_neurons, 8.0),
        )

    # Hidden: 80/20 E/I split
    n_exc = int(n_neurons * exc_ratio)
    n_inh = n_neurons - n_exc
    return NeuronParams(
        a=jnp.concatenate([jnp.full(n_exc, 0.02), jnp.full(n_inh, 0.1)]),
        b=jnp.concatenate([jnp.full(n_exc, 0.2), jnp.full(n_inh, 0.25)]),
        c=jnp.full(n_neurons, -65.0),
        d=jnp.concatenate([jnp.full(n_exc, 8.0), jnp.full(n_inh, 2.0)]),
    )


def make_all_layer_params(architecture: list[int], exc_ratio: float = 0.8) -> tuple[NeuronParams, ...]:
    params = []
    for i, n in enumerate(architecture):
        if i == 0:
            params.append(make_layer_params(n, "input", exc_ratio))
        elif i == len(architecture) - 1:
            params.append(make_layer_params(n, "output", exc_ratio))
        else:
            params.append(make_layer_params(n, "hidden", exc_ratio))
    return tuple(params)


def init_neuron_states(layer_params: tuple[NeuronParams, ...]) -> tuple[NeuronState, ...]:
    """Fresh states: v=-65, u=b*v_init (b-dependent!), traces=0."""
    v_init = -65.0
    return tuple(
        NeuronState(
            v=jnp.full_like(p.b, v_init),
            u=p.b * v_init,
            traces=jnp.zeros_like(p.b),
        )
        for p in layer_params
    )


# ============================================================================
# SNN Forward Pass
# ============================================================================

def snn_forward(
    layer_states: tuple[NeuronState, ...],
    weights: tuple[jnp.ndarray, ...],
    input_spikes: jnp.ndarray,
    layer_params: tuple[NeuronParams, ...],
    T: int,
    trace_decay: float = 0.95,
    dt: float = 1.0,
) -> tuple[jnp.ndarray, tuple[NeuronState, ...]]:
    """Forward pass: scan over T timesteps, layer-by-layer propagation.

    Returns (output_spike_counts [n_output], final_layer_states).
    """
    n_connections = len(weights)
    n_output = layer_states[-1].v.shape[0]
    output_counts = jnp.zeros(n_output)

    def scan_step(carry, input_t):
        states, weights, output_counts = carry

        input_traces = trace_decay * states[0].traces + input_t
        new_states = [NeuronState(states[0].v, states[0].u, input_traces)]

        activity = input_t
        for l in range(n_connections):
            I = activity @ weights[l]
            new_state, spikes = izhikevich_step(
                states[l + 1], I, layer_params[l + 1], trace_decay, dt,
            )
            new_states.append(new_state)
            activity = spikes

        output_counts = output_counts + activity
        return (tuple(new_states), weights, output_counts), None

    (final_states, _, final_counts), _ = jax.lax.scan(
        scan_step, (layer_states, weights, output_counts), input_spikes,
    )
    return final_counts, final_states


# ============================================================================
# Weight Decoding (genotype → weight matrices)
# ============================================================================

def decode_direct_weights(
    genotype: jnp.ndarray,
    architecture: list[int],
    exc_ratio: float = 0.8,
    scale_exc: float = 5.0,
    scale_inh: float = 2.5,
) -> tuple[jnp.ndarray, ...]:
    """Decode flat genotype → weight matrices via sigmoid.

    Excitatory: scale_exc * sigmoid(raw) → [0, 5.0]
    Inhibitory: -scale_inh * sigmoid(raw) → [-2.5, 0]
    """
    n_layers = len(architecture)
    weights = []
    idx = 0

    for l in range(n_layers - 1):
        n_in, n_out = architecture[l], architecture[l + 1]
        n_w = n_in * n_out
        raw = genotype[idx : idx + n_w].reshape(n_in, n_out)
        idx += n_w

        is_last = l == n_layers - 2
        if not is_last:
            w = scale_exc * jax.nn.sigmoid(raw)
        else:
            n_exc = int(n_in * exc_ratio)
            w_exc = scale_exc * jax.nn.sigmoid(raw[:n_exc])
            w_inh = -scale_inh * jax.nn.sigmoid(raw[n_exc:])
            w = jnp.concatenate([w_exc, w_inh], axis=0)

        weights.append(w)

    return tuple(weights)


def genome_length(architecture: list[int]) -> int:
    return sum(architecture[i] * architecture[i + 1] for i in range(len(architecture) - 1))


# ============================================================================
# Configuration
# ============================================================================

# SNN architecture: 4 obs × 4 bins = 16 input, 10 hidden, 2 output
ARCHITECTURE = [16, 10, 2]
EXC_RATIO = 0.8
SCALE_EXC = 5.0
SCALE_INH = 2.5

# Simulation
T = 20              # timesteps per env step
DT = 1.0            # Izhikevich dt
TRACE_DECAY = 0.95

# Encoding: Spike-FF-4 with raw-first-then-normalize order
OBS_MAX = jnp.array([2.4, 5.0, 0.2094, 5.0])
MAX_SPIKES = 20.0

# Evolution
POP_SIZE = 200
N_TRIALS = 20
N_GENERATIONS = 50
MAX_STEPS = 10000


# ============================================================================
# Main
# ============================================================================

def main():
    config = cp.make_config("EASY", max_steps=MAX_STEPS)
    layer_params = make_all_layer_params(ARCHITECTURE, EXC_RATIO)
    genome_len = genome_length(ARCHITECTURE)

    print(f"Architecture: {ARCHITECTURE}")
    print(f"Genome length: {genome_len}")
    print(f"Pop size: {POP_SIZE}, Trials: {N_TRIALS}, Generations: {N_GENERATIONS}")

    # Build JIT-compiled evaluation
    def eval_single(genotype, key):
        """Evaluate one genotype on one trial."""
        weights = decode_direct_weights(genotype, ARCHITECTURE, EXC_RATIO, SCALE_EXC, SCALE_INH)
        fresh_states = init_neuron_states(layer_params)

        def policy_fn(env_state, policy_key):
            # Reset neuron states each env step (stateless mode)
            states = init_neuron_states(layer_params)

            # Encode: bin on RAW obs, then normalize
            enc_key = policy_key
            input_spikes = cp.encode_spike_ff4_raw(env_state.obs, T, MAX_SPIKES, OBS_MAX, enc_key)

            # Forward
            output_counts, _ = snn_forward(states, weights, input_spikes, layer_params, T, TRACE_DECAY, DT)

            # Decode: vote
            return cp.decode_vote(output_counts, T)

        final_state, _ = cp.rollout_episode(config, policy_fn, key)
        return cp.compute_fitness(config, final_state)

    def eval_individual(genotype, key):
        trial_keys = jax.random.split(key, N_TRIALS)
        fitnesses = jax.vmap(lambda k: eval_single(genotype, k))(trial_keys)
        return jnp.mean(fitnesses)

    def eval_population(genotypes, key):
        pop_keys = jax.random.split(key, POP_SIZE)
        return jax.vmap(eval_individual)(genotypes, pop_keys)

    eval_population_jit = jax.jit(eval_population)

    # CMA-ES setup
    solution = jnp.zeros(genome_len)
    es = CMA_ES(population_size=POP_SIZE, solution=solution)
    params = es.default_params
    key = jax.random.PRNGKey(0)
    key, init_key = jax.random.split(key)
    state = es.init(init_key, solution, params)

    best_genome = None
    best_fitness = -float("inf")

    print(f"\nStarting evolution...")

    for gen in range(N_GENERATIONS):
        t0 = time.time()

        # Ask
        key, ask_key = jax.random.split(key)
        population, state = es.ask(ask_key, state, params)

        # Evaluate
        key, eval_key = jax.random.split(key)
        fitness = eval_population_jit(population, eval_key)
        fitness.block_until_ready()

        # Tell (negate for minimization)
        key, tell_key = jax.random.split(key)
        state, metrics = es.tell(tell_key, population, -fitness, state, params)

        gen_time = time.time() - t0
        gen_best = float(jnp.max(fitness))
        gen_mean = float(jnp.mean(fitness))

        if gen_best > best_fitness:
            best_fitness = gen_best
            best_idx = int(jnp.argmax(fitness))
            best_genome = population[best_idx]

        print(f"Gen {gen:4d} | best: {gen_best:8.1f} | mean: {gen_mean:8.1f} | time: {gen_time:.1f}s")

    # Save best genome
    jnp.save("best_genome.npy", best_genome)
    print(f"\nBest fitness: {best_fitness:.1f}")
    print("Saved best_genome.npy")

    # Render best agent
    print("Rendering best agent...")
    weights = decode_direct_weights(best_genome, ARCHITECTURE, EXC_RATIO, SCALE_EXC, SCALE_INH)

    def best_policy(env_state, policy_key):
        states = init_neuron_states(layer_params)
        input_spikes = cp.encode_spike_ff4_raw(env_state.obs, T, MAX_SPIKES, OBS_MAX, policy_key)
        output_counts, _ = snn_forward(states, weights, input_spikes, layer_params, T, TRACE_DECAY, DT)
        return cp.decode_vote(output_counts, T)

    render_key = jax.random.PRNGKey(99)
    _, _, trajectory = cp.rollout_episode_with_trajectory(config, best_policy, render_key)

    render_cfg = cp.RenderConfig(width=600, height=400, fps=50, frame_skip=2)
    path = cp.render_episode_gif(trajectory, config, "best_snn_cartpole.gif", render_cfg)
    print(f"Saved GIF to {path}")


if __name__ == "__main__":
    main()
