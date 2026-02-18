"""Run cartpole_fast benchmarks on Modal (L4 GPU + CPU in parallel).

Usage:
    modal run benchmarks/modal_bench.py
"""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("cartpole-fast-bench")

# Install JAX with CUDA, gymnasium, and the local cartpole_fast package
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "jax[cuda12]>=0.5.0",
        "gymnasium>=1.0.0",
    )
    .add_local_dir(
        str(Path(__file__).resolve().parent.parent / "src" / "cartpole_fast"),
        remote_path="/root/cartpole_fast",
    )
    .add_local_file(
        str(Path(__file__).resolve().parent / "bench_throughput.py"),
        remote_path="/root/bench_throughput.py",
    )
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "jax>=0.5.0",
        "gymnasium>=1.0.0",
    )
    .add_local_dir(
        str(Path(__file__).resolve().parent.parent / "src" / "cartpole_fast"),
        remote_path="/root/cartpole_fast",
    )
    .add_local_file(
        str(Path(__file__).resolve().parent / "bench_throughput.py"),
        remote_path="/root/bench_throughput.py",
    )
)


@app.function(image=image, gpu="l4", timeout=1800)
def bench_l4():
    """Run all benchmarks on L4 GPU."""
    import sys
    sys.path.insert(0, "/root")
    from bench_throughput import run_all
    return run_all()


@app.function(image=cpu_image, timeout=1800)
def bench_cpu():
    """Run all benchmarks on CPU."""
    import sys
    sys.path.insert(0, "/root")
    from bench_throughput import run_all
    return run_all()


@app.local_entrypoint()
def main():
    """Run benchmarks on L4 GPU and CPU in parallel, print combined results."""
    print("Launching benchmarks on Modal (L4 GPU + CPU)...\n")

    l4_handle = bench_l4.spawn()
    cpu_handle = bench_cpu.spawn()

    cpu_results = cpu_handle.get()
    print("CPU benchmark complete.")

    l4_results = l4_handle.get()
    print("L4 benchmark complete.\n")

    # Print both result tables
    print("=" * 60)
    print(l4_results["text"])
    print()
    print("=" * 60)
    print(cpu_results["text"])
