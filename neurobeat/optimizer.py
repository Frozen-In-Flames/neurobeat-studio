"""Plugin-cluster optimization (claim 7).

One interface, two solvers. The default is a local classical simulated
annealing optimizer, which always works. The Azure Quantum
ParallelTempering path is a documented stub behind a config flag: it is
never invoked by default, needs a subscription and spend, and raises
NotConfiguredError when asked for without configuration. No trial, no
spend, no account creation in v1.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

logger = logging.getLogger("neurobeat.optimizer")


class NotConfiguredError(RuntimeError):
    """Raised when a cloud solver is requested without configuration."""


def simulated_annealing(
    objective,
    bounds: list[tuple[float, float]],
    seed: int = 0,
    max_iterations: int = 2000,
    timeout_s: float = 5.0,
    start_temp: float = 1.0,
) -> dict:
    """Local classical simulated annealing.

    `objective` takes a list of floats and returns a float to minimize.
    `bounds` is one (low, high) pair per dimension. Returns the best
    point found, its value, the iteration count, and whether the run
    hit the timeout (in which case the best-so-far is kept, which is
    the optimizer-timeout negative control).
    """
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    current = np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=float)
    current_value = objective(list(current))
    best = current.copy()
    best_value = current_value
    start = time.monotonic()
    timed_out = False
    iterations = 0
    for i in range(max_iterations):
        iterations = i + 1
        if time.monotonic() - start > timeout_s:
            timed_out = True
            break
        temp = start_temp * (1.0 - i / max_iterations)
        candidate = current + rng.normal(0, 0.1 * (np.array([hi - lo for lo, hi in bounds])), size=dim)
        candidate = np.array(
            [min(max(c, lo), hi) for c, (lo, hi) in zip(candidate, bounds)]
        )
        value = objective(list(candidate))
        delta = value - current_value
        if delta < 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
            current, current_value = candidate, value
            if value < best_value:
                best, best_value = candidate.copy(), value
    return {
        "best_point": [float(x) for x in best],
        "best_value": float(best_value),
        "iterations": iterations,
        "timed_out": timed_out,
        "solver": "simulated-annealing-local",
    }


class AzureQuantumAdapter:
    """Stub for the Azure Quantum ParallelTempering solver.

    Wiring this to a real Azure Quantum workspace needs a subscription
    and spend, so it stays a stub in v1. It is never invoked by the
    default path, and calling it without configuration raises
    NotConfiguredError instead of silently spending anything.
    """

    def __init__(self, workspace: str | None = None):
        self.workspace = workspace

    def optimize(self, objective, bounds, **kwargs) -> dict:
        raise NotConfiguredError(
            "Azure Quantum adapter is a stub in v1: no workspace is "
            "configured and no cloud solver is ever invoked by default. "
            "Wire it only on Aries's word, with a subscription in place."
        )


def optimize_plugin_cluster(
    objective,
    bounds: list[tuple[float, float]],
    solver: str = "local",
    seed: int = 0,
    **kwargs,
) -> dict:
    """Optimize a plugin cluster's parameters behind one interface.

    solver="local" (default) runs simulated annealing on this machine.
    solver="azure" raises NotConfiguredError unless a workspace is
    configured, and is never the default.
    """
    if solver == "local":
        return simulated_annealing(objective, bounds, seed=seed, **kwargs)
    if solver == "azure":
        adapter = AzureQuantumAdapter(workspace=kwargs.get("workspace"))
        return adapter.optimize(objective, bounds, **kwargs)
    raise ValueError(f"unknown solver: {solver!r}")
