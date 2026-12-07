"""Small binary Hopfield-style optimiser for selecting an early test group.

This is not supervised training. We construct weights from features and
optimise binary neuron states using asynchronous energy-decreasing updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class HopfieldResult:
    selected_local_indices: tuple[int, ...]
    final_energy: float
    weights: np.ndarray
    biases: np.ndarray
    energy_history: tuple[float, ...]
    candidate_indices: tuple[int, ...]
    feasible: bool


def calculate_energy(
    state: np.ndarray,
    utility: np.ndarray,
    similarity: np.ndarray,
    k: int,
    beta: float,
    cardinality_penalty: float,
) -> float:
    """Evaluate the project's binary energy function."""
    x = np.asarray(state, dtype=int)
    if not np.all((x == 0) | (x == 1)):
        raise ValueError("Hopfield states must contain only 0 and 1")
    reward = -float(np.dot(utility, x))
    overlap = 0.0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            overlap += float(similarity[i, j]) * int(x[i]) * int(x[j])
    size_penalty = cardinality_penalty * (int(x.sum()) - k) ** 2
    return reward + beta * overlap + size_penalty


def build_weights_and_biases(
    utility: np.ndarray,
    similarity: np.ndarray,
    k: int,
    beta: float,
    cardinality_penalty: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert the binary objective into symmetric Hopfield parameters.

    With E = -sum_i b_i*x_i - sum_{i<j} W_ij*x_i*x_j + constant:
      b_i = utility_i + A*(2K - 1)
      W_ij = -(beta*similarity_ij + 2A), i != j
      W_ii = 0
    """
    utility = np.asarray(utility, dtype=float)
    similarity = np.asarray(similarity, dtype=float)
    n = len(utility)
    if similarity.shape != (n, n):
        raise ValueError("Similarity matrix must be square and match utility length")
    if not 0 < k <= n:
        raise ValueError("k must be between 1 and the number of neurons")
    if beta < 0 or cardinality_penalty <= 0:
        raise ValueError("beta must be non-negative and cardinality_penalty positive")
    if not np.allclose(similarity, similarity.T, atol=1e-10):
        raise ValueError("Similarity matrix must be symmetric")

    weights = -(beta * similarity + 2.0 * cardinality_penalty)
    np.fill_diagonal(weights, 0.0)
    biases = utility + cardinality_penalty * (2 * k - 1)
    return weights, biases


def greedy_feasible_seed(
    utility: np.ndarray,
    similarity: np.ndarray,
    k: int,
    beta: float,
) -> np.ndarray:
    """Create a deterministic exactly-K seed using greedy marginal scores."""
    n = len(utility)
    state = np.zeros(n, dtype=int)
    selected: list[int] = []
    remaining = set(range(n))
    for _ in range(k):
        best = min(
            remaining,
            key=lambda i: (
                -(float(utility[i]) - beta * sum(float(similarity[i, j]) for j in selected)),
                i,
            ),
        )
        selected.append(best)
        remaining.remove(best)
    state[selected] = 1
    return state


def exact_best_group(
    utility: np.ndarray,
    similarity: np.ndarray,
    k: int,
    beta: float = 0.6,
    cardinality_penalty: float = 1.3,
) -> tuple[tuple[int, ...], float]:
    """Exhaustively find the minimum-energy K-group (for small pools only)."""
    n = len(utility)
    if not 0 < k <= n:
        raise ValueError("k must be between 1 and the number of candidates")
    if n > 20:
        raise ValueError("Exact enumeration is intended only for small pools (<=20)")
    best_group: tuple[int, ...] | None = None
    best_energy = float("inf")
    for group in combinations(range(n), k):
        state = np.zeros(n, dtype=int)
        state[list(group)] = 1
        energy = calculate_energy(state, utility, similarity, k, beta, cardinality_penalty)
        if energy < best_energy - 1e-12:
            best_group, best_energy = tuple(group), energy
    assert best_group is not None
    return best_group, best_energy


def select_early_group(
    utility: np.ndarray,
    similarity: np.ndarray,
    k: int = 3,
    beta: float = 0.6,
    cardinality_penalty: float = 1.3,
    restarts: int = 20,
    max_sweeps: int = 50,
    seed: int = 42,
) -> HopfieldResult:
    """Construct and optimise a binary Hopfield network.

    The greedy seed guarantees that a feasible exactly-K solution is available.
    Random restarts explore other basins of attraction. The best feasible state
    encountered is returned; this heuristic does not guarantee a global optimum.
    """
    utility = np.asarray(utility, dtype=float)
    similarity = np.asarray(similarity, dtype=float)
    n = len(utility)
    if n == 0:
        raise ValueError("At least one candidate neuron is required")
    if not 0 < k <= n:
        raise ValueError("k must be between 1 and candidate count")
    if restarts < 1 or max_sweeps < 1:
        raise ValueError("restarts and max_sweeps must be at least 1")

    weights, biases = build_weights_and_biases(
        utility, similarity, k, beta, cardinality_penalty
    )
    best_state = greedy_feasible_seed(utility, similarity, k, beta)
    best_energy = calculate_energy(
        best_state, utility, similarity, k, beta, cardinality_penalty
    )
    best_trace: tuple[float, ...] = (best_energy,)
    rng = np.random.default_rng(seed)

    for restart in range(restarts):
        if restart == 0:
            state = best_state.copy()
        else:
            state = rng.integers(0, 2, size=n, dtype=int)

        current_energy = calculate_energy(
            state, utility, similarity, k, beta, cardinality_penalty
        )
        trace = [current_energy]
        if int(state.sum()) == k and current_energy < best_energy - 1e-12:
            best_state, best_energy = state.copy(), current_energy
            best_trace = tuple(trace)

        for _ in range(max_sweeps):
            changed = False
            for neuron in rng.permutation(n):
                local_field = float(biases[neuron] + np.dot(weights[neuron], state))
                if local_field > 1e-12:
                    proposed = 1
                elif local_field < -1e-12:
                    proposed = 0
                else:
                    proposed = int(state[neuron])

                if proposed != state[neuron]:
                    state[neuron] = proposed
                    new_energy = calculate_energy(
                        state, utility, similarity, k, beta, cardinality_penalty
                    )
                    # A correct asynchronous update must not increase the energy.
                    if new_energy > current_energy + 1e-8:
                        raise RuntimeError("Hopfield update unexpectedly increased energy")
                    current_energy = new_energy
                    trace.append(current_energy)
                    changed = True

                    if int(state.sum()) == k and current_energy < best_energy - 1e-12:
                        best_state = state.copy()
                        best_energy = current_energy
                        best_trace = tuple(trace)

            if not changed:
                break

    selected = tuple(int(i) for i in np.flatnonzero(best_state))
    feasible = len(selected) == k
    return HopfieldResult(
        selected_local_indices=selected,
        final_energy=float(best_energy),
        weights=weights,
        biases=biases,
        energy_history=best_trace,
        candidate_indices=tuple(range(n)),
        feasible=feasible,
    )
