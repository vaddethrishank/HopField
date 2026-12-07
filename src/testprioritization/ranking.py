"""Build complete original, greedy and Hopfield-based test orders."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .data import TestCase
from .features import FeatureSet
from .algorithms.greedy import greedy_order, rank_all
from .algorithms.hopfield import HopfieldResult, select_early_group


@dataclass(frozen=True)
class RankingOutput:
    method: str
    ordered_indices: tuple[int, ...]
    early_group_indices: tuple[int, ...]
    hopfield_result: HopfieldResult | None = None


def rank_original(tests: list[TestCase]) -> RankingOutput:
    order = tuple(sorted(range(len(tests)), key=lambda i: tests[i].original_order))
    return RankingOutput("original", order, tuple())


def rank_greedy(features: FeatureSet, beta: float = 0.6) -> RankingOutput:
    order = tuple(rank_all(features.utility, features.similarity, beta))
    return RankingOutput("greedy", order, tuple(order[:min(3, len(order))]))


def rank_hopfield(
    features: FeatureSet,
    beta: float = 0.6,
    k: int = 3,
    shortlist_size: int = 6,
    cardinality_penalty: float = 1.3,
    restarts: int = 20,
    max_sweeps: int = 50,
    seed: int = 42,
) -> RankingOutput:
    n = len(features.test_ids)
    if not 0 < k <= n:
        raise ValueError("k must be between 1 and the number of tests")
    pool_size = min(max(shortlist_size, k), n)
    # Candidate pool is selected using allowed ranking inputs only.
    candidates = sorted(range(n), key=lambda i: (-float(features.utility[i]), i))[:pool_size]
    local_result = select_early_group(
        features.utility[candidates],
        features.similarity[np.ix_(candidates, candidates)],
        k=k,
        beta=beta,
        cardinality_penalty=cardinality_penalty,
        restarts=restarts,
        max_sweeps=max_sweeps,
        seed=seed,
    )
    selected_absolute = [candidates[i] for i in local_result.selected_local_indices]
    # Greedily order the Hopfield-selected group, then complete the remaining suite.
    first_group = greedy_order(selected_absolute, features.utility, features.similarity, beta)
    remaining = [i for i in range(n) if i not in set(first_group)]
    tail = greedy_order(
        remaining, features.utility, features.similarity, beta,
        already_selected=first_group,
    )
    complete_order = tuple(first_group + tail)
    result = HopfieldResult(
        selected_local_indices=local_result.selected_local_indices,
        final_energy=local_result.final_energy,
        weights=local_result.weights,
        biases=local_result.biases,
        energy_history=local_result.energy_history,
        candidate_indices=tuple(candidates),
        feasible=local_result.feasible,
    )
    return RankingOutput("hopfield", complete_order, tuple(first_group), result)
