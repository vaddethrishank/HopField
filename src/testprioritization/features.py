"""Feature calculation shared by greedy and Hopfield methods."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .data import TestCase


@dataclass(frozen=True)
class FeatureSet:
    test_ids: tuple[str, ...]
    relevance: np.ndarray
    normalised_cost: np.ndarray
    utility: np.ndarray
    similarity: np.ndarray


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Return intersection/union; two empty coverage sets have similarity 0."""
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def compute_features(
    tests: list[TestCase],
    changed_files: set[str],
    alpha: float = 0.4,
) -> FeatureSet:
    """Calculate relevance, min-max cost, utility and pairwise Jaccard similarity."""
    if not tests:
        raise ValueError("At least one test is required")
    if not changed_files:
        raise ValueError("At least one changed production file is required")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")

    changed = {value.replace("\\", "/") for value in changed_files}
    relevance = np.array([
        len(test.covered_files & changed) / len(changed)
        for test in tests
    ], dtype=float)

    durations = np.array([test.duration_seconds for test in tests], dtype=float)
    duration_range = float(durations.max() - durations.min())
    if duration_range == 0:
        normalised_cost = np.zeros_like(durations)
    else:
        normalised_cost = (durations - durations.min()) / duration_range

    utility = relevance - alpha * normalised_cost

    count = len(tests)
    similarity = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(i + 1, count):
            score = jaccard_similarity(tests[i].covered_files, tests[j].covered_files)
            similarity[i, j] = score
            similarity[j, i] = score

    return FeatureSet(
        test_ids=tuple(test.test_id for test in tests),
        relevance=relevance,
        normalised_cost=normalised_cost,
        utility=utility,
        similarity=similarity,
    )
