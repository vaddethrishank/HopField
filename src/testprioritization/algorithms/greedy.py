"""Deterministic cost- and coverage-diversity-aware greedy ordering."""
from __future__ import annotations

import numpy as np


def greedy_order(
    candidate_indices: list[int],
    utility: np.ndarray,
    similarity: np.ndarray,
    beta: float = 0.6,
    already_selected: list[int] | None = None,
) -> list[int]:
    """Order candidates, penalising similarity with the selected prefix.

    Indices refer to positions in the original feature arrays. Ties are broken
    by original index to keep output reproducible.
    """
    if beta < 0:
        raise ValueError("beta must be non-negative")
    chosen = list(already_selected or [])
    remaining = list(dict.fromkeys(candidate_indices))
    if set(remaining) & set(chosen):
        raise ValueError("candidate_indices cannot contain already-selected indices")

    result: list[int] = []
    while remaining:
        scored: list[tuple[float, int]] = []
        for index in remaining:
            redundancy = sum(float(similarity[index, prior]) for prior in chosen)
            score = float(utility[index]) - beta * redundancy
            scored.append((score, index))
        # Highest score wins; lower original index is the deterministic tie-break.
        best = min(scored, key=lambda pair: (-pair[0], pair[1]))[1]
        result.append(best)
        chosen.append(best)
        remaining.remove(best)
    return result


def rank_all(utility: np.ndarray, similarity: np.ndarray, beta: float = 0.6) -> list[int]:
    """Return a complete greedy order for all tests."""
    return greedy_order(list(range(len(utility))), utility, similarity, beta)
