import numpy as np

from testprioritization.algorithms.greedy import greedy_order, rank_all


def test_greedy_returns_every_index_once():
    utility = np.array([0.9, 0.8, 0.2, 0.5])
    similarity = np.eye(4, dtype=float)
    order = rank_all(utility, similarity, beta=0.6)
    assert sorted(order) == [0, 1, 2, 3]
    assert len(set(order)) == 4


def test_greedy_penalises_duplicate_coverage():
    utility = np.array([0.9, 0.85, 0.8])
    similarity = np.array([
        [0.0, 0.9, 0.1],
        [0.9, 0.0, 0.0],
        [0.1, 0.0, 0.0],
    ])
    order = greedy_order([0, 1, 2], utility, similarity, beta=0.6)
    assert order[:2] == [0, 2]


def test_greedy_ties_are_deterministic():
    utility = np.array([0.5, 0.5])
    similarity = np.zeros((2, 2))
    assert greedy_order([0, 1], utility, similarity) == [0, 1]
