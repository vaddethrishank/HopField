import numpy as np
import pytest

from testprioritization.algorithms.hopfield import (
    build_weights_and_biases,
    calculate_energy,
    exact_best_group,
    select_early_group,
)


def sample_features():
    utility = np.array([0.8, 0.7, 0.6, 0.2, 0.5, 0.3])
    similarity = np.array([
        [0, .9, .1, 0, .2, .3],
        [.9, 0, .1, 0, .2, .3],
        [.1, .1, 0, .2, .1, .5],
        [0, 0, .2, 0, 0, 0],
        [.2, .2, .1, 0, 0, .1],
        [.3, .3, .5, 0, .1, 0],
    ], dtype=float)
    return utility, similarity


def test_hopfield_weights_are_symmetric_with_zero_diagonal():
    utility, similarity = sample_features()
    weights, biases = build_weights_and_biases(utility, similarity, 3, .6, 1.3)
    assert np.allclose(weights, weights.T)
    assert np.allclose(np.diag(weights), 0)
    assert biases.shape == (6,)


def test_energy_matches_hopfield_weight_form():
    utility, similarity = sample_features()
    k, beta, penalty = 3, .6, 1.3
    weights, biases = build_weights_and_biases(utility, similarity, k, beta, penalty)
    state = np.array([1, 0, 1, 0, 1, 0])
    direct = calculate_energy(state, utility, similarity, k, beta, penalty)
    hopfield_form = -float(np.dot(biases, state))
    for i in range(len(state)):
        for j in range(i + 1, len(state)):
            hopfield_form -= weights[i, j] * state[i] * state[j]
    # The two forms differ only by the constant A*K^2.
    assert direct == pytest.approx(hopfield_form + penalty * k * k)


def test_select_returns_exactly_k_valid_indices_and_is_reproducible():
    utility, similarity = sample_features()
    first = select_early_group(utility, similarity, k=3, seed=12)
    second = select_early_group(utility, similarity, k=3, seed=12)
    assert len(first.selected_local_indices) == 3
    assert first.feasible
    assert first.selected_local_indices == second.selected_local_indices
    assert first.final_energy == pytest.approx(second.final_energy)


def test_energy_trace_never_increases():
    utility, similarity = sample_features()
    result = select_early_group(utility, similarity, k=3, seed=9)
    assert all(
        after <= before + 1e-8
        for before, after in zip(result.energy_history, result.energy_history[1:])
    )


def test_exact_enumeration_returns_three_tests():
    utility, similarity = sample_features()
    group, energy = exact_best_group(utility, similarity, 3)
    assert len(group) == 3
    assert np.isfinite(energy)
