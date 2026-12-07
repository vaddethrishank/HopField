from pathlib import Path

from testprioritization.data import load_changed_files, load_tests_csv
from testprioritization.evaluation import estimate_first_target_failure, load_outcomes
from testprioritization.features import compute_features
from testprioritization.ranking import rank_greedy, rank_hopfield, rank_original


def load_demo():
    root = Path(__file__).resolve().parents[2]
    tests = load_tests_csv(root / "data/demo/tests.csv")
    changed = load_changed_files(root / "data/demo/changed_files.txt")
    return root, tests, compute_features(tests, changed)


def test_all_rankers_return_complete_orders():
    _, tests, features = load_demo()
    outputs = [
        rank_original(tests),
        rank_greedy(features),
        rank_hopfield(features, k=3, shortlist_size=6),
    ]
    for output in outputs:
        assert sorted(output.ordered_indices) == list(range(len(tests)))
        assert len(output.ordered_indices) == len(tests)


def test_outcome_is_loaded_only_by_evaluator():
    root, tests, _ = load_demo()
    outcomes = load_outcomes(root / "data/demo/outcomes_demo_only.csv")
    assert outcomes == {"T7": True}
    result = estimate_first_target_failure(
        [test.test_id for test in tests],
        {test.test_id: test for test in tests},
        outcomes,
    )
    assert result["first_target_failure_test"] == "T7"
