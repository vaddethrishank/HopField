from pathlib import Path

import numpy as np
import pytest

from testprioritization.data import TestCase, load_tests_csv
from testprioritization.features import compute_features, jaccard_similarity


def make_test(test_id, duration, files, order=1):
    return TestCase(test_id, test_id, duration, frozenset(files), order, f"node::{test_id}")


def test_jaccard_similarity():
    assert jaccard_similarity(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(1 / 3)
    assert jaccard_similarity(frozenset(), frozenset()) == 0.0


def test_feature_calculations():
    tests = [make_test("A", 2, {"parser.py"}), make_test("B", 4, {"other.py"}, 2)]
    result = compute_features(tests, {"parser.py", "formatter.py"}, alpha=0.4)
    assert result.relevance.tolist() == pytest.approx([0.5, 0.0])
    assert result.normalised_cost.tolist() == pytest.approx([0.0, 1.0])
    assert result.utility.tolist() == pytest.approx([0.5, -0.4])
    assert result.similarity[0, 1] == 0.0


def test_equal_durations_normalise_to_zero():
    tests = [make_test("A", 2, {"parser.py"}), make_test("B", 2, {"formatter.py"}, 2)]
    result = compute_features(tests, {"parser.py"}, alpha=0.4)
    assert result.normalised_cost.tolist() == [0.0, 0.0]


def test_demo_csv_loads():
    root = Path(__file__).resolve().parents[2]
    tests = load_tests_csv(root / "data/demo/tests.csv")
    assert len(tests) == 8
    assert tests[0].test_id == "T1"
