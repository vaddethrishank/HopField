"""Evaluation helpers. Outcome labels are read here, never by rankers."""
from __future__ import annotations

import csv
from pathlib import Path

from .data import TestCase


def load_outcomes(path: str | Path) -> dict[str, bool]:
    """Load evaluation-only target-failure labels from a separate file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Outcome file not found: {file_path}")
    outcomes: dict[str, bool] = {}
    with file_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"test_id", "target_failure"}.issubset(reader.fieldnames or []):
            raise ValueError("Outcome file needs test_id and target_failure columns")
        for row in reader:
            value = row["target_failure"].strip().lower()
            if value not in {"true", "false", "1", "0", "yes", "no"}:
                raise ValueError(f"Invalid target_failure value for {row['test_id']}: {value}")
            outcomes[row["test_id"].strip()] = value in {"true", "1", "yes"}
    return outcomes


def estimate_first_target_failure(
    ordered_test_ids: list[str],
    tests_by_id: dict[str, TestCase],
    outcomes: dict[str, bool],
) -> dict[str, float | int | str | None]:
    """Estimate cumulative CSV duration until first labelled failing test.

    This is an estimate from demonstration metadata, not an observed runtime.
    """
    elapsed = 0.0
    executed = 0
    for test_id in ordered_test_ids:
        test = tests_by_id[test_id]
        elapsed += test.duration_seconds
        executed += 1
        if outcomes.get(test_id, False):
            return {
                "first_target_failure_test": test_id,
                "estimated_execution_seconds_to_target_failure": round(elapsed, 6),
                "tests_executed_before_or_at_failure": executed,
            }
    return {
        "first_target_failure_test": None,
        "estimated_execution_seconds_to_target_failure": None,
        "tests_executed_before_or_at_failure": None,
    }
