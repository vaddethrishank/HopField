"""Load and validate the small CSV-based demonstration dataset."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class TestCase:
    __test__ = False  # Prevent pytest from treating this data model as a test class.

    test_id: str
    test_name: str
    duration_seconds: float
    covered_files: frozenset[str]
    original_order: int
    pytest_nodeid: str


def load_tests_csv(path: str | Path) -> list[TestCase]:
    """Load test metadata. Outcome labels are intentionally not accepted here."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Test metadata CSV not found: {csv_path}")

    required = {
        "test_id", "test_name", "duration_seconds", "covered_files",
        "original_order", "pytest_nodeid",
    }
    tests: list[TestCase] = []
    seen_ids: set[str] = set()
    seen_nodeids: set[str] = set()

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

        for line_number, row in enumerate(reader, start=2):
            try:
                test_id = row["test_id"].strip()
                test_name = row["test_name"].strip()
                duration = float(row["duration_seconds"])
                original_order = int(row["original_order"])
                nodeid = row["pytest_nodeid"].strip()
                covered_files = frozenset(
                    value.strip().replace("\\", "/")
                    for value in row["covered_files"].split("|")
                    if value.strip()
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value on CSV line {line_number}: {exc}") from exc

            if not test_id or not test_name or not nodeid:
                raise ValueError(f"Blank ID, name or pytest_nodeid on line {line_number}")
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"duration_seconds must be a finite positive value on line {line_number}")
            if original_order < 1:
                raise ValueError(f"original_order must be >= 1 on line {line_number}")
            if test_id in seen_ids:
                raise ValueError(f"Duplicate test_id: {test_id}")
            if nodeid in seen_nodeids:
                raise ValueError(f"Duplicate pytest_nodeid: {nodeid}")

            seen_ids.add(test_id)
            seen_nodeids.add(nodeid)
            tests.append(TestCase(
                test_id=test_id,
                test_name=test_name,
                duration_seconds=duration,
                covered_files=covered_files,
                original_order=original_order,
                pytest_nodeid=nodeid,
            ))

    if not tests:
        raise ValueError("The test metadata CSV contains no test rows")
    return sorted(tests, key=lambda test: test.original_order)


def load_changed_files(path: str | Path) -> set[str]:
    """Read one changed production-file path per line."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Changed-files list not found: {file_path}")
    values = {
        line.strip().replace("\\", "/")
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not values:
        raise ValueError("Changed-files list is empty")
    return values
