"""Run the demo pytest suite using a generated test order."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .data import TestCase
from .ranking import RankingOutput


def run_ordered_pytest(
    repository_root: str | Path,
    tests: list[TestCase],
    ranking: RankingOutput,
) -> int:
    root = Path(repository_root).resolve()
    by_index = [tests[index] for index in ranking.ordered_indices]
    payload = {"ordered_nodeids": [test.pytest_nodeid for test in by_index]}
    output_dir = root / "results" / "pytest"
    output_dir.mkdir(parents=True, exist_ok=True)
    order_path = output_dir / f"{ranking.method}_order.json"
    order_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["TEST_PRIORITY_ORDER_FILE"] = str(order_path)
    command = [
        sys.executable, "-m", "pytest", "tests/demo", "-q", "-s",
        "-p", "testprioritization.pytest_plugin",
    ]
    print("Running:", " ".join(command))
    completed = subprocess.run(command, cwd=root, env=env, check=False)
    log_path = output_dir / f"{ranking.method}_pytest_exit_code.txt"
    log_path.write_text(f"pytest exit code: {completed.returncode}\n", encoding="utf-8")
    return completed.returncode
