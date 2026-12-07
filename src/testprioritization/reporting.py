"""CSV and optional chart output helpers."""
from __future__ import annotations

import csv
from pathlib import Path


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
    return output


def plot_comparison(csv_path: str | Path, output_path: str | Path) -> Path:
    """Create a simple estimate chart from comparison.csv."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Matplotlib is required for plotting. Install with: pip install matplotlib") from exc

    with Path(csv_path).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    usable = [row for row in rows if row.get("estimated_execution_seconds_to_target_failure")]
    if not usable:
        raise ValueError("No target-failure estimates are available to plot")

    methods = [row["method"] for row in usable]
    values = [float(row["estimated_execution_seconds_to_target_failure"]) for row in usable]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(methods, values)
    ax.set_title("Illustrative estimated time to target failure")
    ax.set_ylabel("Estimated test execution seconds")
    ax.set_xlabel("Ordering method")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
