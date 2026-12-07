"""Command-line entry point for the demonstration project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .data import load_changed_files, load_tests_csv
from .evaluation import estimate_first_target_failure, load_outcomes
from .features import compute_features
from .ranking import rank_greedy, rank_hopfield, rank_original, RankingOutput
from .reporting import plot_comparison, write_csv
from .runner import run_ordered_pytest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "demo" / "tests.csv"
DEFAULT_CHANGED = ROOT / "data" / "demo" / "changed_files.txt"
DEFAULT_OUTCOMES = ROOT / "data" / "demo" / "outcomes_demo_only.csv"


def make_ranking(method: str, tests, features, args) -> tuple[RankingOutput, float]:
    start = time.perf_counter()
    if method == "original":
        result = rank_original(tests)
    elif method == "greedy":
        result = rank_greedy(features, beta=args.beta)
    elif method == "hopfield":
        result = rank_hopfield(
            features,
            beta=args.beta,
            k=args.k,
            shortlist_size=args.shortlist_size,
            cardinality_penalty=args.cardinality_penalty,
            restarts=args.restarts,
            max_sweeps=args.max_sweeps,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Unknown ranking method: {method}")
    elapsed = time.perf_counter() - start
    return result, elapsed


def save_ranking(method: str, result: RankingOutput, tests, features) -> Path:
    rows = []
    for position, index in enumerate(result.ordered_indices, start=1):
        test = tests[index]
        rows.append({
            "position": position,
            "test_id": test.test_id,
            "test_name": test.test_name,
            "duration_seconds_from_demo_csv": test.duration_seconds,
            "relevance": round(float(features.relevance[index]), 6),
            "normalised_cost": round(float(features.normalised_cost[index]), 6),
            "utility": round(float(features.utility[index]), 6),
            "early_group": test.test_id in {tests[i].test_id for i in result.early_group_indices},
        })
    output = ROOT / "results" / "rankings" / f"{method}_ranking.csv"
    return write_csv(output, rows)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cost-aware regression test prioritisation prototype")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(command_parser):
        command_parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
        command_parser.add_argument("--changed-files", type=Path, default=DEFAULT_CHANGED)
        command_parser.add_argument("--alpha", type=float, default=0.4)
        command_parser.add_argument("--beta", type=float, default=0.6)
        command_parser.add_argument("--k", type=int, default=3)
        command_parser.add_argument("--shortlist-size", type=int, default=6)
        command_parser.add_argument("--cardinality-penalty", type=float, default=1.3)
        command_parser.add_argument("--restarts", type=int, default=20)
        command_parser.add_argument("--max-sweeps", type=int, default=50)
        command_parser.add_argument("--seed", type=int, default=42)

    rank_parser = sub.add_parser("rank", help="Generate one ranking")
    add_common(rank_parser)
    rank_parser.add_argument("--method", choices=["original", "greedy", "hopfield"], required=True)

    compare_parser = sub.add_parser("compare", help="Compare all methods using demo-only simulated outcomes")
    add_common(compare_parser)
    compare_parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES)

    run_parser = sub.add_parser("run-tests", help="Run the actual demo pytest suite in one generated order")
    add_common(run_parser)
    run_parser.add_argument("--method", choices=["original", "greedy", "hopfield"], required=True)

    plot_parser = sub.add_parser("plot", help="Plot the comparison CSV")
    plot_parser.add_argument("--input", type=Path, default=ROOT / "results" / "tables" / "comparison.csv")
    plot_parser.add_argument("--output", type=Path, default=ROOT / "results" / "figures" / "comparison.png")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.command == "plot":
        output = plot_comparison(args.input, args.output)
        print(f"Chart saved to: {output}")
        return 0

    tests = load_tests_csv(args.data)
    changed = load_changed_files(args.changed_files)
    features = compute_features(tests, changed, alpha=args.alpha)

    if args.command == "rank":
        result, overhead = make_ranking(args.method, tests, features, args)
        output = save_ranking(args.method, result, tests, features)
        print(f"Method: {args.method}")
        print("Order:", " -> ".join(tests[i].test_id for i in result.ordered_indices))
        if result.hopfield_result:
            print("Hopfield early group:", ", ".join(tests[i].test_id for i in result.early_group_indices))
            print(f"Hopfield objective energy: {result.hopfield_result.final_energy:.6f}")
            print("Feasible exactly-K group:", result.hopfield_result.feasible)
            print("Energy trace:", [round(value, 6) for value in result.hopfield_result.energy_history])
        print(f"Ranking computation time: {overhead:.6f} seconds (local measurement)")
        print(f"Ranking saved to: {output}")
        return 0

    if args.command == "run-tests":
        result, overhead = make_ranking(args.method, tests, features, args)
        save_ranking(args.method, result, tests, features)
        print(f"Ranking computation time: {overhead:.6f} seconds")
        return run_ordered_pytest(ROOT, tests, result)

    if args.command == "compare":
        outcomes = load_outcomes(args.outcomes)
        tests_by_id = {test.test_id: test for test in tests}
        rows = []
        for method in ("original", "greedy", "hopfield"):
            result, overhead = make_ranking(method, tests, features, args)
            save_ranking(method, result, tests, features)
            ordered_ids = [tests[i].test_id for i in result.ordered_indices]
            estimate = estimate_first_target_failure(ordered_ids, tests_by_id, outcomes)
            rows.append({
                "method": method,
                "order": " -> ".join(ordered_ids),
                "ranking_overhead_seconds": round(overhead, 8),
                **estimate,
                "end_to_end_estimate_seconds_including_ranking": (
                    round(overhead + estimate["estimated_execution_seconds_to_target_failure"], 6)
                    if estimate["estimated_execution_seconds_to_target_failure"] is not None else None
                ),
                "evaluation_status": "SIMULATED DEMO LABELS; NOT A REAL BUG EXPERIMENT",
            })
        output = ROOT / "results" / "tables" / "comparison.csv"
        write_csv(output, rows)
        print("Comparison (all target-failure values are illustrative CSV estimates):")
        for row in rows:
            print(
                f"{row['method']:>8}: {row['order']} | "
                f"estimated test seconds={row['estimated_execution_seconds_to_target_failure']} | "
                f"ranking overhead={row['ranking_overhead_seconds']}"
            )
        print(f"Comparison saved to: {output}")
        print("WARNING: simulated labels and sample CSV durations are not real benchmark results.")
        return 0

    parser.error("Unsupported command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
