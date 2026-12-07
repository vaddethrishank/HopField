# Cost-Aware Regression Test Prioritisation

A small Python proof of concept that compares:

- **Original order** — the order recorded in the dataset.
- **Greedy ranking** — selects tests using change relevance, execution cost and coverage diversity.
- **Hopfield selection** — uses a binary energy-minimisation heuristic to choose a small early group, then uses greedy ordering to complete the suite.

This is a teaching/demo implementation. The sample durations and target-failure label are illustrative, not a real benchmark result.

## 1. Setup

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## 2. Important input files

- `data/demo/tests.csv` — test IDs, illustrative durations, covered production files, original order and pytest node IDs.
- `data/demo/changed_files.txt` — production files considered changed.
- `data/demo/outcomes_demo_only.csv` — simulated target-failure labels for demonstrating evaluation. This file is never passed to a ranker.

## 3. Run the project

Show the available commands:

```bash
python -m testprioritization.cli --help
```

Calculate a greedy ranking:

```bash
python -m testprioritization.cli rank --method greedy
```

Calculate a Hopfield-based ranking:

```bash
python -m testprioritization.cli rank --method hopfield
```

Compare original, greedy and Hopfield methods using the **simulated** evaluation labels:

```bash
python -m testprioritization.cli compare
```

Create a comparison chart (requires the optional plotting dependency):

```bash
python -m testprioritization.cli plot
```

Run the actual demonstration pytest suite in greedy order:

```bash
python -m testprioritization.cli run-tests --method greedy
```

Run it in Hopfield order:

```bash
python -m testprioritization.cli run-tests --method hopfield
```

Run the normal unit tests:

```bash
python -m pytest tests/unit -q
```

Run all tests in their normal pytest collection order:

```bash
python -m pytest -q
```

## 4. How the methodology works

1. Load test metadata and the changed production-file list.
2. Calculate per-test change relevance.
3. Min-max normalise estimated execution duration.
4. Calculate utility: `u_i = relevance_i - alpha * cost_i`.
5. Calculate pairwise Jaccard coverage similarity.
6. Greedy method: repeatedly choose the remaining test with the highest utility minus its overlap penalty with the already selected prefix.
7. Hopfield method: shortlist the highest-utility candidates, construct binary Hopfield biases and symmetric weights from utility, similarity and the exact-K penalty, then perform asynchronous energy-decreasing updates from several initial states.
8. Order the selected Hopfield group using the greedy rule, then greedily append all remaining tests.
9. Compare orders. Sample target-failure labels are read only by the evaluator, never by the rankers.

## 5. Hopfield explanation

The network is **not a supervised classifier** and is not pretrained. Its weights are calculated from the current test features. Its binary neuron states are then optimised by minimising an energy function. See `docs/HOPFIELD_EXPLAINED.md` for the derivation and a plain-language explanation.

## 6. Outputs

Generated reports and rankings are written to `results/`:

- `results/rankings/` — complete test orders and Hopfield metadata.
- `results/tables/comparison.csv` — estimated comparison metrics.
- `results/figures/comparison.png` — optional chart.
- `results/pytest/` — pytest ordering files and logs.

## 7. Limitations

- The sample durations are manually supplied demonstration estimates, not measured historical profiles.
- The sample evaluation outcome is simulated and not a real software defect.
- File-level coverage is a simplified proxy. Real research should collect per-test coverage from actual project histories.
- The Hopfield optimiser is heuristic and can reach local minima. Multiple restarts and a greedy feasible seed improve robustness but do not guarantee a global optimum.
- The current prototype does not fetch BugsInPy or BugSwarm data, and it does not include memristor simulation.
- Ranking overhead and pytest execution are distinct. The demo comparison reports estimated execution time from the CSV plus measured ranking-computation time; it is not a controlled benchmark study.

## 8. Suggested next stage

Replace the demonstration CSV with historical profiles extracted from real Python repositories, while ensuring the ranking inputs contain only information available at the time of the target change. Keep future regression tests and target-failure labels out of ranking inputs.
