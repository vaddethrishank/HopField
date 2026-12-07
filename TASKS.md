# Project task sheet

Use this as a step-by-step checklist. Do not ask an agent to implement every task in one prompt.

## Phase 0 — Understand and verify the repository
- [x] Create project structure and project rules.
- [x] Document the methodology and Hopfield formulation.
- [ ] Ask Antigravity to inspect the scaffold without coding (`docs/prompts/00_inspect_project.md`).

## Phase 1 — Data and feature calculations
- [x] Create sample test metadata CSV.
- [x] Create changed-file list.
- [x] Implement CSV loader and validation.
- [x] Implement relevance calculation.
- [x] Implement min-max execution-cost normalisation.
- [x] Implement Jaccard coverage similarity.
- [x] Implement utility calculation.
- [ ] Review and explain feature outputs.

## Phase 2 — Greedy baseline
- [x] Implement greedy selection score.
- [x] Implement complete deterministic ordering.
- [x] Add unit tests.
- [ ] Run the CLI and inspect the ranking.

## Phase 3 — Basic Hopfield selection
- [x] Implement bias and symmetric weight calculation.
- [x] Implement binary energy calculation.
- [x] Implement asynchronous neuron updates.
- [x] Add multiple seeded restarts.
- [x] Keep a feasible greedy seed.
- [x] Add exact enumeration helper for small candidate pools.
- [ ] Inspect convergence and explain the selected tests.

## Phase 4 — Full order and pytest integration
- [x] Combine Hopfield-selected early tests with greedy completion.
- [x] Implement pytest collection reordering plugin.
- [x] Implement demo runner.
- [ ] Run original, greedy and Hopfield test orders and verify that all demo tests execute.

## Phase 5 — Evaluation and reporting
- [x] Keep simulated outcome labels separate from ranking inputs.
- [x] Implement estimated time-to-target-failure calculation.
- [x] Measure ranking computation time.
- [x] Add optional comparison chart.
- [ ] Clearly label all demo values as illustrative.

## Phase 6 — Student review
- [ ] Run `python -m pytest tests/unit -q`.
- [ ] Run `python -m pytest -q`.
- [ ] Run `python -m testprioritization.cli compare`.
- [ ] Run `python -m testprioritization.cli run-tests --method greedy`.
- [ ] Run `python -m testprioritization.cli run-tests --method hopfield`.
- [ ] Read `docs/HOPFIELD_EXPLAINED.md` and explain the network without claiming supervised training.
- [ ] Review `docs/PRESENTATION_NOTES.md` before presenting.

## Future six-month research work (not part of this prototype)
- [ ] Screen BugsInPy and BugSwarm candidates.
- [ ] Reconstruct historical base, target and fixed revisions.
- [ ] Prevent future-test and label leakage.
- [ ] Automate test timing and per-test coverage collection.
- [ ] Evaluate across multiple repositories with a held-out project.
- [ ] Add stronger baselines and statistical analysis.
- [ ] Consider optional CrossSim/memristor robustness experiments.
