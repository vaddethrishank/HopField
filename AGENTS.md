# AGENTS.md — Project-wide instructions for Antigravity

## Project purpose
Build a small, explainable proof of concept for **cost-aware regression test prioritisation**. The application reads metadata about Python tests, calculates change relevance, execution cost and coverage similarity, then creates test orders using:

1. A complete greedy ranking.
2. A small binary Hopfield-style optimiser that selects an early group of tests.
3. A greedy completion rule that appends the remaining tests.

The current version is an educational prototype. It is not a claim of research superiority and does not use a large real-world bug benchmark.

## Architecture and scope rules
- Keep the package under `src/testprioritization/`.
- Keep the sample Python application under `src/demo_app/` and its runnable tests under `tests/demo/`.
- Keep unit tests under `tests/unit/`.
- Keep sample input data under `data/demo/` and generated outputs under `results/`.
- Implement one task at a time. Do not replace the architecture or rewrite unrelated files without a clear reason.
- Do not add machine-learning frameworks. NumPy is sufficient for the Hopfield implementation.
- Do not add database servers, cloud services, GPUs, Docker requirements, memristor simulation or external benchmark downloads to the prototype.
- Keep functions small, typed where useful, documented and straightforward for a student to explain.

## Algorithm rules
- The ranker may use only test metadata, changed production files, calculated relevance, normalised duration and coverage similarity.
- `data/demo/outcomes_demo_only.csv` is an evaluation-only file. **Never read target-failure labels inside feature extraction, greedy ranking, Hopfield selection or ranking generation.**
- Relevance is the fraction of changed production files covered by a test.
- Similarity is Jaccard similarity between production-file coverage sets. Two empty sets have similarity zero.
- Utility is `relevance - alpha * normalised_cost`.
- Greedy score is `utility - beta * sum(similarity to already selected tests)`.
- For Hopfield selection, use binary states (0/1), symmetric weights, zero diagonal and asynchronous single-neuron updates.
- Use the binary energy convention documented in `docs/HOPFIELD_EXPLAINED.md`.
- The Hopfield model is not a supervised classifier. Do not claim that it was trained using labels, backpropagation or epochs. Its weights are constructed from features; its neuron states are optimised by energy-decreasing updates.
- Enforce the requested group size. Keep a valid greedy initial group as a feasible incumbent and use multiple seeded restarts.
- Use deterministic tie-breaking and fixed random seeds for reproducible demonstrations.
- Hopfield is a heuristic and may reach a local minimum. Do not claim that it always finds the global optimum.

## Evaluation and honesty rules
- Distinguish measured pytest execution time from the illustrative durations in the sample CSV.
- The sample outcome file is simulated and must be labelled as such in reports and presentations.
- Never call estimated time-to-failure based on CSV durations an actual observed failure time.
- Report ranking overhead separately from estimated test execution time.
- Do not claim the prototype proves Hopfield is better than greedy. It only demonstrates an implementation and comparison workflow.
- The demo pytest suite should pass. The simulated target-failure outcome is separate and must not make the normal test suite fail.

## Development workflow
For every change:
1. Read relevant source files and this `AGENTS.md`.
2. Implement only the requested task.
3. Add or update focused unit tests.
4. Run `python -m pytest tests/unit -q` (and integration checks where relevant).
5. Run the relevant CLI command if applicable.
6. Summarise files changed, commands run and any limitations.

## Code quality
- Handle missing files, duplicate test IDs, invalid durations, malformed CSV rows and invalid dimensions with clear errors.
- Avoid hidden global state.
- Use `pathlib` for paths.
- Do not silently swallow exceptions.
- Keep generated files under `results/` unless the user explicitly asks otherwise.
- Update README or docs when a command or user-facing behaviour changes.
