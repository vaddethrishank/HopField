# Prototype methodology

## Stage A — Prepare inputs

1. Read the CSV containing test ID, test name, illustrative duration, covered production files, original position and pytest node ID.
2. Read the changed production files from the separate text file.
3. Keep target-failure outcomes in a separate evaluation-only file.

## Stage B — Feature engineering

For test `i`, calculate change relevance:

`r_i = |covered_files_i intersection changed_files| / |changed_files|`

Min-max normalise duration:

`c_i = (duration_i - min_duration) / (max_duration - min_duration)`

If all durations are equal, use zero for all normalised costs.

Calculate utility:

`u_i = r_i - alpha*c_i`

Calculate pairwise Jaccard similarity:

`s_ij = |covered_i intersection covered_j| / |covered_i union covered_j|`

Two empty coverage sets have similarity zero.

## Stage C — Greedy baseline

At each position, score every remaining test:

`score_i = u_i - beta * sum(s_ij for j already selected)`

Choose the maximum score, using original index as deterministic tie-break. Continue until every test has been ordered.

## Stage D — Hopfield early-group selection

1. Select a candidate pool by highest utility.
2. Set the desired early-group size `K`.
3. Construct biases and symmetric weights from utility and similarity.
4. Start with a feasible greedy seed plus seeded random initial states.
5. Perform asynchronous neuron updates that do not increase energy.
6. Keep the best feasible exactly-K group found.
7. Greedily order that group and then greedily order the remaining tests conditioned on the selected prefix.

## Stage E — Execute and evaluate

The pytest plugin applies the generated node-ID order to the demo test suite. The demo tests themselves should pass. A separate, simulated outcome file is used only to demonstrate estimated time to a target-related failure. It is not an actual defect experiment.

## Prototype limits

The CSV durations and failure label are illustrative. Real evaluation requires measured historical profiles and defect reproductions from version-controlled repositories. The first prototype demonstrates the pipeline and algorithm implementation, not a research conclusion.
