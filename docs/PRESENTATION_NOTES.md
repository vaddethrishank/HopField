# Simple presentation notes

## One-minute project explanation

Our project aims to help developers receive earlier feedback after modifying Python code. A normal test suite may run tests in an order that spends time on unrelated or repetitive tests. We use test execution cost, changed-code relevance and coverage similarity to generate a more useful order.

We implement a greedy approach as a baseline. We also implement a small binary Hopfield network that selects a group of early tests by minimising an energy function. The remaining tests are appended using the greedy rule. We run the resulting order with pytest and compare the methods.

## If asked: How is the Hopfield model trained?

It is not supervised training. We calculate its biases and symmetric connections from test utilities and coverage similarities. We initialise binary neuron states and repeatedly update one neuron at a time when the update reduces energy. We use multiple initial states and retain the best feasible group of exactly K tests.

## If asked: Why use Hopfield?

Greedy makes one selection at a time. The Hopfield formulation represents the early group as a joint binary optimisation problem. It considers individual test utility, pairwise coverage overlap and a fixed group-size constraint together. We compare the result with greedy rather than assuming Hopfield is better.

## If asked: Is the demonstration dataset real?

No. The initial CSV is a controlled illustrative dataset. The outcome label is separately marked as simulated and is used only by the evaluation demonstration. The future research phase will use verified historical cases from public Python bug benchmarks.

## Claims to avoid

- Do not claim the model was trained on Kaggle or pretrained.
- Do not claim that Hopfield always outperforms greedy.
- Do not call the simulated sample outcome a real software bug.
- Do not call CSV duration estimates measured pytest timings.
- Do not claim the prototype demonstrates hardware or memristor performance.
