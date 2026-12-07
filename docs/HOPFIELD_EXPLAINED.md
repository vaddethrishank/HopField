# Hopfield network: simple explanation for this project

## 1. What is the network doing?

The Hopfield component does **not** predict pass/fail. It selects a small group of tests to run early. Each candidate test is represented by a binary neuron:

- `1`: include the test in the early group.
- `0`: do not include it in the early group.

For the prototype, six candidate tests and `K = 3` early selections are convenient.

## 2. Does it need supervised training?

No. This implementation is not trained with labelled examples, backpropagation or a GPU. We calculate its parameters from the current test features. Then we optimise its binary neuron states.

The project may informally call this a Hopfield training/optimisation stage during a presentation, but the technically clearer description is **constructing and optimising a binary Hopfield network**.

## 3. Features used

For each test `i`:

- `r_i`: fraction of changed production files covered by the test.
- `c_i`: min-max normalised duration from the input CSV.
- `u_i = r_i - alpha*c_i`: cost-aware utility.
- `s_ij`: Jaccard similarity between the files covered by tests `i` and `j`.

The target-failure outcome file is not used for any of these calculations.

## 4. Energy function

The desired group minimises:

`E(x) = -sum_i(u_i*x_i) + beta*sum_(i<j)(s_ij*x_i*x_j) + A*(sum_i(x_i)-K)^2`

Interpretation:

1. The negative utility term rewards useful tests.
2. The overlap term penalises selecting highly similar tests together.
3. The cardinality term penalises selecting a group whose size is not `K`.

## 5. Convert to Hopfield parameters

Using the binary Hopfield energy convention:

`E_H(x) = -sum_i(b_i*x_i) - sum_(i<j)(W_ij*x_i*x_j) + constant`

The parameters are:

- `b_i = u_i + A*(2*K - 1)`
- `W_ij = -(beta*s_ij + 2*A)` for `i != j`
- `W_ii = 0`

The matrix is symmetric because `s_ij = s_ji`.

## 6. Neuron update

For neuron `i`, calculate:

`h_i = b_i + sum_(j != i)(W_ij*x_j)`

Then:

- If `h_i > 0`, set `x_i = 1`.
- If `h_i < 0`, set `x_i = 0`.
- If `h_i = 0`, keep its current state.

Update one neuron at a time (asynchronous updates). With symmetric weights and zero diagonal, this update does not increase the Hopfield energy.

## 7. Restarts and feasibility

The program starts with a feasible greedy group of exactly `K` tests and also tries seeded random initial states. It retains the lowest-energy feasible group encountered. This makes a valid answer available, but it does not guarantee a global optimum because the network can settle in a local minimum.

For small candidate pools, `exact_best_group` enumerates all K-sized subsets. It is a diagnostic comparator, not a requirement for the Hopfield algorithm.

## 8. What happens for a new code change?

Recalculate relevance, cost utility and similarity from the new change's allowed historical inputs. Construct a new weight matrix and bias vector. Run the optimisation again. The network is therefore rebuilt for each prioritisation instance; it does not reuse a pretrained set of weights.
