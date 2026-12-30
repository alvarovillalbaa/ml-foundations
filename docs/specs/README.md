# ml-foundations specification

Last updated: 2026-11-19

This page covers the Bernoulli gradient microscope. The
[least-squares v1 contract](least-squares-v1.md) covers the local
linear-regression and ridge implementation. The exact historical
Bernoulli snapshot passed offline wheel and fresh-install acceptance.
Lab report (local Lab record `docs/results/2026/11-16/rl-installed-acceptance.md`) ·
Acceptance receipt (local Lab record `docs/results/2026/11-16/rl-installed-acceptance-v1.json`)

## Responsibility

Educational implementations, numerical explanations, correctness comparisons, frozen splits, and bounded experiments.

## First next work

- [x] Implement one CPU mathematical objective and compare analytic gradients with hand references and scalar differences.
- [x] Use explicit immutable input trajectories and objective configuration; no sampling or training data is required.
- [x] Exercise mask, reduction, KL, normalization, accumulation and numeric failure cases.
- [x] Validate the locked offline wheel and independent fresh installation under the approved task exception.
- [x] Add least-squares and ridge against an independent rational Lab consumer.

## Interfaces and composition

The first consumer is Lab's frozen gradient-case study. The component owns
reusable educational math; Lab owns its authored case catalogue, fault controls,
cross-case comparisons and reports. No component import depends on Lab or a
sibling checkout. Runtime dependencies are empty.

## Frozen surrogate objective

For sequence i, the externally supplied reward is R_i and its nonnegative
external weight is w_i. Each sequence has n_i >= 1 unmasked tokens. Let
W = sum_i w_i > 0. Zero-weight sequences are excluded from reward statistics.

The weighted mean is mu = sum_i w_i R_i / W. Weighted population variance is
v = sum_i w_i (R_i - mu)^2 / W, without a sample correction. Detached advantage
A_i is R_i for `none`, R_i - mu for `center`, and
(R_i - mu) / sqrt(v + epsilon) for `standardize`. Epsilon is strictly positive.
Zero-weight sequences have recorded advantage zero. Token counts do not weight
these reward moments.

For token features x, parameters theta, action a in {0, 1}, policy logit
z = theta dot x, p = sigmoid(z), and fixed reference probability r in (0, 1):

```text
token_loss = -A_i [a log(p) + (1-a) log(1-p)]
             + beta [p log(p/r) + (1-p) log((1-p)/(1-r))]
```

Beta is nonnegative. The forward KL uses the complete Bernoulli distribution,
not a sampled-action log-ratio. The global objective sums unmasked token losses
with the following per-token coefficient c_i:

| Reduction | Frozen per-token coefficient |
| --- | --- |
| token_mean | w_i / sum_j(w_j n_j) |
| sequence_mean | w_i / (W n_i) |
| sequence_sum | w_i / W |

The analytic loss gradient is the sum of:

```text
c_i [A_i (p-a) + beta p(1-p)(z - logit(r))] x
```

Implementation evaluates both p and its complement directly from stable
exponentials. It avoids subtracting a rounded p from one for a saturated
action-1 score. Log-probabilities use log1p expressions and remain finite for
finite logits, including confidently incorrect actions.

Advantages, masks, references and coefficients are frozen data. Scalar loss
evaluation and finite differences do not recompute them as parameters change.
This is a fixed-trajectory surrogate, not a derivative through trajectory
sampling, reward generation or a learned critic.

## Native API

`ml_foundations` re-exports the API from `gradient_microscope`:

| API | Contract |
| --- | --- |
| Token(features: tuple, action: int, mask: bool=True, reference_probability: float=.5) | Immutable token; feature dimensions agree across all records. |
| Trajectory(tokens: tuple, reward: float, weight: float=1) | Immutable sequence; at least one token has mask=True, even when weight is zero. |
| ObjectiveConfig(reduction, reward_normalization, kl_coefficient, normalization_epsilon) | Defaults are token_mean, none, 0 and 1e-8. |
| prepare_batch(trajectories, config) | Validates inputs and returns PreparedBatch with immutable contributions, dimension, sequence_count, advantages and reward moments. |
| loss(batch, params), gradient(batch, params) | Scalar minimization objective and analytic derivative at a finite parameter list/tuple. |
| finite_difference(batch, params, step=1e-5) | Central differences of scalar loss, independently of the analytic-gradient function. |
| compare_gradients(batch, params, ...) | Coordinate diagnostics; tolerance uses the numerical reference magnitude. |
| accumulated_gradient(batch, params, partitions) | Evaluates sequence partitions with global frozen coefficients, then sums individual token contributions in their original order. Each sequence index appears exactly once. |

Every `Contribution` identifies its sequence/token indices, features, action,
fixed reference, frozen advantage and reduction coefficient. Masked tokens and
zero-weight sequences have no contributions. Native token/features containers
must be tuples; the JSON CLI converts arrays into those immutable containers.
Structural validation still rejects invalid actions, nonfinite features or
invalid references in excluded records.

## Numeric and proof limits

Inputs and parameters must be finite real built-in int/float values; booleans
are rejected where numeric values are required. Feature/parameter dimensions
must agree. Unknown reductions, invalid masks, all-zero weights and sequences
without a valid token fail explicitly. When a logit product or partial sum
overflows, the objective recomputes the dot product exactly over the
represented features and parameters, then rounds the result. A logit
outside the finite float range raises `ValueError`. Reward moments,
objectives, and gradient coordinates also require finite results.
[Worked logit example](../references/theory.md#complete-the-logit-before-checking-its-range)

The reported scalar loss and gradient coordinates are binary64. When the less likely
action probability is subnormal or zero, the analytic gradient evaluates
that tail and its full coordinate scale before rounding. This also preserves
the tail-squared term when the leading policy and KL terms cancel for the
represented logit and reference log-odds.
[Derivation and worked cases](../references/theory.md#scale-the-saturated-bernoulli-derivative-before-rounding)

Global statistics and reduction coefficients must survive microbatching.
Re-preparing each microbatch would change reward normalization and denominator
weighting. The accumulation API therefore takes a PreparedBatch and requires
complete, unique sequence coverage at fixed parameters.
It also avoids rounding each partition to a subtotal. Large terms can cancel
across partition boundaries and expose a small contribution that would have
disappeared in a rounded subtotal.
[Worked cancellation example](../references/theory.md#keep-small-gradient-terms-across-microbatches)

Finite differences depend on step size and can lose relative precision through
cancellation. A step that cannot perturb a parameter representably is rejected.
Agreement on these inputs does not prove arbitrary model/trainer correctness.
No external autodiff framework, hardware training run or policy-quality
improvement is established by these checks.

## Acceptance

The source executes independently with a useful example and focused behavior
checks. Its staged local wheel passed fresh isolated native/CLI checks and 24
installed tests. The cross-component receipt records five wheels, four
environments and 122 tests. This local acceptance does not establish publication,
composition pin changes, normal Git-URL resolution or broader mathematical and
training claims.
