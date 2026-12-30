# Derive and check least-squares regression

Last updated: 2026-11-21

The [least-squares module](../specs/least-squares-v1.md) makes the
objective, gradient, descent update, and direct fit independently
inspectable. The [Bernoulli gradient microscope](../specs/README.md)
covers a separate objective.

## Keep small gradient terms across microbatches

For the Bernoulli objective at logit zero, `p = 1/2`. Set the reward to
eight, choose action zero and give each of four one-token sequences an
equal weight. With no KL penalty, each term in the total derivative is
`(1/4) × 8 × (1/2 − 0) × x = x`. Take the four features to be
`A, 1, −A, 0` for `A = 2^54`. Their exact sum is one.

If the two microbatches return the float subtotals `A + 1` and `−A + 0`,
the first subtotal rounds to `A` and the total becomes zero. Once the
subtotals have been rounded, even an accurate final sum has lost the
unit term. The reference API retains each token's weighted derivative
and sums the terms in the original sequence and token order. That gives
the same arithmetic for the whole batch and every partition of it.

Order also matters near the upper end of binary64. Two terms of size
`1e308` can overflow a subtotal before negative terms in another
partition cancel them. Original ordering preserves the reduction used
by the whole-batch reference. Token products and the final sum still
use finite floating-point arithmetic. The Lab test uses an exact
rational derivative at logit zero so small residuals can be checked
independently of finite differences of a floating-point loss.
[Accumulation contract](../specs/README.md#numeric-and-proof-limits) · Lab verification (local Lab record `docs/results/2026/11-21/bernoulli-gradient-accumulation.md`)

## Scale the saturated Bernoulli derivative before rounding

Take one feature `x = 2^1000` and a parameter `θ = 800 / x`, giving
logit `z = θx = 800`. For action 1, unit reward and zero KL weight, the
loss is `log(1 + exp(−z))`, about `3.67e−348`. That value rounds
to zero in binary64. The derivative with respect to the parameter
includes the chain-rule factor `x`.

```text
dL/dθ = −x exp(−z) / (1 + exp(−z)) ≈ −3.93e−47
```

Rounding the probability before applying the feature produces a zero
gradient. The analytic path keeps the tail at higher precision while
applying the advantage, KL weight, reduction coefficient, and feature.
It rounds the completed coordinate to binary64.

### Keep the residual when policy and KL cancel

Write `t = exp(−|z|)`, let `a` be the signed advantage
(`−A` for action 1 and `+A` for action 0), and let
`k = β(z − logit(r))` for KL weight `β` and reference probability `r`.
For the more probable action, the logit derivative is
`t[(a + k) + a t] / (1 + t)^2`. For the other action it is
`[a + t(a + k)] / (1 + t)^2`. Combining `a + k` before evaluating
the tail exposes a term that a rounded denominator would hide.

At `z = 768`, choose `r = 1/2`, `A = 768β`, and action 1.
The leading terms cancel exactly, leaving
`−A t² / (1 + t)^2`. With `β = 2^992` and `x = 2^1000`,
the parameter derivative is about `−2.89e−65`.
The owner tests check both logit signs. Lab estimates the logit-800
derivative from a high-precision scalar difference and follows it
through AdamW and a checkpoint restart.
Lab study (local Lab record `docs/results/2026/11-25/saturated-bernoulli-gradient.md`)

## Complete the logit before checking its range

Take features `(2, −2, 1)` and parameters `(A, A, b)` with `A = 2^1023`.
Both large products exceed the finite binary64 range. Their exact
sum is zero, so the logit is `b`. With unit advantage, action 1, and
zero KL weight, `b = 0` gives loss `ln(2)` and gradient
`−x/2 = (−1, 1, −1/2)`. Taking `b = ln(3)` gives probability `3/4`
and gradient `−x/4`.

A running sum can overflow even when each product fits. For example,
`A + A − A − A + b` also has logit `b`. If floating-point evaluation
raises on a product or subtotal, the implementation sums exact products
of the represented inputs and converts only the resulting logit. An
uncancelled `2A` still exceeds the range and raises an error.

Lab passes the first example to the trainer. Two identical microbatches
give the same mean gradient as one. With clipping inactive and
`β₁ = β₂ = 1/2`, the first moments are `g/2` and `g²/2` coordinatewise.
The third parameter becomes `1/8`, which is the next microbatch's logit.
A checkpoint saved after the first microbatch reproduces the same update.
[Numeric contract](../specs/README.md#numeric-and-proof-limits) · Trainer check (local Lab record `docs/results/2026/11-25/bernoulli-logit-cancellation.md`)

## Separate model, objective, and optimizer

For scalar input `x`, predict `y_hat = w*x + b`. Given `n` pairs `(x_i, y_i)`,
choose half mean squared error:

```text
L(w, b)  = (1 / (2*n)) * sum_i (w*x_i + b - y_i)^2
dL/dw    = (1 / n) * sum_i x_i * (w*x_i + b - y_i)
dL/db    = (1 / n) * sum_i       (w*x_i + b - y_i)
```

The factor one-half cancels the factor two from differentiating the square.
The model defines predictions; the loss defines which errors count; an optimizer
defines updates, such as `w_new = w - learning_rate * dL/dw`. Changing any one
of these changes the experiment.

## A hand-checkable example

Use `(x,y) = (0,0), (1,2)`. At `w=b=0`, predictions are both zero, errors are
`0,-2`, loss is `1`, and both derivatives are `-1`. A learning rate of `0.1`
gives `w=b=0.1`, predictions `0.1,0.2`, and loss `0.8125`. The exact fit
`w=2,b=0` has zero loss. The Python API exposes each quantity.

```python
from math import isclose
from ml_foundations.least_squares import LeastSquares, LinearModel

problem = LeastSquares([[0], [1]], [0, 2])
zero = LinearModel([0])
assert problem.gradient(zero) == LinearModel([-1], -1)
assert isclose(problem.loss(problem.step(zero, 0.1)), 0.8125)
assert isclose(problem.fit().predict([3]), 6)
```

## Why the learning rate matters

For the same two rows, the Hessian in `(w,b)` order is
`[[1/2, 1/2], [1/2, 1]]`. Along a Hessian eigenvector with eigenvalue
`h`, one descent update multiplies parameter error by `1 - rate*h`.
Both eigenvalues here are positive. Each component shrinks in magnitude
when the rate is between zero and `2 / h_max`, about 1.53 for this
specific design. At rate 2, the first step produces `w=b=2` and raises
loss from 1 to 2. Eight such steps raise it to 1,597. The result depends
on the scaling of the features and loss.

## Ridge and the intercept

With `d` features, add `ridge * sum(w_j²) / 2` to the data objective.
The slope gradient gains `ridge * w`. The intercept remains free.
For points `(-1,1)` and `(1,5)`, symmetry gives `b=3`, and the slope
derivative is `w-2` before the penalty. Ridge strength 1 gives
`2w-2=0`, so the slope shrinks from 2 to 1 while the intercept
stays at 3. At that ridge fit the data term is 0.5 and the penalty
is 0.5.

### Cancel signed products before rounding

One slope derivative is `sum(xᵢ rᵢ) / n + ridge * w`, where `rᵢ`
is the prediction minus the target. Let `A` be the float `1e308`.
At a model that predicts zero, take features `[A, A, 3]` and residuals
`[10, -10, 2]`. The two large products are `10A` and `−10A`.
Even dividing each product by three leaves magnitudes outside the float
range. In exact arithmetic they cancel and the slope derivative is
`6 / 3 = 2`. The intercept derivative is `2 / 3`.

The ridge term can cancel the data term in the same way. One row with
feature 2 and target `A`, slope 2, intercept −4, and ridge `A` has
prediction zero. The data derivative is `−2A` and the ridge derivative
is `2A`, so the slope gradient is zero. The intercept is unpenalized
and its derivative is `−A`.

On the exact path, the implementation rebuilds the residuals from the
represented features, weights, intercept and targets. It completes each
coordinate, including the penalty derivative, before rounding it to a
float. Lab checks both examples by taking central differences of the
exact quadratic loss.
Independent loss and installed-wheel checks (local Lab record `docs/results/2026/11-20/least-squares-gradient-cancellation.md`)

### Complete an affine expression before checking its range

Let `A` be the float `1e308`. A model with slopes `[A, −A, 2]` predicts
`2A − 2A + 2 = 2` at `[2, 2, 1]`. Each product containing `A` exceeds
the finite float range by itself. For target `1`, the residual is `1`
and the single-row loss is `0.5`. The slope gradient is `[2, 2, 1]` and
the intercept derivative is `1`.

The value a caller needs can include another cancellation. A prediction
of `A + A` overflows on its own, while the residual against target `A`
is `A`. The same principle applies to an update. A weight of `A`, a
gradient of `A` and a learning rate of `2` give `A − 2A = −A`.

The retry forms exact fractions of the represented operands and rounds
the completed expression once. Lab checks the loss with an independent
rational objective and obtains the derivative by exact central differences.
A final value whose float conversion overflows still raises an error.
Lab arithmetic and B03 checks (local Lab record `docs/results/2026/11-20/least-squares-affine-range.md`)

### Keep the residual through the reduction

Take one row with feature `1`, slope `1`, intercept `A = 2^1023`, and
target `A`. The caller sees the rounded prediction `A`. For the objective,
the intercept and target cancel in `A + 1 − A`. The residual is `1`, so
half the squared error is `0.5`, and both the weight and intercept
derivatives are `1`. Subtracting the target after rounding the prediction
would erase both gradients. The residual sum includes the target from
the start.

### Check the range of the requested result

Let `A = 2^1023`. Take two rows with feature `1/A`, targets
`−A` and `A`, slope zero and intercept `A`. The exact residuals
are `2A` and zero. The first residual exceeds the finite float range.
After reducing the products, the slope derivative is
`((1/A) × 2A + 0) / 2 = 1` and the intercept derivative is `A`.
A unit step returns slope `−1` and intercept zero.

For a single feature `2`, target zero and slope `A/2` through
the origin, the slope derivative is `2A`. A standalone derivative
exceeds the float range. The step with rate `1/4` has the exact
result `A/2 − (1/4) × 2A = 0`. The rate acts before conversion.

The order also matters at the small end. A feature and residual
of `2^-600` give a derivative `2^-1200`, which rounds to zero.
With learning rate `2^1023`, the scaled change is `2^-177`.
The fallback retains this change by rebuilding and evaluating the
whole update with exact fractions. Lab computes the derivative from
the exact loss at two nearby parameter vectors. A central difference
is exact for this quadratic because the even powers of the offset cancel.
Independent exact-loss and B03 checks (local Lab record `docs/results/2026/11-25/least-squares-update-range.md`)

## Direct fitting with QR

Let `A` contain the feature columns and, when enabled, a column of ones.
To fit ridge with the same loss convention, append
`sqrt(n * ridge) * I` beneath the feature columns and zeros beneath
the intercept column. Append the same number of zeros to the target
vector. Dividing the augmented residual's squared norm by `2n`
recovers exactly the stated objective.

Householder reflections preserve the residual norm. The solver transforms
the design and targets together, works with the resulting triangular
system, and restores the original column order. At each step it moves the
largest remaining column norm into the pivot position. The relative pivot
threshold detects unusable directions under the stated scaling. Library
methods for a minimum-norm solution in a rank-deficient system have
different contracts. [LAPACK Users' Guide on linear least squares](https://www.netlib.org/lapack/lug/node27)

Forming the Gram matrix `AᵀA` squares the singular values. For full
column rank, that squares the condition number in the Euclidean norm.
Consider the two columns `[1, 1, 1]` and `[1, 1+e, 1-e]`. Their
Gram determinant is `3(3 + 2e²) - 9 = 6e²`. With `e = 2⁻²⁸`,
double precision rounds the computed determinant to zero in this
fixture. Working on the columns directly preserves the perturbation.
The Lab test compares that result with rational elimination on the
same represented input values.

### Preserve the target range before fitting

For the identity design with no intercept, the OLS coefficients equal
their targets. Define `A = 2^1023` and `B = 2^-1022`. Both values fit in
a float, while `B/A = 2^-2045` rounds to zero. Rescaling the solution
cannot recover a target component lost during normalization.

When target normalization would enter the subnormal range, the solver
first checks numerical rank on the same augmented design. It then solves
`(XᵀX + n λ D) w = Xᵀy` over exact fractions of the original represented
values. `D` has ones for the feature coordinates and zero for the
intercept. Forming `XᵀX` this way retains the exact products. With ridge
`λ = 1/2` on the two-row identity example, `n λ = 1` and the coefficients
are `A/2` and `B/2`. Final conversion can still round a coefficient to
zero or reject an overflow.
Independent oracle and Lab handoff (local Lab record `docs/results/2026/11-21/least-squares-target-range.md`)

## Check derivatives independently

A central finite difference approximates one derivative as
`(L(w+epsilon,b) - L(w-epsilon,b)) / (2*epsilon)`. Compare it with the analytic
gradient over several non-optimal points and several reasonable epsilon values.
Very small epsilon amplifies floating-point cancellation; large epsilon can
hide local derivative errors in more complex losses. State absolute and relative
tolerances instead of expecting universal bitwise equality.

## Compare the baselines

| Requirement | Independent check |
| --- | --- |
| Prediction and loss | The two-point example has the values above, including the zero-loss optimum |
| Gradient correctness | Analytical gradients agree with finite differences over a frozen tiny corpus |
| Input domain | Empty data, mismatched lengths and non-finite values have explicit error behavior |
| Optimization | A fixed update matches the hand calculation, and repeated steps at an unsuitable rate increase loss |
| Reference comparison | Use identical loss scaling, intercept policy, precision and inputs before comparing implementations |
| Generalization protocol | Fit preprocessing/model on training inputs only and evaluate the frozen holdout separately |

With collinear features, multiple OLS coefficients can agree on training
predictions. Queries outside the observed feature relation can expose
that ambiguity. Repeated feature rows increase their influence in the
least-squares objective. A large, distant feature with a changed label
can pull the fit even when the query lies far from that row. A nearest
neighbor rule can produce a different prediction at those same queries.
Lab's frozen diagnostic study (local Lab record `docs/results/2026/11-19/linear-reference.md`)
records these differences and the exact failure boundaries. It uses
synthetic probes and leaves a later learned estimator to its own experiment.
