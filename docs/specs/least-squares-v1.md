# Bounded least-squares reference v1

Last updated: 2026-11-25

The public Python module is `ml_foundations.least_squares`. It uses
Python 3.10+ and standard-library floating-point arithmetic.

| API | Behavior |
| --- | --- |
| `LinearModel(coefficients, intercept=0)` | Freezes the finite weights and intercept. `predict(row)` returns a scalar for one matching feature row. |
| `LeastSquares(features, targets, ridge=0, fit_intercept=True)` | Freezes a rectangular design and a target per row. |
| `loss(model)` | Returns half mean squared residual plus `ridge * sum(w²) / 2`. The intercept is unpenalized. |
| `gradient(model)` | Returns the analytic derivatives in the same slope/intercept coordinates. |
| `step(model, learning_rate)` | Applies one full-batch gradient descent update at a positive finite rate. |
| `fit(rank_tolerance=1e-12)` | Fits the unique solution for an augmented design with full numerical column rank. |

Rows and vectors use lists or tuples. The limit is 4,096 rows and 32
features. Inputs are built-in finite integers or floats, with ridge
nonnegative. Numeric values exclude booleans. Disabling the intercept
fits through the origin. The objective then requires a zero-intercept
model and gives an intercept derivative of zero.

The residual sums the intercept, feature products and negative target
before rounding. The ordinary path uses floating-point products and
compensated summation. A nonfinite intermediate or a nonzero product
that rounds into the subnormal or zero range triggers exact arithmetic
over the represented inputs. Reduction of a gradient sum into the
subnormal or zero range also triggers that path.

For a gradient, the exact path rebuilds the residuals, averages the
signed products, and includes the ridge derivative before converting
the requested coordinates to floats. For a step, it also applies the
learning rate and subtracts the scaled derivative from each parameter
before conversion. A standalone gradient can exceed the float range
while the corresponding updated model is representable.
A final coordinate that overflows raises `ValueError`.
The ordinary path retains ordinary finite rounding error.
[Worked gradient and update](../references/theory.md#check-the-range-of-the-requested-result) · [Signed gradient cancellation](../references/theory.md#cancel-signed-products-before-rounding)

The solver uses Householder reflections with column pivoting and
undoes the pivot order after back substitution. It raises
`RankDeficientError` when the augmented design has too few rows or a
remaining pivot norm falls at or below the rank tolerance times the
first pivot norm. The tolerance is strictly between zero and one.
This is a numerical diagonal test. A positive ridge term can restore
full rank in exact arithmetic, and the augmented design still has to
meet the numerical threshold. A pseudoinverse and minimum-norm OLS
solution for rank-deficient designs are outside this contract.

If division by the largest absolute target would make any nonzero
target subnormal or zero, the fit applies the same QR rank test to the
augmented design and solves the original stationarity equations with
exact fractions. Ridge still penalizes only feature weights. Each exact
coordinate is converted to a float after the solve. This retains finite
coefficients that would otherwise disappear while normalizing the targets.
[Worked fit](../references/theory.md#preserve-the-target-range-before-fitting)

## JSON entry point

```sh
PYTHONPATH=src python3 -B -m ml_foundations.least_squares examples/least-squares.json
```

The request schema is `ml-foundations.least-squares/v1`. Supply
`features` and `targets`, with optional `predict` rows and the
`ridge`, `fit_intercept`, and `rank_tolerance` settings above. The file
is capped at 8 MiB. Duplicate fields, unknown fields, malformed rows,
and rank rejection return exit code 2 without a JSON report.

On success, stdout contains `ml-foundations.least-squares-result/v1`
with `coefficients`, `intercept`, `training_loss`, and `predictions` in
the order of the query rows. Query rows enter prediction after fitting.
The caller owns dataset splits, feature transforms, and evaluation.

[Derivation, hand calculations, and numerical limits](../references/theory.md)
