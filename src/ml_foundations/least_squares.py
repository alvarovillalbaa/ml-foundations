"""Small least-squares and ridge objectives, solved by pivoted Householder QR."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
import json
import math
from pathlib import Path
from sys import float_info

from .gradient_microscope import _finite, _number, _sum


MAX_ROWS = 4096
MAX_FEATURES = 32


class RankDeficientError(ValueError):
    """The augmented design lacks full numerical column rank at the chosen tolerance."""


def _vector(values, label, limit, size=None):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= limit:
        raise ValueError(f"{label} must contain between 1 and {limit} numbers")
    if size is not None and len(values) != size:
        raise ValueError(f"{label} width does not match")
    return tuple(_number(value, label) for value in values)


@dataclass(frozen=True)
class LinearModel:
    coefficients: tuple[float, ...]
    intercept: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "coefficients", _vector(self.coefficients, "coefficient", MAX_FEATURES))
        object.__setattr__(self, "intercept", _number(self.intercept, "intercept"))

    def predict(self, features):
        row = _vector(features, "feature", MAX_FEATURES, len(self.coefficients))
        return self._predict(row)

    def _predict(self, row, *, target=None):
        label = "prediction" if target is None else "residual"
        try:
            return self._rounded_affine(row, target=target)
        except ValueError:
            return _fraction_result(self._exact_affine(row, target=target), label)

    def _rounded_affine(self, row, *, target):
        products = (_range_product(value, weight) for value, weight in zip(row, self.coefficients))
        offsets = (self.intercept,) if target is None else (self.intercept, -target)
        return _sum(chain(offsets, products), "prediction" if target is None else "residual")

    def _exact_affine(self, row, *, target):
        value = Fraction(self.intercept) + sum(Fraction(item) * Fraction(weight)
                                                for item, weight in zip(row, self.coefficients))
        return value if target is None else value - Fraction(target)


@dataclass(frozen=True)
class LeastSquares:
    features: tuple[tuple[float, ...], ...]
    targets: tuple[float, ...]
    ridge: float = 0.0
    fit_intercept: bool = True

    def __post_init__(self):
        if not isinstance(self.features, (list, tuple)) or not 1 <= len(self.features) <= MAX_ROWS:
            raise ValueError(f"provide between 1 and {MAX_ROWS} feature rows")
        first = _vector(self.features[0], "feature", MAX_FEATURES)
        rows = (first, *(_vector(row, "feature", MAX_FEATURES, len(first)) for row in self.features[1:]))
        object.__setattr__(self, "features", rows)
        object.__setattr__(self, "targets", _vector(self.targets, "target", MAX_ROWS, len(rows)))
        ridge = _number(self.ridge, "ridge")
        if ridge < 0:
            raise ValueError("ridge must be nonnegative")
        object.__setattr__(self, "ridge", ridge)
        if type(self.fit_intercept) is not bool:
            raise ValueError("fit_intercept must be a boolean")

    def _check_model(self, model):
        if not isinstance(model, LinearModel) or len(model.coefficients) != len(self.features[0]):
            raise ValueError("model width does not match the design")
        if not self.fit_intercept and model.intercept != 0.0:
            raise ValueError("model intercept must be zero when disabled")

    def loss(self, model):
        self._check_model(model)
        residuals = tuple(model._predict(row, target=target) for row, target in zip(self.features, self.targets))
        # Normalize each residual before taking a norm to keep large data scales representable.
        scale = math.sqrt(2 * len(residuals))
        norm = math.hypot(*(residual / scale for residual in residuals))
        if self.ridge:
            shrinkage = math.sqrt(self.ridge) / math.sqrt(2.0)
            norm = math.hypot(norm, *(weight * shrinkage for weight in model.coefficients))
        return _finite(norm * norm, "loss")

    def gradient(self, model):
        self._check_model(model)
        try:
            slopes, intercept = self._rounded_gradient(model)
        except ValueError:
            exact_slopes, exact_intercept = self._exact_gradient(model)
            slopes = tuple(_fraction_result(value, "gradient coordinate") for value in exact_slopes)
            intercept = _fraction_result(exact_intercept, "gradient coordinate")
        return LinearModel(slopes, intercept)

    def _rounded_gradient(self, model):
        residuals = tuple(model._rounded_affine(row, target=target)
                          for row, target in zip(self.features, self.targets))
        slopes = tuple(_gradient_coordinate(column, residuals, ridge=self.ridge, weight=weight)
                       for column, weight in zip(zip(*self.features), model.coefficients))
        intercept = _gradient_coordinate((1.0,) * len(residuals), residuals) if self.fit_intercept else 0.0
        return slopes, intercept

    def _exact_gradient(self, model):
        residuals = tuple(model._exact_affine(row, target=target) for row, target in zip(self.features, self.targets))
        count = len(residuals)
        ridge = Fraction(self.ridge)
        slopes = tuple(sum(Fraction(value) * residual for value, residual in zip(column, residuals)) / count
                       + ridge * Fraction(weight) for column, weight in zip(zip(*self.features), model.coefficients))
        intercept = sum(residuals) / count if self.fit_intercept else Fraction(0)
        return slopes, intercept

    def step(self, model, learning_rate):
        """Apply one full-batch gradient descent update at an explicit rate."""
        rate = _number(learning_rate, "learning rate")
        if rate <= 0.0:
            raise ValueError("learning rate must be positive")
        self._check_model(model)
        try:
            slopes, intercept = self._rounded_gradient(model)
            weights = tuple(_finite(weight - _range_product(rate, change), "updated parameter")
                            for weight, change in zip(model.coefficients, slopes))
            updated_intercept = _finite(model.intercept - _range_product(rate, intercept), "updated parameter")
        except ValueError:
            # Recompute the complete update if an intermediate has left the normal range.
            slopes, intercept = self._exact_gradient(model)
            exact_rate = Fraction(rate)
            weights = tuple(_fraction_result(Fraction(weight) - exact_rate * change, "updated parameter")
                            for weight, change in zip(model.coefficients, slopes))
            updated_intercept = _fraction_result(Fraction(model.intercept) - exact_rate * intercept, "updated parameter")
        return LinearModel(weights, updated_intercept)

    def fit(self, *, rank_tolerance=1e-12):
        """Return the unique full-rank solution, or raise RankDeficientError."""
        tolerance = _number(rank_tolerance, "rank tolerance")
        if not 0.0 < tolerance < 1.0:
            raise ValueError("rank tolerance must be strictly between zero and one")
        # Append sqrt(n * ridge) I under the feature columns. The intercept is unpenalized.
        columns = [list(column) for column in zip(*self.features)]
        dimension = len(columns)
        rhs = list(self.targets)
        if self.fit_intercept:
            columns.append([1.0] * len(rhs))
        if self.ridge:
            penalty = math.sqrt(len(rhs)) * math.sqrt(self.ridge)
            for index, column in enumerate(columns):
                column.extend(penalty if index == row else 0.0 for row in range(dimension))
            rhs.extend([0.0] * dimension)
        design_scale = max(abs(value) for column in columns for value in column)
        if len(rhs) < len(columns) or design_scale == 0.0:
            raise RankDeficientError("insufficient numerical column rank")
        target_scale = max(map(abs, rhs)) or 1.0
        columns = [[value / design_scale for value in column] for column in columns]
        scaled_rhs = [value / target_scale for value in rhs]
        if any(value and abs(scaled) < float_info.min for value, scaled in zip(rhs, scaled_rhs)):
            # Keep the declared numerical rank test even when scaling the targets loses information.
            _qr_solve(columns, [0.0] * len(rhs), tolerance)
            solution = self._fit_exact()
        else:
            weights = _qr_solve(columns, scaled_rhs, tolerance)
            solution = tuple(_rescale(weight, target_scale, design_scale) for weight in weights)
        return LinearModel(solution[:dimension], solution[-1] if self.fit_intercept else 0.0)

    def _fit_exact(self):
        # Solve (XᵀX + n λ D) w = Xᵀy over the represented inputs.
        columns = [tuple(map(Fraction, column)) for column in zip(*self.features)]
        targets = tuple(map(Fraction, self.targets))
        dimension = len(columns)
        if self.fit_intercept:
            columns.append((Fraction(1),) * len(targets))
        penalty = len(targets) * Fraction(self.ridge)
        system = []
        for i, left in enumerate(columns):
            row = [earlier[i] for earlier in system]
            row.extend(sum(a * b for a, b in zip(left, right)) for right in columns[i:])
            if i < dimension:
                row[i] += penalty
            row.append(sum(a * y for a, y in zip(left, targets)))
            system.append(row)

        # A full-rank exact normal matrix is positive definite, so no row swaps are needed.
        width = len(system)
        for i, pivot_row in enumerate(system):
            pivot = pivot_row[i]
            if not pivot:
                raise RankDeficientError("insufficient exact column rank")
            for row in system[i + 1:]:
                factor = row[i] / pivot
                if factor:
                    for j in range(i + 1, width + 1):
                        row[j] -= factor * pivot_row[j]

        solution = [Fraction(0)] * width
        for i in reversed(range(width)):
            row = system[i]
            known = sum(row[j] * solution[j] for j in range(i + 1, width))
            solution[i] = (row[-1] - known) / row[i]
        return tuple(_fraction_result(value, "coefficient") for value in solution)


def _fraction_result(value, label):
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} is outside the finite float range") from exc


def _range_product(left, right):
    product = left * right
    if left and right and abs(product) < float_info.min:
        raise ValueError("product lost the normal float range")
    return product


def _gradient_coordinate(left, right, *, ridge=0.0, weight=0.0):
    total = _sum((_range_product(a, b) for a, b in zip(left, right)), "gradient sum")
    average = total / len(right)
    if total and abs(average) < float_info.min:
        raise ValueError("average lost the normal float range")
    return _sum((average, _range_product(ridge, weight)), "coefficient gradient") if ridge else average


def _qr_solve(columns, rhs, tolerance):
    order = list(range(len(columns)))
    first_norm = None
    for index in range(len(columns)):
        pivot = max(range(index, len(columns)), key=lambda column: math.hypot(*columns[column][index:]))
        columns[index], columns[pivot] = columns[pivot], columns[index]
        order[index], order[pivot] = order[pivot], order[index]
        tail = columns[index][index:]
        norm = math.hypot(*tail)
        if first_norm is None:
            first_norm = norm
        if norm <= tolerance * first_norm:
            raise RankDeficientError("insufficient numerical column rank")
        sign = math.copysign(1.0, tail[0])
        reflector = [value / norm for value in tail]
        reflector[0] += sign
        reflection_norm = math.hypot(*reflector)
        reflector = [value / reflection_norm for value in reflector]
        for column in (*columns[index + 1:], rhs):
            projection = math.fsum(value * column[row] for row, value in enumerate(reflector, index))
            for row, value in enumerate(reflector, index):
                column[row] -= 2.0 * projection * value
        columns[index][index] = -sign * norm

    result = [0.0] * len(columns)
    for row in reversed(range(len(columns))):
        known = _sum((columns[col][row] * result[order[col]] for col in range(row + 1, len(columns))),
                     "back substitution")
        result[order[row]] = _finite((rhs[row] - known) / columns[row][row], "coefficient")
    return result


def _rescale(weight, target_scale, design_scale):
    # Applying the exponent last avoids forming a scale ratio that can overflow.
    mantissa, exponent = math.frexp(weight)
    target, target_exp = math.frexp(target_scale)
    design, design_exp = math.frexp(design_scale)
    try:
        return math.ldexp(mantissa * target / design, exponent + target_exp - design_exp)
    except OverflowError as exc:
        raise ValueError("coefficient is outside the finite float range") from exc


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as handle:
            raw = handle.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("least-squares input exceeds 8 MiB")
        data = json.loads(raw, object_pairs_hook=_unique_fields)
        if not isinstance(data, dict) or data.get("schema") != "ml-foundations.least-squares/v1":
            raise ValueError("expected a least-squares v1 request")
        fields = {"schema", "features", "targets", "predict", "ridge", "fit_intercept", "rank_tolerance"}
        if data.keys() - fields:
            raise ValueError("unknown least-squares request fields")
        problem = LeastSquares(data["features"], data["targets"], ridge=data.get("ridge", 0.0),
                               fit_intercept=data.get("fit_intercept", True))
        model = problem.fit(rank_tolerance=data.get("rank_tolerance", 1e-12))
        queries = data.get("predict", [])
        if not isinstance(queries, list) or len(queries) > MAX_ROWS:
            raise ValueError(f"predict must be a list of at most {MAX_ROWS} feature rows")
        report = {"schema": "ml-foundations.least-squares-result/v1",
                  "coefficients": model.coefficients, "intercept": model.intercept,
                  "training_loss": problem.loss(model), "predictions": [model.predict(row) for row in queries]}
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return 0
    except (KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
