from dataclasses import FrozenInstanceError
from pathlib import Path
import json
import math
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from ml_foundations.least_squares import LeastSquares, LinearModel, RankDeficientError


class LeastSquaresTests(unittest.TestCase):
    def test_two_point_loss_gradient_update_and_fit(self):
        problem = LeastSquares([[0], [1]], [0, 2])
        origin = LinearModel([0], 0)
        self.assertAlmostEqual(problem.loss(origin), 1.0)
        self.assertEqual(problem.gradient(origin), LinearModel([-1], -1))
        updated = problem.step(origin, 0.1)
        self.assertEqual(updated, LinearModel([0.1], 0.1))
        self.assertAlmostEqual(problem.loss(updated), 0.8125)
        fitted = problem.fit()
        self.assertAlmostEqual(fitted.coefficients[0], 2)
        self.assertAlmostEqual(fitted.intercept, 0)
        self.assertAlmostEqual(fitted.predict([3]), 6)

    def test_large_step_increases_loss_while_small_step_decreases_it(self):
        problem = LeastSquares([[0], [1]], [0, 2])
        models = [LinearModel([0]), LinearModel([0])]
        for _ in range(6):
            for i, (rate, compare) in enumerate(((0.1, self.assertLess), (2, self.assertGreater))):
                current = models[i]
                models[i] = problem.step(current, rate)
                compare(problem.loss(models[i]), problem.loss(current))

    def test_ridge_penalizes_slope_and_preserves_intercept(self):
        problem = LeastSquares([[-1], [1]], [1, 5], ridge=1)
        fitted = problem.fit()
        self.assertAlmostEqual(fitted.coefficients[0], 1)
        self.assertAlmostEqual(fitted.intercept, 3)
        self.assertAlmostEqual(problem.loss(fitted), 1)
        self.assertAlmostEqual(problem.gradient(fitted).coefficients[0], 0)
        self.assertAlmostEqual(problem.gradient(fitted).intercept, 0)
        self.assertAlmostEqual(problem.loss(LinearModel([0], 3)), 2)

    def test_column_pivots_are_undone_in_result_and_row_order_preserves_predictions(self):
        features = [[0, 10], [1, 15], [-2, 6], [4, -11]]
        targets = [3 + 2 * row[0] - row[1] for row in features]
        for rows, ys in ((features, targets), (features[::-1], targets[::-1])):
            model = LeastSquares(rows, ys).fit()
            self.assertAlmostEqual(model.coefficients[0], 2)
            self.assertAlmostEqual(model.coefficients[1], -1)
            self.assertAlmostEqual(model.intercept, 3)
            self.assertAlmostEqual(model.predict([5, 13]), 0)

    def test_collinear_and_underdetermined_ols_are_explicit_ridge_fits_both(self):
        for features, targets in (([[1, 1], [2, 2], [3, 3]], [2, 4, 6]), ([[1, 1]], [2])):
            with self.subTest(features=features):
                with self.assertRaises(RankDeficientError):
                    LeastSquares(features, targets, fit_intercept=False).fit()
                model = LeastSquares(features, targets, ridge=1, fit_intercept=False).fit()
                self.assertAlmostEqual(model.coefficients[0], model.coefficients[1])
                self.assertEqual(model.intercept, 0)

    def test_intercept_policy_rejects_models_that_shift_a_no_intercept_objective(self):
        problem = LeastSquares([[1], [2], [3]], [2, 4, 6], fit_intercept=False)
        self.assertAlmostEqual(problem.fit().coefficients[0], 2)
        self.assertEqual(problem.fit().intercept, 0)
        self.assertEqual(problem.gradient(LinearModel([0])).intercept, 0)
        with self.assertRaisesRegex(ValueError, "intercept must be zero"):
            problem.loss(LinearModel([0], 1))

    def test_near_collinearity_detects_threshold_and_handles_a_clearer_perturbation(self):
        for delta, rejected in ((2**-28, False), (2**-45, True)):
            with self.subTest(delta=delta):
                features = [[1, 1], [1, 1 + delta], [1, 1 - delta]]
                problem = LeastSquares(features, [1, 1 - delta, 1 + delta], fit_intercept=False)
                if rejected:
                    with self.assertRaises(RankDeficientError):
                        problem.fit()
                    model = problem.fit(rank_tolerance=1e-16)
                    self.assertLess(abs(model.predict([1, 1]) - 1), 1e-12)
                else:
                    model = problem.fit()
                    self.assertLess(abs(model.coefficients[0] - 2), 1e-6)
                    self.assertLess(abs(model.coefficients[1] + 1), 1e-6)

    def test_analytic_gradient_matches_independent_scalar_differences(self):
        points = [[0.2, 5], [1, -2], [-4, 0.25], [1.5, -0.25]]
        for ridge, fit_intercept in ((0.0, True), (0.3, True), (0.3, False)):
            problem = LeastSquares(points, [4, -7, 0, 1.5], ridge=ridge, fit_intercept=fit_intercept)
            params = (1.3, -0.7, 2 if fit_intercept else 0)
            grad = problem.gradient(LinearModel(params[:2], params[-1]))
            for i, analytic in enumerate((*grad.coefficients, grad.intercept) if fit_intercept else grad.coefficients):
                perturbation = 2e-5
                left, right = list(params), list(params)
                left[i] -= perturbation
                right[i] += perturbation
                numerical = (problem.loss(LinearModel(right[:2], right[-1])) -
                             problem.loss(LinearModel(left[:2], left[-1]))) / (2 * perturbation)
                self.assertAlmostEqual(analytic, numerical, places=8)

    def test_uniform_scaling_does_not_change_slope_or_silently_overflow(self):
        for scale in (1e-150, 1e150, 1e307):
            problem = LeastSquares([[scale], [scale * 2]], [scale * 2, scale * 4], fit_intercept=False)
            self.assertAlmostEqual(problem.fit().coefficients[0], 2)
        problem = LeastSquares([[1e-307]], [1e307], fit_intercept=False)
        with self.assertRaisesRegex(ValueError, "coefficient"):
            problem.fit()

    def test_wide_target_range_preserves_both_coefficients_with_or_without_ridge(self):
        large, small = 2.**1023, 2.**-1022
        design = [[1, 0], [0, 1]]
        targets = [large, small]
        for ridge, factor in ((0, 1), (0.5, 0.5)):
            for rows, labels in ((design, targets), (design[::-1], targets[::-1])):
                with self.subTest(ridge=ridge, labels=labels):
                    fitted = LeastSquares(rows, labels, ridge=ridge, fit_intercept=False).fit()
                    self.assertEqual(fitted, LinearModel([large * factor, small * factor]))
        with self.assertRaises(RankDeficientError):
            LeastSquares([[1, 1], [0, 0]], targets, fit_intercept=False).fit()
        with self.assertRaisesRegex(ValueError, "coefficient"):
            LeastSquares([[0.5, 0], [0, 1]], targets, fit_intercept=False).fit()
        smallest = math.ulp(0.0)
        self.assertEqual(LeastSquares(design, [large, smallest], fit_intercept=False).fit(),
                         LinearModel([large, smallest]))

    def test_wide_target_ridge_preserves_the_unpenalized_intercept(self):
        large, small = 2.**1023, 2.**-1022
        design = [[-1, 0], [1, 0], [0, -1], [0, 1]]
        targets = [-large, large, small, 3 * small]
        fitted = LeastSquares(design, targets, ridge=0.5).fit()
        self.assertEqual(fitted, LinearModel([large / 2, small / 2], small))

    def test_affine_residual_subtracts_the_target_before_rounding(self):
        large = 2.**1023
        problem = LeastSquares([[1]], [large])
        model = LinearModel([1], large)
        self.assertEqual(model.predict([1]), large)
        self.assertAlmostEqual(problem.loss(model), 0.5, places=14)
        self.assertEqual(problem.gradient(model), LinearModel([1], 1))
        self.assertEqual(problem.step(model, 1), LinearModel([0], large))

    def test_finite_reduced_gradient_survives_overflow_and_subnormal_residual(self):
        overflow = LeastSquares([[1e308], [0]], [-2, 0], fit_intercept=False)
        self.assertEqual(overflow.gradient(LinearModel([0])).coefficients[0], 1e308)
        subnormal = LeastSquares([[1e308], [1e308]], [-5e-324, -5e-324])
        gradient = subnormal.gradient(LinearModel([0]))
        self.assertEqual(gradient.coefficients[0], 1e308 * 5e-324)
        self.assertEqual(gradient.intercept, 5e-324)

    def test_oversized_products_cancel_before_conversion_to_a_gradient(self):
        origin = LinearModel([0])
        for features, targets in (([[1e308], [1e308], [3]], [-10, 10, -2]),
                                 ([[3], [1e308], [1e308]], [-2, 10, -10])):
            with self.subTest(targets=targets):
                problem = LeastSquares(features, targets)
                self.assertEqual(problem.gradient(origin), LinearModel([2], 2 / 3))
                self.assertEqual(problem.step(origin, 0.5), LinearModel([-1], -1 / 3))

    def test_complete_ridge_coordinate_can_fit_when_both_terms_overflow(self):
        model = LinearModel([2], -4)
        problem = LeastSquares([[2]], [1e308], ridge=1e308)
        self.assertEqual(problem.gradient(model), LinearModel([0], -1e308))
        with self.assertRaisesRegex(ValueError, "gradient coordinate"):
            LeastSquares([[2]], [-1e308]).gradient(LinearModel([0]))

    def test_prediction_and_objective_survive_cancellation_of_oversized_products(self):
        row = [2, 2, 1]
        model = LinearModel([1e308, -1e308, 2])
        self.assertEqual(model.predict(row), 2)
        problem = LeastSquares([row], [1])
        self.assertAlmostEqual(problem.loss(model), 0.5)
        self.assertEqual(problem.gradient(model), LinearModel([2, 2, 1], 1))

    def test_prediction_fallback_includes_intercept_after_sum_overflow(self):
        model = LinearModel([1e308, 1e308, -1e308, -1e308], 3)
        self.assertEqual(model.predict([1] * 4), 3)
        with self.assertRaisesRegex(ValueError, "prediction"):
            LinearModel([1e308, 1e308]).predict([1, 1])

    def test_residual_can_be_finite_even_when_prediction_cannot_be_returned(self):
        model = LinearModel([1e308], 1e308)
        with self.assertRaisesRegex(ValueError, "prediction"):
            model.predict([1])
        problem = LeastSquares([[1]], [1e308])
        self.assertEqual(problem.gradient(model), LinearModel([1e308], 1e308))
        with self.assertRaisesRegex(ValueError, "nonfinite loss"):
            problem.loss(model)
        with self.assertRaisesRegex(ValueError, "gradient coordinate"):
            LeastSquares([[1]], [-1e308]).gradient(model)

    def test_gradient_reduces_an_oversized_residual_before_rounding(self):
        large, small = 2.0**1023, 2.0**-1023
        problem = LeastSquares([[small], [small]], [-large, large])
        model = LinearModel([0], large)
        self.assertEqual(problem.gradient(model), LinearModel([1], large))
        self.assertEqual(problem.step(model, 1), LinearModel([-1], 0))
        with self.assertRaisesRegex(ValueError, "residual"):
            problem.loss(model)

    def test_step_can_return_a_finite_parameter_when_the_gradient_cannot_be_returned(self):
        large = 2.0**1023
        problem = LeastSquares([[2]], [0], fit_intercept=False)
        model = LinearModel([large / 2])
        with self.assertRaisesRegex(ValueError, "gradient coordinate"):
            problem.gradient(model)
        self.assertEqual(problem.step(model, 0.25), LinearModel([0]))
        self.assertEqual(problem.step(model, 0.125), LinearModel([large / 4]))
        with self.assertRaisesRegex(ValueError, "updated parameter"):
            problem.step(model, 2)

    def test_later_scales_can_recover_underflowed_residuals_and_gradient_products(self):
        tiny, large = 2.0**-750, 2.0**1023
        problem = LeastSquares([[tiny, large]], [0], fit_intercept=False)
        gradient = problem.gradient(LinearModel([tiny, 0]))
        self.assertEqual(gradient, LinearModel([0, 2.0**-477]))

        feature = 2.0**-600
        problem = LeastSquares([[feature]], [-feature], fit_intercept=False)
        origin = LinearModel([0])
        self.assertEqual(problem.gradient(origin), origin)
        self.assertEqual(problem.step(origin, large), LinearModel([-2.0**-177]))

    def test_prediction_retains_subnormal_sum_of_individually_underflowed_products(self):
        model = LinearModel([2.0**-475, 2.0**-475])
        self.assertEqual(model.predict([2.0**-600, 2.0**-600]), 2.0**-1074)

    def test_step_checks_the_completed_update_instead_of_the_scaled_gradient(self):
        model = LinearModel([1e308])
        problem = LeastSquares([[1]], [0], fit_intercept=False)
        self.assertEqual(problem.step(model, 2), LinearModel([-1e308]))
        with self.assertRaisesRegex(ValueError, "updated parameter"):
            problem.step(model, 3)

    def test_inputs_are_frozen_and_bad_dimensions_numbers_and_config_reject(self):
        features, targets = [[0], [1]], [0, 2]
        problem = LeastSquares(features, targets)
        features[0][0], targets[0] = 7, 11
        self.assertEqual((problem.features, problem.targets), (((0.0,), (1.0,)), (0.0, 2.0)))
        with self.assertRaises(FrozenInstanceError):
            problem.ridge = 2
        for bad_features, bad_targets in (
            ([], []), ([[1], []], [1, 2]), ([[1], [0, 2]], [1, 2]), ([[1]], [1, 2]),
            ([[True]], [1]), ([[math.inf]], [1]), ([[10**1000]], [1]), ([[0]], [math.nan]),
            ([[0] * 33], [0]), ([[0]] * 4097, [0] * 4097),
        ):
            with self.subTest(shape=(len(bad_features), len(bad_targets))), self.assertRaises(ValueError):
                LeastSquares(bad_features, bad_targets)
        for bad in (-1, math.inf, True):
            with self.assertRaises(ValueError):
                LeastSquares([[1]], [1], ridge=bad)
        with self.assertRaises(ValueError):
            LeastSquares([[1]], [1], fit_intercept=1)
        with self.assertRaises(ValueError):
            LinearModel([1]).predict([1, 2])
        with self.assertRaises(ValueError):
            LinearModel([1e308]).predict([2])
        with self.assertRaises(ValueError):
            problem.fit(rank_tolerance=0)
        with self.assertRaises(ValueError):
            problem.step(LinearModel([1]), 0)

    def test_cli_success_and_rejections_are_exclusive(self):
        command = [sys.executable, "-B", "-m", "ml_foundations.least_squares"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "case.json"
            fixture = {"schema": "ml-foundations.least-squares/v1",
                       "features": [[-1], [1]], "targets": [1, 5], "ridge": 1,
                       "predict": [[0], [2]]}
            path.write_text(json.dumps(fixture))
            process = subprocess.run([*command, str(path)], capture_output=True, timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["schema"], "ml-foundations.least-squares-result/v1")
            self.assertAlmostEqual(report["predictions"][0], 3)
            self.assertAlmostEqual(report["predictions"][1], 5)
            malformed = [
                (json.dumps(dict(fixture, features=[[0], [0]], ridge=0)), b"rank"),
                (json.dumps(dict(fixture, targets=[1, math.inf])), b"finite"),
                (json.dumps(dict(fixture, extra=True)), b"unknown"),
                (json.dumps(fixture).replace('"ridge":', '"ridge": 0, "ridge":'), b"duplicate"),
            ]
            for text, message in malformed:
                with self.subTest(message=message):
                    path.write_text(text)
                    process = subprocess.run([*command, str(path)], capture_output=True, timeout=10)
                    self.assertEqual(process.returncode, 2, process.stderr)
                    self.assertEqual(process.stdout, b"")
                    self.assertIn(message, process.stderr)
