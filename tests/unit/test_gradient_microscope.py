"""T2: synthetic hand references and finite differences, no services or data."""

from dataclasses import FrozenInstanceError, replace
from decimal import Context, Decimal, localcontext
import math
import unittest
from unittest.mock import patch

from ml_foundations import (
    ObjectiveConfig, Token, Trajectory, accumulated_gradient, compare_gradients,
    finite_difference, gradient, loss, prepare_batch,
)


def example_trajectories():
    return (
        Trajectory((Token((1.0, 0.5), 1, reference_probability=0.25),
                    Token((-0.8, 2.0), 0, reference_probability=0.7),
                    Token((1e308, 1e308), 1, mask=False)), reward=1.0, weight=2.0),
        Trajectory((Token((0.3, -0.2), 0, reference_probability=0.9),
                    Token((2.0, 1.0), 1, reference_probability=0.4),
                    Token((0.5, -1.0), 1, reference_probability=0.6)), reward=3.0, weight=0.5),
        Trajectory((Token((1e308, 1e308), 1),), reward=1e308, weight=0.0),
    )


class GradientMicroscopeTests(unittest.TestCase):
    def test_single_token_policy_gradient_hand_reference(self):
        batch = prepare_batch((Trajectory((Token((2.0, -1.0), 1),), reward=3.0),))
        self.assertAlmostEqual(loss(batch, (0.0, 0.0)), 3.0 * math.log(2.0))
        self.assertEqual(gradient(batch, (0.0, 0.0)), (-3.0, 1.5))

    def test_negative_reward_is_an_advantage_not_an_invalid_weight(self):
        batch = prepare_batch((Trajectory((Token((1.0,), 1),), reward=-2.0),))
        self.assertEqual(gradient(batch, (0.0,)), (1.0,))
        self.assertLess(loss(batch, (0.0,)), 0.0)

    def test_unequal_length_weighted_reductions_have_distinct_hand_gradients(self):
        trajectories = (
            Trajectory((Token((1.0,), 1),), reward=1.0, weight=1.0),
            Trajectory((Token((1.0,), 0),) * 3, reward=1.0, weight=2.0),
        )
        expected = {"token_mean": 5.0 / 14.0, "sequence_mean": 1.0 / 6.0, "sequence_sum": 5.0 / 6.0}
        for reduction, reference in expected.items():
            with self.subTest(reduction=reduction):
                batch = prepare_batch(trajectories, ObjectiveConfig(reduction=reduction))
                self.assertAlmostEqual(gradient(batch, (0.0,))[0], reference)
                expected_loss = (7.0 / 3.0 if reduction == "sequence_sum" else 1.0) * math.log(2.0)
                self.assertAlmostEqual(loss(batch, (0.0,)), expected_loss)

    def test_forward_kl_hand_reference(self):
        batch = prepare_batch((Trajectory((Token((1.0,), 1, reference_probability=0.25),), reward=0.0),),
                              ObjectiveConfig(kl_coefficient=1.0))
        self.assertAlmostEqual(loss(batch, (0.0,)), 0.5 * math.log(4.0 / 3.0))
        self.assertAlmostEqual(gradient(batch, (0.0,))[0], math.log(3.0) / 4.0)

    def test_reference_equal_to_policy_has_zero_kl_derivative(self):
        logit = math.log(3.0)
        batch = prepare_batch((Trajectory((Token((1.0,), 0, reference_probability=0.75),), reward=0.0),),
                              ObjectiveConfig(kl_coefficient=2.0))
        self.assertAlmostEqual(loss(batch, (logit,)), 0.0)
        self.assertAlmostEqual(gradient(batch, (logit,))[0], 0.0)

    def test_global_weighted_reward_moments_ignore_lengths_and_zero_weights(self):
        trajectories = (
            Trajectory((Token((1.0,), 1),) * 3, reward=1.0, weight=1.0),
            Trajectory((Token((1.0,), 0),), reward=3.0, weight=3.0),
            Trajectory((Token((1.0,), 1),), reward=999.0, weight=0.0),
        )
        centered = prepare_batch(trajectories, ObjectiveConfig(reward_normalization="center"))
        self.assertEqual(centered.reward_mean, 2.5)
        self.assertEqual(centered.reward_variance, 0.75)
        self.assertEqual(centered.advantages, (-1.5, 0.5, 0.0))
        standardized = prepare_batch(trajectories, ObjectiveConfig(reward_normalization="standardize", normalization_epsilon=0.25))
        self.assertEqual(standardized.advantages, (-1.5, 0.5, 0.0))  # sqrt(.75 + .25) = 1

    def test_constant_rewards_center_to_zero_with_finite_variance_floor(self):
        batch = prepare_batch((Trajectory((Token((1.0,), 1),), 7.0),
                               Trajectory((Token((2.0,), 0),), 7.0, weight=3.0)),
                              ObjectiveConfig(reward_normalization="standardize"))
        self.assertEqual(batch.advantages, (0.0, 0.0))
        self.assertEqual(batch.reward_variance, 0.0)
        self.assertEqual(gradient(batch, (0.3,)), (0.0,))

    def test_masked_padding_does_not_affect_objective_or_normalizers(self):
        original = (Trajectory((Token((1.0,), 1, reference_probability=0.3),), 1.0, weight=2.0),
                    Trajectory((Token((2.0,), 0, reference_probability=0.8),), 3.0, weight=1.0))
        padded = tuple(replace(row, tokens=row.tokens + (Token((1e308,), 0, mask=False),) * 7) for row in original)
        for reduction in ("token_mean", "sequence_mean", "sequence_sum"):
            config = ObjectiveConfig(reduction, "standardize", kl_coefficient=0.4)
            left, right = prepare_batch(original, config), prepare_batch(padded, config)
            self.assertEqual(left.reward_mean, right.reward_mean)
            self.assertEqual(left.advantages, right.advantages)
            self.assertEqual(loss(left, (0.2,)), loss(right, (0.2,)))
            self.assertEqual(gradient(left, (0.2,)), gradient(right, (0.2,)))

    def test_all_reductions_normalizations_and_kl_match_scalar_differences(self):
        for reduction in ("token_mean", "sequence_mean", "sequence_sum"):
            for normalization in ("none", "center", "standardize"):
                for beta in (0.0, 0.3):
                    with self.subTest(reduction=reduction, normalization=normalization, beta=beta):
                        batch = prepare_batch(example_trajectories(), ObjectiveConfig(reduction, normalization, beta))
                        diagnostics = compare_gradients(batch, (0.2, -0.4), absolute_tolerance=1e-8, relative_tolerance=1e-6)
                        self.assertTrue(diagnostics["passed"], diagnostics)

    def test_accumulation_keeps_global_stats_and_reduction_coefficients(self):
        for reduction in ("token_mean", "sequence_mean", "sequence_sum"):
            for normalization in ("none", "center", "standardize"):
                batch = prepare_batch(example_trajectories(), ObjectiveConfig(reduction, normalization, kl_coefficient=0.3))
                whole = gradient(batch, (0.2, -0.4))
                for partition in (((0,), (1,), (2,)), ((2, 0), (), (1,)), ((1, 0, 2),)):
                    accumulated = accumulated_gradient(batch, (0.2, -0.4), partition)
                    for left, right in zip(whole, accumulated):
                        self.assertAlmostEqual(left, right, places=14)

    def test_accumulation_keeps_terms_that_cancel_across_microbatches(self):
        large = float(2**54)
        rows = tuple(Trajectory((Token((feature,), 0),), reward=8.0)
                     for feature in (large, 1.0, -large, 0.0))
        batch = prepare_batch(rows)
        self.assertEqual(gradient(batch, (0.0,)), (1.0,))
        for groups in (((0, 1), (2, 3)), ((2, 1), (), (0, 3)), ((2,), (3, 0), (1,))):
            with self.subTest(groups=groups):
                self.assertEqual(accumulated_gradient(batch, (0.0,), groups), (1.0,))

    def test_accumulation_preserves_source_order_through_large_cancellation(self):
        rows = tuple(Trajectory((Token((feature,), 0),), reward=8.0)
                     for feature in (1e308, -1e308, 1e308, -1e308))
        batch = prepare_batch(rows)
        self.assertEqual(gradient(batch, (0.0,)), (0.0,))
        self.assertEqual(accumulated_gradient(batch, (0.0,), ((0, 2), (1, 3))), (0.0,))

    def test_microbatch_local_centering_is_a_different_objective(self):
        trajectories = (Trajectory((Token((1.0,), 1),), reward=1.0),
                        Trajectory((Token((2.0,), 1),), reward=3.0))
        config = ObjectiveConfig(reward_normalization="center")
        global_batch = prepare_batch(trajectories, config)
        self.assertEqual(gradient(global_batch, (0.0,)), (-0.25,))
        local_sum = sum(gradient(prepare_batch((row,), config), (0.0,))[0] for row in trajectories)
        self.assertEqual(local_sum, 0.0)
        self.assertEqual(accumulated_gradient(global_batch, (0.0,), ((0,), (1,))), (-0.25,))

    def test_finite_difference_does_not_call_analytic_gradient(self):
        batch = prepare_batch((Trajectory((Token((1.0,), 1),), reward=1.0),))
        with patch("ml_foundations.gradient_microscope.gradient", side_effect=AssertionError("analytic path used")):
            self.assertAlmostEqual(finite_difference(batch, (0.0,))[0], -0.5, places=8)

    def test_saturated_logits_remain_finite_for_opposing_actions(self):
        for parameter, action, expected in ((1000.0, 0, 2.0), (-1000.0, 1, -2.0)):
            batch = prepare_batch((Trajectory((Token((1.0,), action),), reward=2.0),), ObjectiveConfig(kl_coefficient=0.4))
            self.assertTrue(math.isfinite(loss(batch, (parameter,))))
            self.assertEqual(gradient(batch, (parameter,)), (expected,))
            self.assertTrue(compare_gradients(batch, (parameter,), step=1e-3)["passed"])

    def test_finite_logit_survives_out_of_range_products_and_subtotals(self):
        huge = math.ldexp(1.0, 1023)
        for features in ((2.0, -2.0, 1.0), (1.0, 1.0, -1.0, -1.0, 1.0)):
            for tail, probability in ((0.0, 0.5), (math.log(3.0), 0.75)):
                with self.subTest(features=features, tail=tail):
                    batch = prepare_batch((Trajectory((Token(features, 1),), reward=1.0),))
                    parameters = (huge,) * (len(features) - 1) + (tail,)
                    self.assertAlmostEqual(loss(batch, parameters), -math.log(probability))
                    for actual, feature in zip(gradient(batch, parameters), features, strict=True):
                        self.assertAlmostEqual(actual, (probability - 1) * feature)

    def test_easy_saturated_action_retains_small_nonzero_score_gradient(self):
        batch = prepare_batch((Trajectory((Token((1.0,), 1),), reward=1.0),))
        expected = -math.exp(-40.0) / (1.0 + math.exp(-40.0))
        self.assertLess(gradient(batch, (40.0,))[0], 0.0)
        self.assertAlmostEqual(gradient(batch, (40.0,))[0] / expected, 1.0)
        self.assertTrue(compare_gradients(batch, (40.0,), step=1e-3, absolute_tolerance=1e-24, relative_tolerance=1e-6)["passed"])

    def test_saturated_policy_score_is_scaled_before_rounding(self):
        feature = math.ldexp(1.0, 1000)
        for magnitude in (708.0, 740.0, 750.0, 800.0, 3000.0):
            for sign, action in ((1, 1), (-1, 0)):
                with self.subTest(logit=sign * magnitude, action=action):
                    batch = prepare_batch((Trajectory((Token((feature, -feature, 1.0), action),), reward=1.0),))
                    params = (math.ldexp(sign * magnitude, -1000), 0.0, 0.0)
                    with localcontext(Context(prec=110)):
                        odds = Decimal(-magnitude).exp()
                        score = -sign * odds / (1 + odds)
                        expected = tuple(float(score * Decimal(x)) for x in (feature, -feature, 1.0))
                    actual = gradient(batch, params)
                    for value, reference in zip(actual, expected):
                        self.assertTrue(math.isclose(value, reference, rel_tol=2e-15), (value, reference))
                    self.assertEqual(accumulated_gradient(batch, params, ((0,),)), actual)

    def test_saturated_kl_tail_survives_reduction_and_feature_scaling(self):
        beta = math.ldexp(1.0, 300)
        feature = math.ldexp(1.0, 1000)
        for signed_logit in (-800, 800):
            with self.subTest(logit=signed_logit):
                batch = prepare_batch((
                    Trajectory((Token((feature, 1.0), 1),), reward=0.0, weight=1.0),
                    Trajectory((Token((feature, 0.0), 0),), reward=0.0, weight=3.0),
                ), ObjectiveConfig(kl_coefficient=beta))
                params = (math.ldexp(signed_logit, -1000), 0.0)
                with localcontext(Context(prec=110)):
                    # Derivative of KL with respect to log-odds at reference r=1/2.
                    tail = Decimal(-800).exp()
                    delta = Decimal(beta) * signed_logit * tail / (1 + tail)**2
                    expected = (float(delta * Decimal(feature)), float(delta / 4))
                with localcontext(Context(prec=3)):
                    actual = gradient(batch, params)
                    self.assertEqual(accumulated_gradient(batch, params, ((1,), (0,))), actual)
                for value, reference in zip(actual, expected):
                    self.assertTrue(math.isclose(value, reference, rel_tol=2e-15), (value, reference))

    def test_saturated_policy_and_kl_keep_the_residual_after_leading_terms_cancel(self):
        feature = math.ldexp(1.0, 1000)
        beta = math.ldexp(1.0, 992)
        reward = 768 * beta
        for sign, action in ((1, 1), (-1, 0)):
            with self.subTest(action=action):
                batch = prepare_batch((Trajectory((Token((feature,), action),), reward=reward),),
                                      ObjectiveConfig(kl_coefficient=beta))
                params = (math.ldexp(sign * 768, -1000),)
                with localcontext(Context(prec=110)):
                    odds = Decimal(-768).exp()
                    expected = float(-sign * Decimal(reward) * Decimal(feature) * (odds / (1 + odds))**2)
                (actual,) = gradient(batch, params)
                self.assertTrue(math.isclose(actual, expected, rel_tol=2e-15), (actual, expected))

    def test_zero_weight_and_masked_tokens_are_not_evaluated(self):
        batch = prepare_batch((Trajectory((Token((0.0,), 0), Token((1e308,), 1, mask=False)), reward=1.0),
                               Trajectory((Token((1e308,), 1),), reward=1e308, weight=0.0)))
        self.assertAlmostEqual(loss(batch, (1e308,)), math.log(2.0))
        self.assertEqual(gradient(batch, (1e308,)), (0.0,))
        self.assertEqual(len(batch.contributions), 1)

    def test_large_equal_external_weights_do_not_overflow_normalization(self):
        rows = (Trajectory((Token((1.0,), 1),), reward=1.0, weight=1e308),
                Trajectory((Token((1.0,), 0),), reward=1.0, weight=1e308))
        batch = prepare_batch(rows)
        self.assertEqual(gradient(batch, (0.0,)), (0.0,))
        self.assertAlmostEqual(loss(batch, (0.0,)), math.log(2.0))

    def test_prepared_records_are_immutable_and_detached(self):
        batch = prepare_batch((Trajectory((Token((1.0,), 1),), reward=2.0),))
        with self.assertRaises(FrozenInstanceError):
            batch.advantages = (0.0,)
        with self.assertRaises(FrozenInstanceError):
            batch.contributions[0].coefficient = 99.0
        advantages = batch.advantages
        loss(batch, (1.0,))
        loss(batch, (-1.0,))
        self.assertEqual(batch.advantages, advantages)


if __name__ == "__main__":
    unittest.main()
