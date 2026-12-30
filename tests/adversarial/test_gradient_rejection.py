"""T2: malformed local objective records and unsafe numeric inputs."""

from dataclasses import replace
import math
import unittest

from ml_foundations import (
    ObjectiveConfig, Token, Trajectory, accumulated_gradient, compare_gradients,
    finite_difference, gradient, loss, prepare_batch,
)


class RejectionTests(unittest.TestCase):
    def setUp(self):
        self.token = Token((1.0,), 1)
        self.row = Trajectory((self.token,), reward=1.0)
        self.batch = prepare_batch((self.row,))

    def test_bad_input_records_are_rejected(self):
        invalid = (
            (), [], "trajectory", (None,),
            (replace(self.row, tokens=[]),),
            (replace(self.row, tokens=()),),
            (replace(self.row, tokens=(replace(self.token, features=[]),)),),
            (replace(self.row, tokens=(replace(self.token, features=()),)),),
            (replace(self.row, tokens=(replace(self.token, features=(float("nan"),)),)),),
            (replace(self.row, tokens=(replace(self.token, features=(True,)),)),),
            (replace(self.row, tokens=(replace(self.token, mask=1),)),),
            (replace(self.row, tokens=(replace(self.token, action=True),)),),
            (replace(self.row, tokens=(replace(self.token, action=2),)),),
            (replace(self.row, tokens=(replace(self.token, action=0.0),)),),
            (replace(self.row, tokens=(replace(self.token, reference_probability=0.0),)),),
            (replace(self.row, tokens=(replace(self.token, reference_probability=1.0),)),),
            (replace(self.row, tokens=(replace(self.token, reference_probability=float("nan")),)),),
            (replace(self.row, tokens=(replace(self.token, mask=False),)),),
            (replace(self.row, weight=-1.0),),
            (replace(self.row, weight=0.0),),
            (replace(self.row, weight=True),),
            (replace(self.row, reward=float("inf")),),
            (replace(self.row, reward=True),),
            (self.row, replace(self.row, tokens=(replace(self.token, features=(1.0, 2.0)),))),
            (self.row, replace(self.row, tokens=(replace(self.token, mask=False),), weight=0.0)),
        )
        for records in invalid:
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    prepare_batch(records)

    def test_masked_and_zero_weight_inputs_still_need_structural_validity(self):
        for row in (
            replace(self.row, tokens=(self.token, replace(self.token, mask=False, features=(float("nan"),)))),
            replace(self.row, tokens=(replace(self.token, action=2),), weight=0.0),
        ):
            with self.assertRaises(ValueError):
                prepare_batch((self.row, row))

    def test_bad_configs_are_rejected(self):
        for config in (
            None, ObjectiveConfig(reduction="unknown"), ObjectiveConfig(reward_normalization="unknown"),
            ObjectiveConfig(kl_coefficient=-1.0), ObjectiveConfig(kl_coefficient=True),
            ObjectiveConfig(kl_coefficient=float("nan")), ObjectiveConfig(normalization_epsilon=0.0),
            ObjectiveConfig(normalization_epsilon=float("inf")),
        ):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    prepare_batch((self.row,), config)

    def test_invalid_params_are_rejected(self):
        for params in ((), (1.0, 2.0), (True,), (float("inf"),), "1", (10**1000,)):
            for evaluator in (loss, gradient, finite_difference):
                with self.subTest(params=params, evaluator=evaluator.__name__):
                    with self.assertRaises(ValueError):
                        evaluator(self.batch, params)

    def test_nonfinite_dot_and_objective_are_rejected(self):
        large_features = prepare_batch((replace(self.row, tokens=(Token((1e308,), 1),)),))
        with self.assertRaisesRegex(ValueError, "dot product"):
            loss(large_features, (1e308,))
        mixed_signs = prepare_batch((replace(self.row, tokens=(Token((2.0, 2.0, -2.0), 1),)),))
        for evaluate in (loss, gradient):
            with self.assertRaisesRegex(ValueError, "dot product"):
                evaluate(mixed_signs, (math.ldexp(1.0, 1023),) * 3)
        huge_reward = prepare_batch((replace(self.row, reward=1e308),))
        with self.assertRaises(ValueError):
            loss(huge_reward, (-1000.0,))
        with self.assertRaises(ValueError):
            gradient(huge_reward, (-1000.0,))

    def test_bad_difference_steps_and_tolerances_are_rejected(self):
        for step in (0.0, -1.0, True, float("inf")):
            with self.assertRaises(ValueError):
                finite_difference(self.batch, (0.0,), step)
        with self.assertRaisesRegex(ValueError, "not resolvable"):
            finite_difference(self.batch, (1e308,))
        with self.assertRaises(ValueError):
            compare_gradients(self.batch, (0.0,), absolute_tolerance=-1.0)

    def test_partitions_must_cover_every_sequence_once(self):
        batch = prepare_batch((self.row, replace(self.row, weight=0.0)))
        for partitions in ((), ((0,),), ((0,), (0, 1)), ((0,), (2,)), ((0,), (True,)), None, (0, 1)):
            with self.subTest(partitions=partitions):
                with self.assertRaises(ValueError):
                    accumulated_gradient(batch, (0.0,), partitions)
        self.assertEqual(accumulated_gradient(batch, (0.0,), ((1,), (0,))), gradient(batch, (0.0,)))


if __name__ == "__main__":
    unittest.main()
