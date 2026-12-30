"""Synthetic, fixed CPU examples."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ml_foundations import classification as c


ROOT = Path(__file__).resolve().parents[2]


class Classification(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "docs/roadmap/classification-v1.json").read_bytes())
        self.batch = {k: self.data[k] for k in ("x", "weights", "bias", "labels", "active")}

    def test_worked_values_replay_and_ties(self):
        before = copy.deepcopy(self.data)
        report = c.worked(self.data)
        self.assertTrue(report["passed"])
        self.assertEqual(report["initial"]["predictions"], [0, 0, 0])
        self.assertEqual(report, c.worked(self.data))
        self.assertEqual(before, self.data)
        self.assertLess(report["trace"][1], report["trace"][0])

    def test_translation_mask_and_saturation(self):
        ref = c.evaluate(**self.batch)
        for change in (dict(weights=[[1000]*3, [0]*3]),
                       dict(x=self.batch["x"][:2], labels=[0, 2], active=[True]*2)):
            other = c.evaluate(**dict(self.batch, **change))
            for key in ("mean_nll", "gradient_weights", "gradient_bias"):
                self.assertEqual(ref[key], other[key])
        result = c.evaluate([[1]], [[1000, 0, -1000]], [0]*3, [2], [True])
        self.assertEqual(result["mean_nll"], 2000)

    def test_invalid_before_update(self):
        for change, why in ((dict(x=[[1], [1, 2], [0, 1]]), "features"),
                            (dict(labels=[0, 2, 3]), "labels"), (dict(active=[1, 1, 0]), "mask"),
                            (dict(active=[False]*3), "empty"), (dict(bias=[0, 0, float("inf")]), "bias"),
                            (dict(weights=[[1e308]*3, [1e308]*3]), "logit")):
            with self.assertRaisesRegex(ValueError, why):
                c.step(dict(self.batch, **change), .1)

    def test_all_coordinates_and_detect_mutations(self):
        for batch in (self.batch, dict(self.batch, weights=[[.2, -.3, .1], [.6, .4, -.9]], bias=[-.2, .1, .7])):
            report = c.check_gradient(batch)
            self.assertEqual(report["coordinates"], 9)
            self.assertLessEqual(report["max_error"], 1e-6)
        for factor in (-1, 2/3, None):
            wrong = c.evaluate(**self.batch)
            if factor is None:
                wrong = c.evaluate(**dict(self.batch, active=[True]*3))
            else:
                wrong["gradient_bias"] = [factor*v for v in wrong["gradient_bias"]]
            with patch.object(c, "evaluate", return_value=wrong):
                self.assertTrue(c.check_gradient(self.batch)["failures"])

    def test_study_permutation_disjointness_and_partial_trace(self):
        data = json.loads((ROOT / "examples/nonseparable-v1.json").read_bytes())
        result = c.study(data)
        self.assertEqual(len(result["trace"]), 21)
        self.assertEqual(result["trace"][-1]["train_accuracy"], .9)
        other = copy.deepcopy(data)
        for row in other["train"] + other["dev"]:
            row[-1] = (row[-1]+1) % 3
        for a, b in zip(result["trace"], c.study(other)["trace"], strict=True):
            for key in ("train", "dev"):
                self.assertAlmostEqual(a[key], b[key], delta=1e-12)
        with patch.object(c, "step", side_effect=ValueError("divergence")):
            failed = c.study(data)
            self.assertFalse(failed["passed"])
            self.assertEqual(failed["trace"], result["trace"][:1])
        other["dev"][0][0] = other["train"][0][0]
        with self.assertRaisesRegex(ValueError, "family"):
            c.study(other)
