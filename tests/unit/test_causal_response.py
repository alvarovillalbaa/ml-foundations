"""Reproduce the fixed-logit contract from single-example classification calls."""
import json
import math
from pathlib import Path
import unittest

from ml_foundations.classification import evaluate


class CausalResponse(unittest.TestCase):
    def test_masked_contributions(self):
        data = json.loads((Path(__file__).resolve().parents[2] / "examples/causal-response-v1.json").read_bytes())
        expected = data["expected"]
        losses = []
        for i, sequence in enumerate(data["tokens"]):
            length = data["lengths"][i]
            self.assertEqual(sequence[length-1], data["eos_id"])
            for t, logits in enumerate(data["logits"][i]):
                active = t+1 < length and data["response"][i][t+1]
                target = sequence[t+1] if active else None
                self.assertEqual(target, expected["targets"][i][t])
                if active:
                    loss = evaluate([[1]], [logits], [0]*len(logits), [target], [True])["mean_nll"]
                    losses.append(loss)
                else:
                    loss = 0
                self.assertAlmostEqual(loss, expected["contributions"][i][t], delta=1e-12)
        self.assertEqual(len(losses), expected["count"])
        self.assertAlmostEqual(math.fsum(losses)/len(losses), expected["mean_nll"], delta=1e-12)
