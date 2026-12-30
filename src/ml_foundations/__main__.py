"""Compare a frozen analytic policy gradient with scalar-loss differences."""

import argparse
import json
from pathlib import Path

from . import ObjectiveConfig, Token, Trajectory, compare_gradients, loss, prepare_batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("compare",))
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text())
        config = ObjectiveConfig(**data.get("objective", {}))
        trajectories = tuple(Trajectory(tuple(Token(tuple(token["features"]), token["action"], token.get("mask", True), token.get("reference_probability", 0.5))
                                              for token in sequence["tokens"]), sequence["reward"], sequence.get("weight", 1.0))
                             for sequence in data["trajectories"])
        batch = prepare_batch(trajectories, config)
        result = compare_gradients(batch, data["parameters"], data.get("finite_difference_step", 1e-5))
        result.update(loss=loss(batch, data["parameters"]), dimension=batch.dimension,
                      sequence_count=batch.sequence_count, reward_mean=batch.reward_mean,
                      reward_variance=batch.reward_variance, advantages=batch.advantages)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["passed"] else 1
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
