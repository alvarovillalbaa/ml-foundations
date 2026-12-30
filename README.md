# ml-foundations

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** ML foundations
<!-- project-family:end -->

Last updated: 2026-12-30

Implement ML algorithms from scratch and compare them with reference implementations under reproducible protocols.

The local package has three standard-library implementations. The RL
gradient microscope evaluates a fixed Bernoulli policy loss and checks
its derivative. The least-squares module fits small linear and ridge
models and exposes the analytic gradient and a single descent update.
[Least-squares contract](docs/specs/least-squares-v1.md)

The [masked classification reference](docs/specs/classification-v1.md)
checks each parameter against a scalar loss and reproduces a full-batch trace.

```sh
PYTHONPATH=src python3 -B -m ml_foundations.classification docs/roadmap/classification-v1.json
PYTHONPATH=src python3 -B -m ml_foundations.classification examples/nonseparable-v1.json
```

The [fixed-logit response fixture](examples/causal-response-v1.json) gives
an independent trainer a target at every position. [Reproduce the CPU
vectorized and causal checks](docs/specs/classification-v1.md#cross-checks).

The earlier Lab acceptance report (local Lab record `docs/results/2026/11-16/rl-installed-acceptance.md`)
and receipt (local Lab record `docs/results/2026/11-16/rl-installed-acceptance-v1.json`)
record five wheels, four fresh environments and 122 installed tests across the
four candidate components and the declared old runtime dependency. Acceptance
used explicitly staged local wheels with --no-deps under the approved storage
exception. Publication, composition pins and normal Git-URL resolution remain
outside that proof.

[2027 implementation plan · Numerical checks and CPU reference](docs/roadmap/2027.md)

## Independent use

The [least-squares derivation and worked examples](docs/references/theory.md)
connect the objective, gradient, fixed-rate updates, rank, and the QR fit.
Run the regression example from this checkout.

```sh
PYTHONPATH=src python3 -B -m ml_foundations.least_squares examples/least-squares.json
```

In the Lab workspace, the linear reference study (local Lab record `docs/results/2026/11-19/linear-reference.md`)
compares the implementation with exact arithmetic, contrasts predictions
with a nearest-neighbor baseline, and records the fresh offline wheel check.
The current integration suite also checks predictions, residuals and updates
whose large terms cancel.
[Worked range example](docs/references/theory.md#complete-an-affine-expression-before-checking-its-range)

The [gradient and update range example](docs/references/theory.md#check-the-range-of-the-requested-result)
shows when averaging or a learning rate brings an intermediate back
into range. The regression checks use an independent exact loss.

## Bernoulli gradient microscope

From this checkout, run without installing dependencies:

```sh
PYTHONPATH=src python3 -B -m ml_foundations compare examples/bernoulli-gradient.json
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -v
```

The example isolates forward KL against a Bernoulli reference with probability
0.25 at policy logit zero. Its hand gradient is `log(3) / 4`; finite differences
evaluate the scalar loss independently of the analytic-gradient function.
The [microbatch example](docs/references/theory.md#keep-small-gradient-terms-across-microbatches)
shows how rounding a subtotal can erase a small derivative before large
terms cancel.
The [saturated policy example](docs/references/theory.md#scale-the-saturated-bernoulli-derivative-before-rounding)
shows how a loss that rounds to zero can still have a representable
parameter gradient.

```python
from ml_foundations import (
    ObjectiveConfig, Token, Trajectory, accumulated_gradient,
    compare_gradients, prepare_batch,
)

batch = prepare_batch((
    Trajectory((Token((1.0,), 1),), reward=1.0),
    Trajectory((Token((2.0,), 1),), reward=3.0),
), ObjectiveConfig(reward_normalization="center"))
assert compare_gradients(batch, (0.0,))["passed"]
assert accumulated_gradient(batch, (0.0,), ((0,), (1,))) == (-0.25,)
```

`Token`, `Trajectory`, `ObjectiveConfig`, `Contribution`, and `PreparedBatch`
are immutable dataclasses. `prepare_batch` validates inputs and freezes reward
statistics, advantages and global reduction coefficients. Masked tokens and
zero-weight sequences contribute no objective weight. Every sequence still
needs a valid token; all supplied records must remain structurally valid.

The supported reductions are `token_mean`, `sequence_mean`, and `sequence_sum`.
Reward normalization is `none`, `center`, or `standardize`, using sequence
weights once per sequence and population variance. Standardization divides by
`sqrt(variance + normalization_epsilon)`. The KL term receives the same masks
and reduction coefficients as the policy term. Reference probabilities must
lie strictly between zero and one.

`loss(batch, params)` returns the minimization objective; `gradient` returns its
analytic derivative. `finite_difference` evaluates central scalar-loss
differences. `compare_gradients` reports coordinate errors and passes when
`abs_error <= absolute_tolerance + relative_tolerance * abs(numerical_reference)`.
`accumulated_gradient` partitions sequence indices while preserving frozen
global statistics and coefficients. Each sequence, including zero-weight ones,
must appear exactly once.

The declared install command is `python3 -m pip install .`, with the
`ml-foundations` console entry point for the Bernoulli comparison. Linear
regression has its own module entry point. The Lab receipts record the
exact offline wheels and separate installation checks.

## Ownership

Educational implementations, numerical explanations, correctness comparisons, frozen splits, and bounded experiments.

Outside this component: production RL trainers, model post-training, an
evaluation service, or a generic training framework. The microscope implements
a frozen surrogate objective, not PPO, GRPO or a neural sequence model.

[Mathematical contract](docs/specs/README.md) ·
[Bounded verification](docs/results/2026/11-16/gradient-microscope.md)

## Compose

Use independently, or register a pinned version in [Lab](https://github.com/alvarovillalbaa/lab). A dependency on Lab is never required. Libraries connect through declared dependencies or explicit artifact/job interfaces.

[Specification and next work](docs/specs/README.md) · [Extraction provenance](docs/provenance/lab-provenance.json)

MIT applies to the code and authored documentation in this repository. External datasets, model weights, provider services, and third-party projects retain their own terms.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
