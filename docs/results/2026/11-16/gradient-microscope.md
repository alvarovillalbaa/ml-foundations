# Gradient microscope source verification

Last updated: 2026-11-16

The first bounded source implementation evaluates a linear Bernoulli policy
surrogate with detached sequence rewards, masks, external sequence weights,
three reductions, weighted reward normalization and forward KL.

## Executed checks

From the ml-foundations checkout:

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -v
PYTHONPATH=src python3 -B -m ml_foundations compare examples/bernoulli-gradient.json
git diff --check
```

Observed: 17 unit tests and seven adversarial tests passed. The unit suite
includes an 18-case product of three reductions, three reward normalizations
and two KL coefficients, with analytic gradients checked against central
differences of the scalar loss. That scalar evaluator does not call the
analytic-gradient function.

Independent hand references include:

- A one-token linear Bernoulli loss and two-coordinate gradient.
- Unequal valid lengths and sequence weights giving gradients 5/14, 1/6 and
  5/6 under token_mean, sequence_mean and sequence_sum respectively.
- Forward KL at logit zero with reference probability .25, giving loss
  log(4/3)/2 and gradient log(3)/4.
- Weighted population reward moments, fixed epsilon standardization, zero
  constant-reward advantages and a globally centered accumulation example.

The CLI example produced analytic gradient 0.2746530721670274 and central
difference 0.2746530721617346, maximum absolute error about 5.29e-12. The example
also includes masked padding; it does not enter the objective or normalizer.

Additional checks cover frozen global accumulation across unequal partitions,
mask/zero-weight invariance, large finite weights, opposing-action logits of
plus/minus 1000, and a small nonzero score gradient at positive logit 40. The
adversarial suite rejects malformed records, invalid references/masks/actions,
nonfinite inputs, dimension errors, all-zero weights, unresolvable difference
steps, numeric overflow and incomplete/duplicated sequence partitions.

## Boundaries

These checks used source execution and Python's standard library. No package
installation, wheel build, dependency download, trainer, model, provider or GPU
operation occurred at that stage. Storage Guard initially rejected build/install
allocation. Subsequent offline acceptance under an explicit task exception
verified the locked local wheel, fresh isolated installation and 24 installed
tests; [Lab's report](../../../../../lab/docs/results/2026/11-16/rl-installed-acceptance.md)
and [receipt](../../../../../lab/docs/results/2026/11-16/rl-installed-acceptance-v1.json)
own that evidence. Publication, pin changes and normal Git-URL resolution remain
outside the proof. Original extraction provenance was preserved.

These checks establish bounded agreement with the declared fixed-trajectory
objective. They do not establish external autograd agreement, arbitrary RL
algorithm correctness, training quality, throughput or a scientific release.
Lab owns its separate immutable case suite, deliberately faulty alternatives,
source export lock and integration receipt.
