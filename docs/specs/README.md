# ml-foundations specification

Last updated: 2026-11-10

Status: planned. All runtime capabilities below remain planned.

## Responsibility

Educational implementations, numerical explanations, correctness comparisons, frozen splits, and bounded experiments.

## First next work

- [ ] Start with one CPU algorithm, its mathematical explanation, and a reference comparison.
- [ ] Freeze data, splits, seeds, metrics, and an experimental budget.
- [ ] Record differences and numerical failure modes before adding another algorithm.

## Interfaces and composition

Specify the smallest public API against the first real consumer before implementing it. Use explicit inputs, artifacts, versions, and dependency declarations. A planned interface is not an implementation.

## Acceptance

The first implementation must install/run independently, declare dependencies, include a useful example and focused behavior checks, and record remaining limitations. Do not mark this project implemented solely because the documentation exists.
