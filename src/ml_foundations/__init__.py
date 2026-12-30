"""Bounded educational implementations with explicit mathematical contracts."""

from .gradient_microscope import (
    Contribution,
    ObjectiveConfig,
    PreparedBatch,
    Token,
    Trajectory,
    accumulated_gradient,
    compare_gradients,
    finite_difference,
    gradient,
    loss,
    prepare_batch,
)

__version__ = "0.1.0"

__all__ = [
    "Contribution", "ObjectiveConfig", "PreparedBatch", "Token", "Trajectory",
    "accumulated_gradient", "compare_gradients", "finite_difference", "gradient",
    "loss", "prepare_batch",
]
