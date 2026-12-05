"""Reusable, model-agnostic analysis helpers.

Project code should own model construction, data loading, and experiment-specific
plots; this package provides small primitives that can be combined as needed.
"""

from .features import (
    channel_similarity,
    channel_statistics,
    linear_cka,
    pooled_features,
    spatial_statistics,
)
from .hooks import ActivationCollector
from .complexity import count_parameters, measure_module_cost

__all__ = [
    "ActivationCollector",
    "channel_similarity",
    "channel_statistics",
    "count_parameters",
    "linear_cka",
    "measure_module_cost",
    "pooled_features",
    "spatial_statistics",
]
