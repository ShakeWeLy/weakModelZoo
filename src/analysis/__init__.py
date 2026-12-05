"""Reusable, model-agnostic analysis helpers.

Project code should own model construction, data loading, and experiment-specific
plots; this package provides small primitives that can be combined as needed.
"""

from .features import channel_similarity, channel_statistics, linear_cka, pooled_features
from .hooks import ActivationCollector

__all__ = [
    "ActivationCollector",
    "channel_similarity",
    "channel_statistics",
    "linear_cka",
    "pooled_features",
]
