"""Deterministic high-precision anchored reduction across rotary kiln shards and micro-batches."""

from .contracts import DEC_PRECISION, ReducedMomentBundle, ShardAccumulator
from .service import RotaryCombineService, merge_accumulators, reduce_weighted_samples, weighted_anchored_sum

__all__ = [
    "DEC_PRECISION", "ReducedMomentBundle", "RotaryCombineService", "ShardAccumulator",
    "merge_accumulators", "reduce_weighted_samples", "weighted_anchored_sum",
]
