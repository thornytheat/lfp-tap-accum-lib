"""Hopper sampling ingestion, sintering window clipping, and micro-batch slicing."""

from .contracts import FEATURE_KEYS, HopperBatchSlice, HopperReading, SinterWindow, SliceAudit
from .service import HopperSliceService, build_canonical_key, normalize_readings, partition_by_kiln, slice_micro_batches

__all__ = [
    "FEATURE_KEYS", "HopperBatchSlice", "HopperReading", "HopperSliceService",
    "SinterWindow", "SliceAudit", "build_canonical_key", "normalize_readings",
    "partition_by_kiln", "slice_micro_batches",
]
