"""Sintering window boundary clipping, slot masking, and deterministic micro-batch slicing."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Iterable, Sequence

from .contracts import HopperBatchSlice, HopperReading, SinterWindow, SliceAudit

DEFAULT_MISSING_SENTINELS: frozenset[float] = frozenset({-999.0, -9999.0, 999999.0})


def build_canonical_key(reading: HopperReading) -> tuple[str, int, str, int]:
    return reading.canonical_key()


def _is_missing_target(value: float | None, sentinels: frozenset[float] = DEFAULT_MISSING_SENTINELS) -> bool:
    return value is None or not math.isfinite(value) or value in sentinels or value <= 0.0


def _is_valid_weight(weight: float) -> bool:
    return math.isfinite(weight) and weight > 0.0


def normalize_readings(
    readings: Iterable[HopperReading],
    window: SinterWindow | None = None,
    sentinels: frozenset[float] = DEFAULT_MISSING_SENTINELS,
) -> tuple[list[HopperReading], SliceAudit]:
    """Filter window boundaries, mask empty/padding slots, deduplicate keys, and sort canonically."""
    received = masked_padding = empty_hoppers = clipped = invalid_target = deduplicated = 0
    by_key: dict[tuple[str, int, str, int], HopperReading] = {}

    for item in readings:
        received += 1
        if item.is_padding:
            masked_padding += 1
            continue
        if item.empty_hopper:
            empty_hoppers += 1
            continue
        if window is not None and not window.contains(item.sinter_ts_sec):
            clipped += 1
            continue
        if _is_missing_target(item.tap_density, sentinels) or not _is_valid_weight(item.sample_weight):
            invalid_target += 1
            continue
        key = item.canonical_key()
        if key in by_key:
            deduplicated += 1
            continue
        by_key[key] = item

    retained = [by_key[k] for k in sorted(by_key.keys())]
    audit = SliceAudit(
        total_received=received,
        retained_count=len(retained),
        masked_padding_count=masked_padding,
        empty_hopper_count=empty_hoppers,
        window_clipped_count=clipped,
        invalid_target_count=invalid_target,
        deduplicated_count=deduplicated,
        slice_count=0,
    )
    return retained, audit


def slice_micro_batches(
    readings: Sequence[HopperReading],
    batch_size: int,
    pad_to_batch: bool = False,
    shard_id: str = "global",
) -> list[HopperBatchSlice]:
    """Partition canonically ordered readings into fixed-span micro-batch slices."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not readings:
        return []

    slices: list[HopperBatchSlice] = []
    for idx, start in enumerate(range(0, len(readings), batch_size)):
        chunk = list(readings[start : start + batch_size])
        mask = [True] * len(chunk)
        if pad_to_batch and len(chunk) < batch_size:
            template = chunk[-1]
            for pad_idx in range(batch_size - len(chunk)):
                chunk.append(
                    HopperReading(
                        template.kiln_id, f"PAD-{idx}-{pad_idx}", template.sinter_ts_sec, -1 - pad_idx,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, True, template.recipe_version, shard_id,
                    )
                )
                mask.append(False)
        keys = tuple(r.canonical_key() for r, active in zip(chunk, mask) if active)
        slices.append(HopperBatchSlice(idx, shard_id, tuple(chunk), tuple(mask), keys))
    return slices


def partition_by_kiln(readings: Sequence[HopperReading]) -> dict[str, list[HopperReading]]:
    """Group canonically sorted readings by kiln/shard identifier."""
    grouped: dict[str, list[HopperReading]] = {}
    for item in readings:
        grouped.setdefault(item.effective_shard(), []).append(item)
    return {shard: sorted(rows, key=build_canonical_key) for shard, rows in sorted(grouped.items())}


class HopperSliceService:
    """Service coordinating hopper validation, window clipping, and micro-batch slicing."""

    def __init__(self, missing_sentinels: Iterable[float] = DEFAULT_MISSING_SENTINELS) -> None:
        self._sentinels = frozenset(float(v) for v in missing_sentinels)

    def ingest_and_slice(
        self,
        readings: Iterable[HopperReading],
        batch_size: int = 16,
        window: SinterWindow | None = None,
        pad_to_batch: bool = False,
    ) -> tuple[list[HopperBatchSlice], SliceAudit]:
        retained, audit = normalize_readings(readings, window=window, sentinels=self._sentinels)
        slices = slice_micro_batches(retained, batch_size=batch_size, pad_to_batch=pad_to_batch)
        return slices, replace(audit, slice_count=len(slices))

    def ingest_sharded(
        self,
        readings: Iterable[HopperReading],
        batch_size: int = 16,
        window: SinterWindow | None = None,
    ) -> tuple[dict[str, list[HopperBatchSlice]], SliceAudit]:
        retained, audit = normalize_readings(readings, window=window, sentinels=self._sentinels)
        sharded: dict[str, list[HopperBatchSlice]] = {}
        total_slices = 0
        for shard_id, shard_rows in partition_by_kiln(retained).items():
            sub_slices = slice_micro_batches(shard_rows, batch_size=batch_size, shard_id=shard_id)
            sharded[shard_id] = sub_slices
            total_slices += len(sub_slices)
        return sharded, replace(audit, slice_count=total_slices)
