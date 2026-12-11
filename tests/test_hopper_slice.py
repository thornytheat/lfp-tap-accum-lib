"""Unit tests for hopper_slice ingestion, window clipping, slot masking, and canonical slicing."""

from __future__ import annotations

import math
import unittest

from lfp_tap_accum.hopper_slice import (
    HopperReading,
    HopperSliceService,
    SinterWindow,
    normalize_readings,
    partition_by_kiln,
    slice_micro_batches,
)


def _reading(
    kiln_id: str = "RCK-01",
    hopper_id: str = "H-01",
    ts: int = 1000,
    seq: int = 1,
    carbon: float | None = 0.018,
    rpm: float | None = 2.4,
    ox: float | None = 105.0,
    temp: float | None = 752.0,
    density: float | None = 1.28,
    weight: float = 1.0,
    is_padding: bool = False,
    empty_hopper: bool = False,
) -> HopperReading:
    return HopperReading(
        kiln_id=kiln_id,
        hopper_id=hopper_id,
        sinter_ts_sec=ts,
        seq_no=seq,
        carbon_coat_ratio=carbon,
        kiln_rpm=rpm,
        oxygen_ppm=ox,
        peak_temp_c=temp,
        tap_density=density,
        sample_weight=weight,
        is_padding=is_padding,
        empty_hopper=empty_hopper,
    )


class TestHopperSlice(unittest.TestCase):
    def test_half_open_sintering_window_boundary(self) -> None:
        window = SinterWindow(start_sec=1000, end_sec=2000)
        rows = [
            _reading(hopper_id="H-before", ts=999, seq=1),
            _reading(hopper_id="H-start", ts=1000, seq=2),
            _reading(hopper_id="H-mid", ts=1500, seq=3),
            _reading(hopper_id="H-end", ts=2000, seq=4),
            _reading(hopper_id="H-after", ts=2005, seq=5),
        ]
        retained, audit = normalize_readings(rows, window=window)
        self.assertEqual([r.hopper_id for r in retained], ["H-start", "H-mid"])
        self.assertEqual(audit.window_clipped_count, 3)
        self.assertEqual(audit.retained_count, 2)

    def test_invalid_window_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            SinterWindow(start_sec=2000, end_sec=2000)
        with self.assertRaises(ValueError):
            SinterWindow(start_sec=2500, end_sec=2000)

    def test_masks_padding_empty_and_invalid_targets(self) -> None:
        rows = [
            _reading(hopper_id="H-ok", seq=1, density=1.31),
            _reading(hopper_id="H-pad", seq=2, is_padding=True),
            _reading(hopper_id="H-empty", seq=3, empty_hopper=True),
            _reading(hopper_id="H-nan", seq=4, density=math.nan),
            _reading(hopper_id="H-sentinel", seq=5, density=-999.0),
            _reading(hopper_id="H-zero-w", seq=6, weight=0.0),
        ]
        retained, audit = normalize_readings(rows)
        self.assertEqual([r.hopper_id for r in retained], ["H-ok"])
        self.assertEqual(audit.masked_padding_count, 1)
        self.assertEqual(audit.empty_hopper_count, 1)
        self.assertEqual(audit.invalid_target_count, 3)

    def test_canonical_sort_and_key_deduplication(self) -> None:
        rows = [
            _reading(kiln_id="RCK-02", hopper_id="H-02", ts=1200, seq=2),
            _reading(kiln_id="RCK-01", hopper_id="H-01", ts=1100, seq=1),
            _reading(kiln_id="RCK-01", hopper_id="H-01", ts=1100, seq=1, density=1.40),
            _reading(kiln_id="RCK-01", hopper_id="H-03", ts=1050, seq=0),
        ]
        retained, audit = normalize_readings(rows)
        self.assertEqual(audit.deduplicated_count, 1)
        self.assertEqual(
            [r.canonical_key() for r in retained],
            [
                ("RCK-01", 1050, "H-03", 0),
                ("RCK-01", 1100, "H-01", 1),
                ("RCK-02", 1200, "H-02", 2),
            ],
        )

    def test_padded_micro_batch_slice_preserves_active_mask(self) -> None:
        rows = [_reading(hopper_id=f"H-{i}", ts=1000 + i, seq=i) for i in range(5)]
        slices = slice_micro_batches(rows, batch_size=3, pad_to_batch=True)
        self.assertEqual(len(slices), 2)
        self.assertEqual(slices[0].active_count, 3)
        self.assertEqual(len(slices[1].readings), 3)
        self.assertEqual(slices[1].slot_mask, (True, True, False))
        self.assertEqual(slices[1].active_count, 2)

    def test_partition_by_kiln_groups_deterministically(self) -> None:
        rows = [
            _reading(kiln_id="RCK-03", hopper_id="H-3", ts=1003, seq=3),
            _reading(kiln_id="RCK-01", hopper_id="H-1", ts=1001, seq=1),
            _reading(kiln_id="RCK-03", hopper_id="H-2", ts=1002, seq=2),
        ]
        grouped = partition_by_kiln(rows)
        self.assertEqual(list(grouped.keys()), ["RCK-01", "RCK-03"])
        self.assertEqual([r.hopper_id for r in grouped["RCK-03"]], ["H-2", "H-3"])

    def test_service_sharded_ingestion_and_dict_roundtrip(self) -> None:
        svc = HopperSliceService()
        raw = _reading(kiln_id="RCK-02", hopper_id="H-9", ts=1500, seq=9)
        rebuilt = HopperReading.from_dict(raw.to_dict())
        self.assertEqual(raw, rebuilt)
        sharded, audit = svc.ingest_sharded([raw, _reading(kiln_id="RCK-01", hopper_id="H-8", ts=1400, seq=8)], batch_size=2)
        self.assertEqual(sorted(sharded.keys()), ["RCK-01", "RCK-02"])
        self.assertEqual(audit.slice_count, 2)


if __name__ == "__main__":
    unittest.main()
