"""Unit tests for kiln_sentinel boundary adjudication, spike gating, and heavy-tail preservation."""

from __future__ import annotations

import unittest

from lfp_tap_accum.carbon_rescale import fit_scaling_profile, transform_reading
from lfp_tap_accum.hopper_slice import HopperReading
from lfp_tap_accum.kiln_sentinel import (
    KilnSentinelConfig,
    KilnSentinelService,
    evaluate_sample_verdict,
    is_heavy_tail_compaction,
)


def _reading(
    seq: int,
    shard: str = "RCK-01",
    carbon: float = 0.016,
    rpm: float = 2.4,
    ox: float = 100.0,
    temp: float = 750.0,
    density: float = 1.26,
) -> HopperReading:
    return HopperReading(
        kiln_id=shard,
        hopper_id=f"H-{seq}",
        sinter_ts_sec=1000 + seq * 10,
        seq_no=seq,
        carbon_coat_ratio=carbon,
        kiln_rpm=rpm,
        oxygen_ppm=ox,
        peak_temp_c=temp,
        tap_density=density,
        shard_id=shard,
    )


class TestKilnSentinel(unittest.TestCase):
    def test_heavy_tail_high_carbon_powder_is_preserved_at_full_weight(self) -> None:
        cfg = KilnSentinelConfig()
        heavy = _reading(1, carbon=0.030, rpm=2.1, ox=115.0, temp=768.0, density=1.56)
        self.assertTrue(is_heavy_tail_compaction(heavy, cfg))
        verdict = evaluate_sample_verdict(heavy, cfg)
        self.assertEqual(verdict.status, "heavy_tail_retained")
        self.assertTrue(verdict.heavy_tail_preserved)
        self.assertEqual(verdict.weight_multiplier, 1.0)

    def test_oxygen_sensor_spike_is_downweighted(self) -> None:
        cfg = KilnSentinelConfig()
        spike = _reading(2, ox=490.0, density=1.22)
        verdict = evaluate_sample_verdict(spike, cfg)
        self.assertEqual(verdict.status, "downweighted")
        self.assertEqual(verdict.reason, "oxygen_sensor_spike")
        self.assertAlmostEqual(verdict.weight_multiplier, cfg.downweight_factor)

    def test_kiln_ring_buildup_rpm_drop_is_downweighted(self) -> None:
        cfg = KilnSentinelConfig()
        drag = _reading(3, rpm=0.55, density=1.20)
        verdict = evaluate_sample_verdict(drag, cfg)
        self.assertEqual(verdict.status, "downweighted")
        self.assertEqual(verdict.reason, "kiln_ring_buildup_drag")

    def test_physical_bound_breach_is_quarantined_zero_weight(self) -> None:
        cfg = KilnSentinelConfig()
        bad_temp = _reading(4, temp=990.0)
        bad_ox = _reading(5, ox=-15.0)
        v_temp = evaluate_sample_verdict(bad_temp, cfg)
        v_ox = evaluate_sample_verdict(bad_ox, cfg)
        self.assertEqual(v_temp.status, "quarantined")
        self.assertEqual(v_temp.weight_multiplier, 0.0)
        self.assertEqual(v_ox.status, "quarantined")
        self.assertEqual(v_ox.reason, "oxygen_ppm_out_of_bounds")

    def test_shard_level_spike_quarantine_isolates_corrupted_kiln_only(self) -> None:
        rows = [
            _reading(1, shard="RCK-01", ox=100.0),
            _reading(2, shard="RCK-01", ox=105.0),
            _reading(3, shard="RCK-01", ox=110.0),
            _reading(4, shard="RCK-BAD", ox=480.0),
            _reading(5, shard="RCK-BAD", ox=510.0),
            _reading(6, shard="RCK-BAD", ox=115.0),
        ]
        profile = fit_scaling_profile(rows)
        scaled = [transform_reading(r, profile) for r in rows]
        svc = KilnSentinelService()
        weighted, summary = svc.screen_batch(rows, scaled)
        self.assertEqual(summary.quarantined_shards, ("RCK-BAD",))
        self.assertEqual(summary.accepted_count, 3)
        self.assertEqual(summary.quarantined_count, 3)
        for ws in weighted:
            if ws.sample.shard_id == "RCK-BAD":
                self.assertTrue(ws.is_quarantined)
            else:
                self.assertEqual(ws.effective_weight, 1.0)

    def test_heavy_tail_survives_even_inside_degraded_shard(self) -> None:
        rows = [
            _reading(1, shard="RCK-MIX", ox=500.0),
            _reading(2, shard="RCK-MIX", ox=520.0),
            _reading(3, shard="RCK-MIX", carbon=0.031, ox=105.0, density=1.54),
        ]
        profile = fit_scaling_profile(rows)
        scaled = [transform_reading(r, profile) for r in rows]
        svc = KilnSentinelService()
        weighted, summary = svc.screen_batch(rows, scaled)
        self.assertEqual(summary.heavy_tail_retained_count, 1)
        heavy_ws = [ws for ws in weighted if ws.verdict.heavy_tail_preserved][0]
        self.assertEqual(heavy_ws.effective_weight, 1.0)

    def test_config_loads_from_limits_dict(self) -> None:
        cfg = KilnSentinelConfig.from_limits_dict(
            {
                "physical_bounds": {"peak_temp_c": [540.0, 860.0]},
                "sentinel_thresholds": {"oxygen_spike_ppm": 380.0, "downweight_factor": 0.2},
            }
        )
        self.assertEqual(cfg.min_temp_c, 540.0)
        self.assertEqual(cfg.oxygen_spike_ppm, 380.0)
        self.assertEqual(cfg.downweight_factor, 0.2)


if __name__ == "__main__":
    unittest.main()
