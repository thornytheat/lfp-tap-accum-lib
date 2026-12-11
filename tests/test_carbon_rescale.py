"""Unit tests for carbon_rescale versioned scaling, sentinel isolation, and extreme magnitudes."""

from __future__ import annotations

import math
import unittest

from lfp_tap_accum.carbon_rescale import (
    CarbonRescaleService,
    ScalingProfile,
    compute_safe_dispersion,
    fit_scaling_profile,
    transform_reading,
)
from lfp_tap_accum.hopper_slice import HopperReading, slice_micro_batches


def _make_row(
    seq: int,
    carbon: float | None,
    rpm: float | None,
    ox: float | None,
    temp: float | None,
    density: float = 1.28,
) -> HopperReading:
    return HopperReading(
        kiln_id="RCK-01",
        hopper_id=f"H-{seq}",
        sinter_ts_sec=1000 + seq,
        seq_no=seq,
        carbon_coat_ratio=carbon,
        kiln_rpm=rpm,
        oxygen_ppm=ox,
        peak_temp_c=temp,
        tap_density=density,
    )


class TestCarbonRescale(unittest.TestCase):
    def test_extreme_large_magnitude_no_overflow(self) -> None:
        vals = [1e120, 2e120, 3e120, 4e120]
        center, spread, is_const = compute_safe_dispersion(vals)
        self.assertFalse(is_const)
        self.assertTrue(math.isfinite(center))
        self.assertTrue(math.isfinite(spread))
        self.assertAlmostEqual(center / 1e120, 2.5, places=10)
        self.assertAlmostEqual(spread / 1e120, math.sqrt(1.25), places=10)

    def test_extreme_tiny_magnitude_no_underflow(self) -> None:
        vals = [1e-120, 2e-120, 3e-120, 4e-120]
        center, spread, is_const = compute_safe_dispersion(vals)
        self.assertFalse(is_const)
        self.assertGreater(spread, 0.0)
        self.assertAlmostEqual(center / 1e-120, 2.5, places=10)
        self.assertAlmostEqual(spread / 1e-120, math.sqrt(1.25), places=10)

    def test_zero_variance_channel_avoids_division_by_zero(self) -> None:
        rows = [
            _make_row(1, 0.015, 2.5, 100.0, 750.0),
            _make_row(2, 0.025, 2.5, 120.0, 760.0),
            _make_row(3, 0.020, 2.5, 110.0, 755.0),
        ]
        profile = fit_scaling_profile(rows, recipe_version="carb-zero-var")
        rpm_spec = profile.spec_for("kiln_rpm")
        self.assertTrue(rpm_spec.is_constant)
        self.assertEqual(rpm_spec.spread, 1.0)
        sample = transform_reading(rows[0], profile)
        self.assertEqual(sample.scaled_features[1], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in sample.scaled_features))

    def test_missing_sentinels_excluded_from_stats_and_marked(self) -> None:
        rows = [
            _make_row(1, 0.010, 2.0, 100.0, 740.0),
            _make_row(2, 0.020, 2.4, 120.0, 760.0),
            _make_row(3, -999.0, math.nan, None, math.inf),
            _make_row(4, 999999.0, -9999.0, 110.0, 750.0),
        ]
        profile = fit_scaling_profile(rows, recipe_version="carb-sent")
        c_spec = profile.spec_for("carbon_coat_ratio")
        self.assertEqual(c_spec.valid_count, 2)
        self.assertEqual(c_spec.missing_count, 2)
        self.assertAlmostEqual(c_spec.center, 0.015, places=12)

        sample_sent = transform_reading(rows[2], profile)
        self.assertEqual(sample_sent.scaled_features, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(sample_sent.missing_mask, (True, True, True, True))
        self.assertEqual(sample_sent.missing_channel_count, 4)

    def test_profile_serialization_roundtrip(self) -> None:
        rows = [
            _make_row(1, 0.015, 2.2, 95.0, 745.0),
            _make_row(2, 0.021, 2.6, 115.0, 755.0),
        ]
        profile = fit_scaling_profile(rows, recipe_version="carb-v2")
        restored = ScalingProfile.from_dict(profile.to_dict())
        self.assertEqual(restored.recipe_version, "carb-v2")
        self.assertAlmostEqual(
            restored.spec_for("peak_temp_c").center,
            profile.spec_for("peak_temp_c").center,
            places=12,
        )

    def test_service_registers_profiles_and_transforms_active_slice(self) -> None:
        svc = CarbonRescaleService()
        rows = [
            _make_row(1, 0.014, 2.3, 90.0, 742.0),
            _make_row(2, 0.018, 2.5, 110.0, 758.0),
        ]
        profile = svc.fit_and_register(rows, recipe_version="carb-v3")
        self.assertEqual(svc.get_profile("carb-v3").recipe_version, "carb-v3")
        slices = slice_micro_batches(rows, batch_size=4, pad_to_batch=True)
        transformed = svc.transform_slice(slices[0], profile)
        self.assertEqual(len(transformed), 2)

    def test_zscore_clips_extreme_outlier_value(self) -> None:
        rows = [
            _make_row(1, 0.015, 2.3, 100.0, 748.0),
            _make_row(2, 0.017, 2.5, 104.0, 752.0),
        ]
        profile = fit_scaling_profile(rows, recipe_version="carb-clip", clip_sigma=6.0)
        outlier = _make_row(3, 0.016, 2.4, 5000.0, 750.0)
        scaled = transform_reading(outlier, profile)
        self.assertEqual(scaled.scaled_features[2], 6.0)


if __name__ == "__main__":
    unittest.main()
