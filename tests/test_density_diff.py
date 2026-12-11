"""Unit tests for density_diff residual reconciliation, five-mode parity, and O(N) benchmarks."""

from __future__ import annotations

import unittest

from lfp_tap_accum.carbon_rescale import fit_scaling_profile, transform_reading
from lfp_tap_accum.density_diff import (
    DensityDiffService,
    compare_residuals,
    verify_five_mode_parity,
)
from lfp_tap_accum.kiln_sentinel import KilnSentinelService, WeightedSample
from lfp_tap_accum.pipeline import generate_kiln_hopper_stream
from lfp_tap_accum.rotary_combine import reduce_weighted_samples
from lfp_tap_accum.tap_optimizer import OptimizerConfig, OptimizerState, TapOptimizerService


def _build_weighted(count: int = 36, inject_faults: bool = False) -> list[WeightedSample]:
    raw = generate_kiln_hopper_stream(count=count, seed=1410, inject_faults=inject_faults)
    active = [r for r in raw if not r.is_padding and not r.empty_hopper]
    profile = fit_scaling_profile(active, recipe_version="carb-v1")
    scaled = [transform_reading(r, profile) for r in active]
    weighted, _ = KilnSentinelService().screen_batch(active, scaled)
    return weighted


class TestDensityDiff(unittest.TestCase):
    def test_five_mode_parity_holds_to_machine_tolerance(self) -> None:
        samples = _build_weighted(count=42, inject_faults=True)
        init = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        cfg = OptimizerConfig(feature_dim=4, learning_rate=0.04, ridge_alpha=0.015, max_grad_norm=4.0)
        report = verify_five_mode_parity(
            samples=samples,
            initial_state=init,
            optimizer_config=cfg,
            micro_batch_size=5,
            tolerance=1e-12,
        )
        self.assertTrue(report.all_equivalent)
        self.assertTrue(report.digest_aligned)
        self.assertLessEqual(report.max_param_diff, 1e-12)
        self.assertLessEqual(report.max_grad_diff, 1e-12)
        self.assertLessEqual(report.max_loss_diff, 1e-12)
        self.assertEqual(len(report.modes), 5)

    def test_five_mode_parity_with_single_active_sample(self) -> None:
        samples = _build_weighted(count=4)[:1]
        init = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        report = verify_five_mode_parity(samples, init, micro_batch_size=2)
        self.assertTrue(report.all_equivalent)
        self.assertTrue(report.digest_aligned)

    def test_residual_audit_detects_rmse_improvement_after_step(self) -> None:
        samples = _build_weighted(count=36)
        cfg = OptimizerConfig(feature_dim=4, learning_rate=0.08, ridge_alpha=0.01)
        opt = TapOptimizerService(cfg)
        st0 = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4, initial_bias=1.10)
        acc = reduce_weighted_samples(samples, 4)
        st1, _ = opt.apply_accumulated_step(opt.accumulate_shard(st0, acc, "carb-v1"))

        audit = compare_residuals(samples, st0, st1)
        self.assertTrue(audit.improved)
        self.assertLess(audit.rmse_after, audit.rmse_before)
        self.assertLess(audit.rmse_delta, 0.0)
        self.assertEqual(audit.sample_count, len(samples))

    def test_residual_audit_handles_empty_sample_list(self) -> None:
        st0 = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        audit = compare_residuals([], st0, st0)
        self.assertEqual(audit.sample_count, 0)
        self.assertEqual(audit.rmse_before, 0.0)
        self.assertTrue(audit.improved)

    def test_benchmark_reports_throughput_p95_and_bounded_memory(self) -> None:
        samples = _build_weighted(count=240, inject_faults=True)
        init = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        bench = DensityDiffService().benchmark_reduction(
            samples=samples,
            initial_state=init,
            batch_span=24,
        )
        self.assertEqual(bench.hoppers, len(samples))
        self.assertGreater(bench.throughput_hoppers_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertLess(bench.peak_kb, 16384.0)
        self.assertTrue(bench.parity_ok)

    def test_linear_scaling_memory_stays_bounded_when_doubling_hoppers(self) -> None:
        svc = DensityDiffService()
        init = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        b_small = svc.benchmark_reduction(_build_weighted(120), init, batch_span=20)
        b_large = svc.benchmark_reduction(_build_weighted(240), init, batch_span=20)
        self.assertTrue(b_small.parity_ok)
        self.assertTrue(b_large.parity_ok)
        # Peak memory during streaming micro-batch reduction should not blow up quadratically
        self.assertLess(b_large.peak_kb, max(512.0, b_small.peak_kb * 4.5))


if __name__ == "__main__":
    unittest.main()
