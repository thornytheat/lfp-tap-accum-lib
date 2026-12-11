"""Unit tests for tap_optimizer rule-version locking, exact ridge gradient, and norm clipping."""

from __future__ import annotations

import math
import unittest

from lfp_tap_accum.carbon_rescale import ScaledHopperSample
from lfp_tap_accum.kiln_sentinel import SentinelVerdict, WeightedSample
from lfp_tap_accum.rotary_combine import reduce_weighted_samples
from lfp_tap_accum.tap_optimizer import (
    OptimizerConfig,
    OptimizerState,
    RecipeVersionLockError,
    TapOptimizerService,
    clip_gradient_vector,
    compute_exact_ridge_gradient,
    predict_tap_density,
)


def _sample(seq: int, feats: tuple[float, ...], density: float, weight: float = 1.0) -> WeightedSample:
    key = ("RCK-01", 1000 + seq, f"H-{seq}", seq)
    s = ScaledHopperSample(
        canonical_key=key,
        kiln_id="RCK-01",
        hopper_id=f"H-{seq}",
        shard_id="RCK-01",
        sinter_ts_sec=1000 + seq,
        recipe_version="carb-v1",
        scaled_features=feats,
        missing_mask=(False, False, False, False),
        tap_density=density,
        base_weight=weight,
    )
    v = SentinelVerdict(key, "accepted", "nominal", 1.0, False)
    return WeightedSample(sample=s, effective_weight=weight, verdict=v)


class TestTapOptimizer(unittest.TestCase):
    def test_exact_ridge_gradient_matches_direct_sample_formula(self) -> None:
        samples = [
            _sample(1, (1.0, -0.5, 0.25, 0.0), 1.35, weight=1.5),
            _sample(2, (-0.5, 1.2, -0.4, 0.8), 1.18, weight=0.5),
            _sample(3, (0.3, 0.1, 0.9, -0.6), 1.29, weight=2.0),
        ]
        weights = (0.12, -0.08, 0.05, 0.03)
        bias = 1.22
        ridge = 0.02

        acc = reduce_weighted_samples(samples, feature_dim=4)
        gw, gb, loss = compute_exact_ridge_gradient(acc, weights, bias, ridge)

        total_w = sum(ws.effective_weight for ws in samples)
        ref_gb = 0.0
        ref_gw = [0.0] * 4
        ref_sq = 0.0
        for ws in samples:
            pred = predict_tap_density(ws.sample.scaled_features, weights, bias)
            res = pred - ws.sample.tap_density
            wt = ws.effective_weight
            ref_gb += wt * res
            ref_sq += wt * res * res
            for j in range(4):
                ref_gw[j] += wt * res * ws.sample.scaled_features[j]
        ref_gb /= total_w
        ref_gw = [g / total_w + ridge * weights[j] for j, g in enumerate(ref_gw)]
        ref_loss = (ref_sq / (2.0 * total_w)) + 0.5 * ridge * sum(w * w for w in weights)

        self.assertAlmostEqual(gb, ref_gb, places=12)
        self.assertAlmostEqual(loss, ref_loss, places=12)
        for a, b in zip(gw, ref_gw):
            self.assertAlmostEqual(a, b, places=12)

    def test_strict_recipe_version_lock_rejects_cross_version_accumulation(self) -> None:
        opt = TapOptimizerService(OptimizerConfig(feature_dim=4, strict_version_lock=True))
        state = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        acc = reduce_weighted_samples([_sample(1, (0.5, 0.1, -0.2, 0.3), 1.32)], 4)
        state = opt.accumulate_shard(state, acc, recipe_version="carb-v1")
        with self.assertRaises(RecipeVersionLockError):
            opt.accumulate_shard(state, acc, recipe_version="carb-v2")

    def test_version_switch_forcibly_clears_pending_accumulator(self) -> None:
        opt = TapOptimizerService(OptimizerConfig(feature_dim=4, strict_version_lock=True))
        state = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        acc_v1 = reduce_weighted_samples([_sample(1, (1.0, 0.0, 0.0, 0.0), 1.45)], 4)
        state = opt.accumulate_shard(state, acc_v1, recipe_version="carb-v1")
        self.assertFalse(state.pending_accumulator.is_empty)

        switched = opt.switch_recipe_version(state, "carb-v2")
        self.assertEqual(switched.recipe_version, "carb-v2")
        self.assertEqual(switched.version_reset_count, 1)
        self.assertTrue(switched.pending_accumulator.is_empty)
        self.assertEqual(switched.pending_micro_batches, 0)

    def test_gradient_norm_clipping_bounds_large_steps_without_overflow(self) -> None:
        gw, gb, raw_norm, clipped_norm, clipped = clip_gradient_vector(
            grad_weights=(3e100, 4e100, 0.0, 0.0),
            grad_bias=0.0,
            max_norm=2.5,
        )
        self.assertTrue(clipped)
        self.assertTrue(math.isfinite(raw_norm))
        self.assertAlmostEqual(clipped_norm, 2.5, places=12)
        actual_norm = math.sqrt(sum(v * v for v in gw) + gb * gb)
        self.assertAlmostEqual(actual_norm, 2.5, places=10)

    def test_micro_batch_accumulation_equals_single_full_batch_step(self) -> None:
        samples = [
            _sample(i, (0.2 * i, -0.1 * i, 0.05 * i, 0.15 * i), 1.2 + 0.02 * i)
            for i in range(1, 13)
        ]
        cfg = OptimizerConfig(feature_dim=4, learning_rate=0.05, ridge_alpha=0.01, max_grad_norm=5.0)
        opt = TapOptimizerService(cfg)
        init = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)

        # Full batch
        full_acc = reduce_weighted_samples(samples, 4)
        st_full = opt.accumulate_shard(init, full_acc, "carb-v1")
        _, rep_full = opt.apply_accumulated_step(st_full)

        # Micro-batches of size 3
        st_micro = init
        for i in range(0, len(samples), 3):
            st_micro = opt.accumulate_shard(
                st_micro,
                reduce_weighted_samples(samples[i : i + 3], 4),
                "carb-v1",
            )
        _, rep_micro = opt.apply_accumulated_step(st_micro)

        self.assertEqual(rep_micro.micro_batches_merged, 4)
        self.assertAlmostEqual(rep_micro.bias_after, rep_full.bias_after, places=13)
        for w1, w2 in zip(rep_micro.weights_after, rep_full.weights_after):
            self.assertAlmostEqual(w1, w2, places=13)
        self.assertLess(rep_full.loss_after, rep_full.loss_before)

    def test_empty_pending_step_is_noop(self) -> None:
        opt = TapOptimizerService(OptimizerConfig(feature_dim=4))
        init = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        nxt, rep = opt.apply_accumulated_step(init)
        self.assertEqual(nxt.step_count, 0)
        self.assertEqual(rep.active_samples, 0)
        self.assertEqual(nxt.weights, init.weights)

    def test_optimizer_state_snapshot_roundtrip(self) -> None:
        opt = TapOptimizerService(OptimizerConfig(feature_dim=4))
        init = OptimizerState.initial(recipe_version="carb-v1", feature_dim=4)
        acc = reduce_weighted_samples([_sample(1, (0.4, -0.2, 0.1, 0.3), 1.33)], 4)
        pending = opt.accumulate_shard(init, acc, "carb-v1")
        restored = OptimizerState.from_snapshot_dict(pending.to_snapshot_dict())
        self.assertEqual(restored.recipe_version, pending.recipe_version)
        self.assertEqual(restored.pending_accumulator, pending.pending_accumulator)


if __name__ == "__main__":
    unittest.main()
