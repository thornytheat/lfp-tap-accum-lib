"""Unit tests for rotary_combine anchored high-precision deterministic shard reduction."""

from __future__ import annotations

import random
import unittest

from lfp_tap_accum.carbon_rescale import ScaledHopperSample
from lfp_tap_accum.kiln_sentinel import SentinelVerdict, WeightedSample
from lfp_tap_accum.rotary_combine import (
    RotaryCombineService,
    ShardAccumulator,
    merge_accumulators,
    reduce_weighted_samples,
    weighted_anchored_sum,
)


def _ws(
    seq: int,
    features: tuple[float, ...],
    density: float,
    weight: float = 1.0,
    shard: str = "RCK-01",
) -> WeightedSample:
    key = (shard, 1000 + seq, f"H-{seq}", seq)
    sample = ScaledHopperSample(
        canonical_key=key,
        kiln_id=shard,
        hopper_id=f"H-{seq}",
        shard_id=shard,
        sinter_ts_sec=1000 + seq,
        recipe_version="carb-v1",
        scaled_features=features,
        missing_mask=(False, False, False, False),
        tap_density=density,
        base_weight=weight,
    )
    verdict = SentinelVerdict(
        canonical_key=key,
        status="accepted",
        reason="nominal",
        weight_multiplier=1.0,
        heavy_tail_preserved=False,
    )
    return WeightedSample(sample=sample, effective_weight=weight, verdict=verdict)


class TestRotaryCombine(unittest.TestCase):
    def test_catastrophic_cancellation_defense_at_1e9_plus_delta(self) -> None:
        base = 1_000_000_000.0
        vals = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        w_sum, mean_dec, var_dec = weighted_anchored_sum(vals)
        self.assertEqual(float(w_sum), 4.0)
        self.assertAlmostEqual(float(mean_dec - 1_000_000_000), 2.5, places=12)
        self.assertAlmostEqual(float(var_dec), 1.25, places=12)

    def test_order_invariance_under_reverse_and_random_shuffle(self) -> None:
        samples = [
            _ws(i, (0.1 * i, -0.2 * i, 0.05 * i, 0.3 * i), 1.15 + 0.013 * i, weight=1.0 + 0.1 * (i % 3))
            for i in range(1, 25)
        ]
        svc = RotaryCombineService(feature_dim=4)
        b_orig = svc.summarize(svc.reduce_slice(samples))
        b_rev = svc.summarize(svc.reduce_slice(list(reversed(samples))))

        shuffled = list(samples)
        random.Random(77).shuffle(shuffled)
        b_shuf = svc.summarize(svc.reduce_slice(shuffled))

        self.assertEqual(b_orig.key_digest, b_rev.key_digest)
        self.assertEqual(b_orig.key_digest, b_shuf.key_digest)
        self.assertAlmostEqual(b_orig.mean_y, b_rev.mean_y, places=15)
        self.assertAlmostEqual(b_orig.var_y, b_shuf.var_y, places=15)
        for a, b in zip(b_orig.mean_x, b_shuf.mean_x):
            self.assertAlmostEqual(a, b, places=15)

    def test_associative_merge_single_vs_micro_vs_full_vs_sharded(self) -> None:
        samples = [
            _ws(
                i,
                (1e9 + i * 0.25, -1e9 + i * 0.5, 0.1 * i, -0.3 * i),
                1e9 + 0.125 * i,
                weight=0.5 + (i % 4) * 0.25,
                shard=f"RCK-0{(i % 3) + 1}",
            )
            for i in range(1, 19)
        ]
        svc = RotaryCombineService(feature_dim=4)

        full_acc = reduce_weighted_samples(samples, feature_dim=4)
        single_merged = merge_accumulators([reduce_weighted_samples([s], 4) for s in samples])
        micro_merged = merge_accumulators(
            [reduce_weighted_samples(samples[i : i + 5], 4) for i in range(0, len(samples), 5)]
        )
        by_shard = {}
        for s in samples:
            by_shard.setdefault(s.sample.shard_id, []).append(s)
        shard_merged = merge_accumulators(
            [reduce_weighted_samples(by_shard[k], 4, shard_id=k) for k in sorted(by_shard, reverse=True)]
        )

        ref = svc.summarize(full_acc)
        for cand_acc in (single_merged, micro_merged, shard_merged):
            cand = svc.summarize(cand_acc)
            self.assertEqual(cand.active_count, ref.active_count)
            self.assertEqual(cand.key_digest, ref.key_digest)
            self.assertAlmostEqual(cand.mean_y, ref.mean_y, places=12)
            self.assertAlmostEqual(cand.var_y, ref.var_y, places=12)
            for m1, m2 in zip(ref.mean_x, cand.mean_x):
                self.assertAlmostEqual(m1, m2, places=12)

    def test_zero_weight_quarantined_samples_are_excluded(self) -> None:
        samples = [
            _ws(1, (1.0, 0.0, 0.0, 0.0), 1.30, weight=1.0),
            _ws(2, (99.0, 99.0, 99.0, 99.0), 9.99, weight=0.0),
        ]
        acc = reduce_weighted_samples(samples, feature_dim=4)
        self.assertEqual(acc.active_count, 1)
        bundle = RotaryCombineService(4).summarize(acc)
        self.assertAlmostEqual(bundle.mean_y, 1.30, places=12)

    def test_empty_accumulator_merge_returns_empty(self) -> None:
        e1 = ShardAccumulator.empty(feature_dim=4, shard_id="a")
        e2 = ShardAccumulator.empty(feature_dim=4, shard_id="b")
        merged = merge_accumulators([e1, e2])
        self.assertTrue(merged.is_empty)
        bundle = RotaryCombineService(4).summarize(merged)
        self.assertEqual(bundle.active_count, 0)
        self.assertEqual(bundle.mean_y, 0.0)

    def test_snapshot_dict_preserves_decimal_exactness(self) -> None:
        samples = [
            _ws(1, (1e9 + 0.1, 0.2, 0.3, 0.4), 1.25),
            _ws(2, (1e9 + 0.3, 0.5, 0.1, 0.2), 1.35),
        ]
        acc = reduce_weighted_samples(samples, feature_dim=4)
        restored = ShardAccumulator.from_snapshot_dict(acc.to_snapshot_dict())
        self.assertEqual(acc, restored)

    def test_feature_dim_mismatch_raises(self) -> None:
        a1 = reduce_weighted_samples([_ws(1, (0.1, 0.2, 0.3, 0.4), 1.2)], feature_dim=4)
        a2 = ShardAccumulator.empty(feature_dim=3)
        a2_nonempty = ShardAccumulator(
            shard_id="x",
            feature_dim=3,
            active_count=1,
            weight_sum=a1.weight_sum,
            anchor_x=a2.anchor_x,
            anchor_y=a2.anchor_y,
            shifted_wx=a2.shifted_wx,
            shifted_wy=a2.shifted_wy,
            shifted_wxx=a2.shifted_wxx,
            shifted_wxy=a2.shifted_wxy,
            shifted_wyy=a2.shifted_wyy,
            key_digest="abc",
        )
        with self.assertRaises(ValueError):
            merge_accumulators([a1, a2_nonempty])


if __name__ == "__main__":
    unittest.main()
