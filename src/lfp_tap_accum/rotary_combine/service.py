"""Canonical key-ordered anchored Decimal reduction for deterministic shard merging."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Iterable, Sequence

from ..kiln_sentinel.contracts import WeightedSample
from .contracts import DEC_PRECISION, ReducedMomentBundle, ShardAccumulator

MASK_128 = (1 << 128) - 1


def _to_dec(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def _combine_digests(digests: Iterable[str]) -> str:
    """Associative, commutative 128-bit modular multiset fingerprint."""
    acc = 0
    seen = False
    for token in digests:
        if token:
            acc = (acc + int(token, 16)) & MASK_128
            seen = True
    return f"{acc:032x}" if seen else ""


def _key_token(key: tuple[str, int, str, int]) -> str:
    return hashlib.sha256(f"{key[0]}:{key[1]}:{key[2]}:{key[3]}".encode("utf-8")).hexdigest()[:32]


def weighted_anchored_sum(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute (weight_sum, weighted_mean, weighted_variance) with anchored Decimal shifting."""
    if not values:
        z = Decimal(0)
        return z, z, z
    w_seq = [1.0] * len(values) if weights is None else list(weights)
    if len(w_seq) != len(values):
        raise ValueError("values and weights must have equal length")

    pairs = sorted(zip(values, w_seq), key=lambda p: (p[0], p[1]))
    with localcontext() as ctx:
        ctx.prec = DEC_PRECISION
        anchor = _to_dec(pairs[0][0])
        w_sum = s1 = s2 = Decimal(0)
        for val, wt in pairs:
            if wt <= 0.0:
                continue
            wd, dv = _to_dec(wt), _to_dec(val) - anchor
            w_sum += wd
            s1 += wd * dv
            s2 += wd * dv * dv
        if w_sum == 0:
            z = Decimal(0)
            return z, z, z
        mean_shift = s1 / w_sum
        var_val = max(Decimal(0), (s2 / w_sum) - (mean_shift * mean_shift))
        return w_sum, anchor + mean_shift, var_val


def _shift_accumulator(
    acc: ShardAccumulator,
    new_anchor_x: tuple[Decimal, ...],
    new_anchor_y: Decimal,
) -> ShardAccumulator:
    """Shift an accumulator's moments to a new common anchor without precision loss."""
    if acc.is_empty:
        return acc
    dim = acc.feature_dim
    with localcontext() as ctx:
        ctx.prec = DEC_PRECISION
        w = acc.weight_sum
        dx = [acc.anchor_x[j] - new_anchor_x[j] for j in range(dim)]
        dy = acc.anchor_y - new_anchor_y
        new_wx = tuple(acc.shifted_wx[j] + w * dx[j] for j in range(dim))
        new_wy = acc.shifted_wy + w * dy
        new_wxx = tuple(
            tuple(
                acc.shifted_wxx[j][k] + dx[k] * acc.shifted_wx[j] + dx[j] * acc.shifted_wx[k] + w * dx[j] * dx[k]
                for k in range(dim)
            )
            for j in range(dim)
        )
        new_wxy = tuple(
            acc.shifted_wxy[j] + dy * acc.shifted_wx[j] + dx[j] * acc.shifted_wy + w * dx[j] * dy
            for j in range(dim)
        )
        new_wyy = acc.shifted_wyy + Decimal(2) * dy * acc.shifted_wy + w * dy * dy

    return ShardAccumulator(
        acc.shard_id, dim, acc.active_count, w, new_anchor_x, new_anchor_y,
        new_wx, new_wy, new_wxx, new_wxy, new_wyy, acc.key_digest,
    )


def reduce_weighted_samples(
    samples: Sequence[WeightedSample],
    feature_dim: int,
    shard_id: str = "global",
) -> ShardAccumulator:
    """Reduce weighted samples into an exact canonical anchored ShardAccumulator."""
    active = sorted((ws for ws in samples if ws.effective_weight > 0.0), key=lambda ws: ws.sample.canonical_key)
    if not active:
        return ShardAccumulator.empty(feature_dim=feature_dim, shard_id=shard_id)

    with localcontext() as ctx:
        ctx.prec = DEC_PRECISION
        first = active[0].sample
        anchor_x = tuple(_to_dec(first.scaled_features[j]) for j in range(feature_dim))
        anchor_y = _to_dec(first.tap_density)
        w_sum = wy = wyy = Decimal(0)
        wx = [Decimal(0)] * feature_dim
        wxy = [Decimal(0)] * feature_dim
        wxx = [[Decimal(0)] * feature_dim for _ in range(feature_dim)]
        tokens: list[str] = []

        for ws in active:
            wd = _to_dec(ws.effective_weight)
            dx = [_to_dec(ws.sample.scaled_features[j]) - anchor_x[j] for j in range(feature_dim)]
            dy = _to_dec(ws.sample.tap_density) - anchor_y
            w_sum += wd
            wy += wd * dy
            wyy += wd * dy * dy
            for j in range(feature_dim):
                wdxj = wd * dx[j]
                wx[j] += wdxj
                wxy[j] += wdxj * dy
                for k in range(feature_dim):
                    wxx[j][k] += wdxj * dx[k]
            tokens.append(_key_token(ws.sample.canonical_key))

    return ShardAccumulator(
        shard_id, feature_dim, len(active), w_sum, anchor_x, anchor_y,
        tuple(wx), wy, tuple(tuple(row) for row in wxx), tuple(wxy), wyy, _combine_digests(tokens),
    )


def merge_accumulators(
    accumulators: Sequence[ShardAccumulator],
    merged_shard_id: str = "merged",
) -> ShardAccumulator:
    """Associatively and commutatively merge multiple ShardAccumulators into one exact state."""
    non_empty = [acc for acc in accumulators if not acc.is_empty]
    if not non_empty:
        return ShardAccumulator.empty(accumulators[0].feature_dim if accumulators else 4, merged_shard_id)

    dim = non_empty[0].feature_dim
    if any(acc.feature_dim != dim for acc in non_empty):
        raise ValueError(f"feature_dim mismatch across accumulators (expected {dim})")

    common_ax = tuple(min(acc.anchor_x[j] for acc in non_empty) for j in range(dim))
    common_ay = min(acc.anchor_y for acc in non_empty)
    shifted = [_shift_accumulator(acc, common_ax, common_ay) for acc in non_empty]

    with localcontext() as ctx:
        ctx.prec = DEC_PRECISION
        total_count = sum(acc.active_count for acc in shifted)
        w_sum = sum((acc.weight_sum for acc in shifted), Decimal(0))
        wx = tuple(sum((acc.shifted_wx[j] for acc in shifted), Decimal(0)) for j in range(dim))
        wy = sum((acc.shifted_wy for acc in shifted), Decimal(0))
        wxx = tuple(
            tuple(sum((acc.shifted_wxx[j][k] for acc in shifted), Decimal(0)) for k in range(dim))
            for j in range(dim)
        )
        wxy = tuple(sum((acc.shifted_wxy[j] for acc in shifted), Decimal(0)) for j in range(dim))
        wyy = sum((acc.shifted_wyy for acc in shifted), Decimal(0))

    digest = _combine_digests(acc.key_digest for acc in shifted)
    return ShardAccumulator(merged_shard_id, dim, total_count, w_sum, common_ax, common_ay, wx, wy, wxx, wxy, wyy, digest)


class RotaryCombineService:
    """Deterministic multi-kiln shard reduction service."""

    def __init__(self, feature_dim: int = 4) -> None:
        self._feature_dim = feature_dim

    def reduce_slice(self, samples: Sequence[WeightedSample], shard_id: str = "global") -> ShardAccumulator:
        return reduce_weighted_samples(samples, self._feature_dim, shard_id)

    def merge_shards(
        self, shard_accumulators: Sequence[ShardAccumulator], merged_shard_id: str = "merged"
    ) -> ReducedMomentBundle:
        return self.summarize(merge_accumulators(shard_accumulators, merged_shard_id))

    def summarize(self, acc: ShardAccumulator) -> ReducedMomentBundle:
        if acc.is_empty:
            return ReducedMomentBundle(0, 0.0, tuple(0.0 for _ in range(acc.feature_dim)), 0.0, 0.0, acc.key_digest, acc)
        with localcontext() as ctx:
            ctx.prec = DEC_PRECISION
            w = acc.weight_sum
            mean_x = tuple(float(acc.anchor_x[j] + (acc.shifted_wx[j] / w)) for j in range(acc.feature_dim))
            mean_shift_y = acc.shifted_wy / w
            mean_y = float(acc.anchor_y + mean_shift_y)
            var_y = float(max(Decimal(0), (acc.shifted_wyy / w) - (mean_shift_y * mean_shift_y)))
            w_float = float(w)
        return ReducedMomentBundle(acc.active_count, w_float, mean_x, mean_y, var_y, acc.key_digest, acc)
