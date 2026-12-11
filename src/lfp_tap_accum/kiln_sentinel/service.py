"""Physical boundary adjudication, ring/oxygen spike gating, and heavy-tail preservation."""

from __future__ import annotations

import math
from typing import Sequence

from ..carbon_rescale.contracts import ScaledHopperSample
from ..hopper_slice.contracts import HopperReading
from .contracts import KilnSentinelConfig, SentinelSummary, SentinelVerdict, WeightedSample

MISSING_SENTINELS: frozenset[float] = frozenset({-999.0, -9999.0, 999999.0})


def _is_present(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value not in MISSING_SENTINELS


def _check_physical_bounds(reading: HopperReading, cfg: KilnSentinelConfig) -> str | None:
    td = reading.tap_density
    if td is None or not math.isfinite(td) or not (cfg.min_tap_density <= td <= cfg.max_tap_density):
        return "tap_density_out_of_bounds"
    checks = (
        (reading.carbon_coat_ratio, cfg.min_carbon_ratio, cfg.max_carbon_ratio, "carbon_coat_out_of_bounds"),
        (reading.kiln_rpm, cfg.min_rpm, cfg.max_rpm, "kiln_rpm_out_of_bounds"),
        (reading.oxygen_ppm, cfg.min_oxygen_ppm, cfg.max_oxygen_ppm, "oxygen_ppm_out_of_bounds"),
        (reading.peak_temp_c, cfg.min_temp_c, cfg.max_temp_c, "peak_temp_out_of_bounds"),
    )
    for raw, lo, hi, reason in checks:
        if _is_present(raw) and not (lo <= float(raw) <= hi):  # type: ignore[arg-type]
            return reason
    return None


def is_heavy_tail_compaction(reading: HopperReading, cfg: KilnSentinelConfig) -> bool:
    """Identify legitimate high-carbon high-compaction LFP powder in the upper density tail."""
    if not (_is_present(reading.carbon_coat_ratio) and _is_present(reading.tap_density)):
        return False
    carbon = float(reading.carbon_coat_ratio)  # type: ignore[arg-type]
    density = float(reading.tap_density)  # type: ignore[arg-type]
    oxygen_ok = not _is_present(reading.oxygen_ppm) or float(reading.oxygen_ppm) <= cfg.heavy_tail_max_oxygen  # type: ignore[arg-type]
    rpm_ok = not _is_present(reading.kiln_rpm) or float(reading.kiln_rpm) >= cfg.ring_rpm_floor  # type: ignore[arg-type]
    return (
        carbon >= cfg.heavy_tail_min_carbon
        and cfg.heavy_tail_min_density <= density <= cfg.heavy_tail_max_density
        and oxygen_ok
        and rpm_ok
    )


def evaluate_sample_verdict(reading: HopperReading, cfg: KilnSentinelConfig) -> SentinelVerdict:
    """Adjudicate physical bounds, ring buildup, oxygen spikes, and heavy-tail retention."""
    key = reading.canonical_key()
    violation = _check_physical_bounds(reading, cfg)
    if violation is not None:
        return SentinelVerdict(key, "quarantined", violation, cfg.quarantine_weight, False)
    if is_heavy_tail_compaction(reading, cfg):
        return SentinelVerdict(key, "heavy_tail_retained", "high_carbon_compaction_tail", 1.0, True)
    if _is_present(reading.oxygen_ppm) and float(reading.oxygen_ppm) >= cfg.oxygen_spike_ppm:  # type: ignore[arg-type]
        return SentinelVerdict(key, "downweighted", "oxygen_sensor_spike", cfg.downweight_factor, False)
    if _is_present(reading.kiln_rpm) and float(reading.kiln_rpm) < cfg.ring_rpm_floor:  # type: ignore[arg-type]
        return SentinelVerdict(key, "downweighted", "kiln_ring_buildup_drag", cfg.downweight_factor, False)
    return SentinelVerdict(key, "accepted", "nominal", 1.0, False)


class KilnSentinelService:
    """Gates scaled hopper samples and applies shard-level spike quarantine."""

    def __init__(self, config: KilnSentinelConfig | None = None) -> None:
        self._cfg = config or KilnSentinelConfig()

    @property
    def config(self) -> KilnSentinelConfig:
        return self._cfg

    def screen_batch(
        self,
        raw_readings: Sequence[HopperReading],
        scaled_samples: Sequence[ScaledHopperSample],
    ) -> tuple[list[WeightedSample], SentinelSummary]:
        raw_by_key = {r.canonical_key(): r for r in raw_readings}
        preliminary: list[tuple[ScaledHopperSample, SentinelVerdict]] = []
        shard_total: dict[str, int] = {}
        shard_anomalies: dict[str, int] = {}

        for sample in scaled_samples:
            raw = raw_by_key.get(sample.canonical_key)
            if raw is None:
                verdict = SentinelVerdict(
                    sample.canonical_key, "quarantined", "missing_raw_reading", self._cfg.quarantine_weight, False
                )
            else:
                verdict = evaluate_sample_verdict(raw, self._cfg)
            preliminary.append((sample, verdict))
            shard = sample.shard_id
            shard_total[shard] = shard_total.get(shard, 0) + 1
            if verdict.status in {"downweighted", "quarantined"}:
                shard_anomalies[shard] = shard_anomalies.get(shard, 0) + 1

        quarantined_shards = sorted(
            s for s, tot in shard_total.items()
            if tot >= 3 and (shard_anomalies.get(s, 0) / tot) >= self._cfg.shard_spike_ratio_cap
        )
        q_set = set(quarantined_shards)

        weighted: list[WeightedSample] = []
        counts = {"accepted": 0, "heavy_tail_retained": 0, "downweighted": 0, "quarantined": 0}
        for sample, verdict in preliminary:
            final_verdict = verdict
            if sample.shard_id in q_set and not verdict.heavy_tail_preserved:
                final_verdict = SentinelVerdict(
                    sample.canonical_key, "quarantined", f"shard_spike_quarantine:{sample.shard_id}",
                    self._cfg.quarantine_weight, False,
                )
            counts[final_verdict.status] += 1
            weighted.append(WeightedSample(sample, sample.base_weight * final_verdict.weight_multiplier, final_verdict))

        summary = SentinelSummary(
            total_checked=len(weighted),
            accepted_count=counts["accepted"],
            heavy_tail_retained_count=counts["heavy_tail_retained"],
            downweighted_count=counts["downweighted"],
            quarantined_count=counts["quarantined"],
            quarantined_shards=tuple(quarantined_shards),
        )
        return weighted, summary
