"""Public contracts for kiln anomaly gating and heavy-tail powder retention."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..carbon_rescale.contracts import ScaledHopperSample


@dataclass(frozen=True)
class KilnSentinelConfig:
    """Physical boundary limits and anomaly downweighting parameters."""

    min_carbon_ratio: float = 0.002
    max_carbon_ratio: float = 0.085
    min_rpm: float = 0.3
    max_rpm: float = 12.0
    min_oxygen_ppm: float = 0.0
    max_oxygen_ppm: float = 650.0
    min_temp_c: float = 520.0
    max_temp_c: float = 880.0
    min_tap_density: float = 0.75
    max_tap_density: float = 1.85
    oxygen_spike_ppm: float = 420.0
    ring_rpm_floor: float = 0.75
    heavy_tail_min_carbon: float = 0.022
    heavy_tail_min_density: float = 1.38
    heavy_tail_max_density: float = 1.72
    heavy_tail_max_oxygen: float = 220.0
    downweight_factor: float = 0.15
    quarantine_weight: float = 0.0
    shard_spike_ratio_cap: float = 0.50

    @classmethod
    def from_limits_dict(cls, payload: dict[str, Any]) -> "KilnSentinelConfig":
        b = payload.get("physical_bounds", {})
        h = payload.get("heavy_tail_compaction", {})
        t = payload.get("sentinel_thresholds", {})
        c_lo, c_hi = b.get("carbon_coat_ratio", [0.002, 0.085])
        r_lo, r_hi = b.get("kiln_rpm", [0.3, 12.0])
        o_lo, o_hi = b.get("oxygen_ppm", [0.0, 650.0])
        p_lo, p_hi = b.get("peak_temp_c", [520.0, 880.0])
        d_lo, d_hi = b.get("tap_density_g_cm3", [0.75, 1.85])
        return cls(
            float(c_lo), float(c_hi), float(r_lo), float(r_hi),
            float(o_lo), float(o_hi), float(p_lo), float(p_hi), float(d_lo), float(d_hi),
            oxygen_spike_ppm=float(t.get("oxygen_spike_ppm", 420.0)),
            heavy_tail_min_carbon=float(h.get("min_carbon_coat_ratio", 0.022)),
            heavy_tail_min_density=float(h.get("min_tap_density_g_cm3", 1.38)),
            heavy_tail_max_density=float(h.get("max_tap_density_g_cm3", 1.72)),
            heavy_tail_max_oxygen=float(h.get("max_oxygen_ppm", 220.0)),
            downweight_factor=float(t.get("downweight_factor", 0.15)),
            quarantine_weight=float(t.get("quarantine_weight", 0.0)),
        )


@dataclass(frozen=True)
class SentinelVerdict:
    """Disposition decision for a single hopper observation."""

    canonical_key: tuple[str, int, str, int]
    status: str
    reason: str
    weight_multiplier: float
    heavy_tail_preserved: bool


@dataclass(frozen=True)
class WeightedSample:
    """Scaled sample annotated with sentinel effective weight and verdict."""

    sample: ScaledHopperSample
    effective_weight: float
    verdict: SentinelVerdict

    @property
    def is_quarantined(self) -> bool:
        return self.effective_weight <= 0.0


@dataclass(frozen=True)
class SentinelSummary:
    """Aggregate sentinel counts across an aligned batch."""

    total_checked: int
    accepted_count: int
    heavy_tail_retained_count: int
    downweighted_count: int
    quarantined_count: int
    quarantined_shards: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["quarantined_shards"] = list(self.quarantined_shards)
        return data
