"""Public data contracts for rotary kiln hopper sampling and micro-batch slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_KEYS: tuple[str, ...] = ("carbon_coat_ratio", "kiln_rpm", "oxygen_ppm", "peak_temp_c")


@dataclass(frozen=True)
class SinterWindow:
    """Half-open sintering time window [start_sec, end_sec)."""

    start_sec: int
    end_sec: int

    def __post_init__(self) -> None:
        if self.end_sec <= self.start_sec:
            raise ValueError(f"invalid sintering window: {self.end_sec} <= {self.start_sec}")

    def contains(self, ts_sec: int) -> bool:
        return self.start_sec <= ts_sec < self.end_sec


@dataclass(frozen=True)
class HopperReading:
    """Single rotary carbonization kiln hopper observation."""

    kiln_id: str
    hopper_id: str
    sinter_ts_sec: int
    seq_no: int
    carbon_coat_ratio: float | None
    kiln_rpm: float | None
    oxygen_ppm: float | None
    peak_temp_c: float | None
    tap_density: float | None
    sample_weight: float = 1.0
    is_padding: bool = False
    empty_hopper: bool = False
    recipe_version: str = "carb-v1"
    shard_id: str = ""

    def canonical_key(self) -> tuple[str, int, str, int]:
        return (self.kiln_id, self.sinter_ts_sec, self.hopper_id, self.seq_no)

    def feature_map(self) -> dict[str, float | None]:
        return {k: getattr(self, k) for k in FEATURE_KEYS}

    def effective_shard(self) -> str:
        return self.shard_id if self.shard_id else self.kiln_id

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HopperReading":
        return cls(
            kiln_id=str(payload["kiln_id"]),
            hopper_id=str(payload["hopper_id"]),
            sinter_ts_sec=int(payload["sinter_ts_sec"]),
            seq_no=int(payload.get("seq_no", 0)),
            carbon_coat_ratio=_opt_float(payload.get("carbon_coat_ratio")),
            kiln_rpm=_opt_float(payload.get("kiln_rpm")),
            oxygen_ppm=_opt_float(payload.get("oxygen_ppm")),
            peak_temp_c=_opt_float(payload.get("peak_temp_c")),
            tap_density=_opt_float(payload.get("tap_density")),
            sample_weight=float(payload.get("sample_weight", 1.0)),
            is_padding=bool(payload.get("is_padding", False)),
            empty_hopper=bool(payload.get("empty_hopper", False)),
            recipe_version=str(payload.get("recipe_version", "carb-v1")),
            shard_id=str(payload.get("shard_id", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SliceAudit:
    """Counters summarizing dropped, masked, and retained hopper slots."""

    total_received: int
    retained_count: int
    masked_padding_count: int
    empty_hopper_count: int
    window_clipped_count: int
    invalid_target_count: int
    deduplicated_count: int
    slice_count: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class HopperBatchSlice:
    """Canonical micro-batch slice with explicit active slot mask."""

    slice_index: int
    shard_id: str
    readings: tuple[HopperReading, ...]
    slot_mask: tuple[bool, ...]
    canonical_keys: tuple[tuple[str, int, str, int], ...] = field(default_factory=tuple)

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.slot_mask if flag)

    @property
    def active_readings(self) -> tuple[HopperReading, ...]:
        return tuple(r for r, active in zip(self.readings, self.slot_mask) if active)


def _opt_float(value: Any) -> float | None:
    return None if value is None or value == "" else float(value)
