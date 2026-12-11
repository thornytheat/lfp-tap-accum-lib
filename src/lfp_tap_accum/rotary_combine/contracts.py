"""Public data contracts for anchored shifted-difference rotary shard reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

DEC_PRECISION: int = 52


@dataclass(frozen=True)
class ShardAccumulator:
    """Exact anchored sufficient statistics for a kiln shard or micro-batch slice."""

    shard_id: str
    feature_dim: int
    active_count: int
    weight_sum: Decimal
    anchor_x: tuple[Decimal, ...]
    anchor_y: Decimal
    shifted_wx: tuple[Decimal, ...]
    shifted_wy: Decimal
    shifted_wxx: tuple[tuple[Decimal, ...], ...]
    shifted_wxy: tuple[Decimal, ...]
    shifted_wyy: Decimal
    key_digest: str

    @classmethod
    def empty(cls, feature_dim: int, shard_id: str = "empty") -> "ShardAccumulator":
        z = Decimal(0)
        zs = tuple(z for _ in range(feature_dim))
        zm = tuple(zs for _ in range(feature_dim))
        return cls(shard_id, feature_dim, 0, z, zs, z, zs, z, zm, zs, z, "")

    @property
    def is_empty(self) -> bool:
        return self.active_count == 0 or self.weight_sum == 0

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "feature_dim": self.feature_dim,
            "active_count": self.active_count,
            "weight_sum": str(self.weight_sum),
            "anchor_x": [str(v) for v in self.anchor_x],
            "anchor_y": str(self.anchor_y),
            "shifted_wx": [str(v) for v in self.shifted_wx],
            "shifted_wy": str(self.shifted_wy),
            "shifted_wxx": [[str(cell) for cell in row] for row in self.shifted_wxx],
            "shifted_wxy": [str(v) for v in self.shifted_wxy],
            "shifted_wyy": str(self.shifted_wyy),
            "key_digest": self.key_digest,
        }

    @classmethod
    def from_snapshot_dict(cls, payload: dict[str, Any]) -> "ShardAccumulator":
        return cls(
            shard_id=str(payload["shard_id"]),
            feature_dim=int(payload["feature_dim"]),
            active_count=int(payload["active_count"]),
            weight_sum=Decimal(str(payload["weight_sum"])),
            anchor_x=tuple(Decimal(str(v)) for v in payload["anchor_x"]),
            anchor_y=Decimal(str(payload["anchor_y"])),
            shifted_wx=tuple(Decimal(str(v)) for v in payload["shifted_wx"]),
            shifted_wy=Decimal(str(payload["shifted_wy"])),
            shifted_wxx=tuple(tuple(Decimal(str(c)) for c in row) for row in payload["shifted_wxx"]),
            shifted_wxy=tuple(Decimal(str(v)) for v in payload["shifted_wxy"]),
            shifted_wyy=Decimal(str(payload["shifted_wyy"])),
            key_digest=str(payload.get("key_digest", "")),
        )


@dataclass(frozen=True)
class ReducedMomentBundle:
    """Floating-point summary derived from an exact ShardAccumulator."""

    active_count: int
    weight_sum: float
    mean_x: tuple[float, ...]
    mean_y: float
    var_y: float
    key_digest: str
    accumulator: ShardAccumulator

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "weight_sum": self.weight_sum,
            "mean_x": list(self.mean_x),
            "mean_y": self.mean_y,
            "var_y": self.var_y,
            "key_digest": self.key_digest,
        }
