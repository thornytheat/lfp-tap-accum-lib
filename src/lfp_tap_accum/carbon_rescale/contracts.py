"""Contracts for versioned carbonization process scaling and sentinel masking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..hopper_slice.contracts import FEATURE_KEYS


@dataclass(frozen=True)
class FeatureScaleSpec:
    """Scale parameters for a single carbonization kiln process channel."""

    feature_name: str
    center: float
    spread: float
    valid_count: int
    missing_count: int
    is_constant: bool
    min_observed: float
    max_observed: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingProfile:
    """Immutable versioned scaling profile across all canonical kiln process features."""

    recipe_version: str
    feature_order: tuple[str, ...]
    specs: dict[str, FeatureScaleSpec]
    sample_count: int
    clip_sigma: float = 12.0

    def spec_for(self, feature_name: str) -> FeatureScaleSpec:
        return self.specs[feature_name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "feature_order": list(self.feature_order),
            "sample_count": self.sample_count,
            "clip_sigma": self.clip_sigma,
            "specs": {k: self.specs[k].to_dict() for k in self.feature_order},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ScalingProfile":
        order = tuple(payload.get("feature_order", FEATURE_KEYS))
        raw_specs = payload["specs"]
        specs = {
            name: FeatureScaleSpec(
                feature_name=str(raw_specs[name]["feature_name"]),
                center=float(raw_specs[name]["center"]),
                spread=float(raw_specs[name]["spread"]),
                valid_count=int(raw_specs[name]["valid_count"]),
                missing_count=int(raw_specs[name]["missing_count"]),
                is_constant=bool(raw_specs[name]["is_constant"]),
                min_observed=float(raw_specs[name]["min_observed"]),
                max_observed=float(raw_specs[name]["max_observed"]),
            )
            for name in order
        }
        return cls(
            recipe_version=str(payload["recipe_version"]),
            feature_order=order,
            specs=specs,
            sample_count=int(payload["sample_count"]),
            clip_sigma=float(payload.get("clip_sigma", 12.0)),
        )


@dataclass(frozen=True)
class ScaledHopperSample:
    """Standardized hopper sample ready for sentinel gating and rotary accumulation."""

    canonical_key: tuple[str, int, str, int]
    kiln_id: str
    hopper_id: str
    shard_id: str
    sinter_ts_sec: int
    recipe_version: str
    scaled_features: tuple[float, ...]
    missing_mask: tuple[bool, ...]
    tap_density: float
    base_weight: float

    @property
    def missing_channel_count(self) -> int:
        return sum(1 for flag in self.missing_mask if flag)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["canonical_key"] = list(self.canonical_key)
        data["scaled_features"] = list(self.scaled_features)
        data["missing_mask"] = list(self.missing_mask)
        return data
