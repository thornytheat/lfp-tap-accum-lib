"""Overflow-safe feature rescaling with sentinel exclusion and zero-variance protection."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from ..hopper_slice.contracts import FEATURE_KEYS, HopperBatchSlice, HopperReading
from .contracts import FeatureScaleSpec, ScaledHopperSample, ScalingProfile

DEFAULT_SENTINELS: frozenset[float] = frozenset({-999.0, -9999.0, 999999.0})
HIGH_PREC_DIGITS = 52


def _is_sentinel_or_invalid(value: float | None, sentinels: frozenset[float]) -> bool:
    return value is None or not math.isfinite(value) or value in sentinels


def compute_safe_dispersion(values: Sequence[float]) -> tuple[float, float, bool]:
    """Compute (mean, std, is_constant) without overflow/underflow at 1e120 or 1e-120."""
    count = len(values)
    if count == 0:
        return 0.0, 1.0, True
    if count == 1:
        return float(values[0]), 1.0, True

    ordered = sorted(float(v) for v in values)
    if ordered[-1] == ordered[0]:
        return ordered[0], 1.0, True

    with localcontext() as ctx:
        ctx.prec = HIGH_PREC_DIGITS
        anchor = Decimal.from_float(ordered[0])
        shifted_sum = sum((Decimal.from_float(v) - anchor for v in ordered), Decimal(0))
        mean_dec = anchor + (shifted_sum / Decimal(count))

        devs = [Decimal.from_float(v) - mean_dec for v in ordered]
        max_abs = max(abs(d) for d in devs)
        if max_abs == 0:
            return float(mean_dec), 1.0, True

        # Normalize deviations by max_abs before squaring to prevent 1e120 overflow / 1e-120 underflow.
        norm_sq_sum = sum(((d / max_abs) * (d / max_abs) for d in devs), Decimal(0))
        spread_dec = max_abs * (norm_sq_sum / Decimal(count)).sqrt()
        center, spread = float(mean_dec), float(spread_dec)

    if not math.isfinite(spread) or spread == 0.0:
        return center, 1.0, True
    return center, spread, False


def fit_scaling_profile(
    readings: Sequence[HopperReading],
    recipe_version: str = "carb-v1",
    sentinels: frozenset[float] = DEFAULT_SENTINELS,
    clip_sigma: float = 12.0,
) -> ScalingProfile:
    """Fit a versioned ScalingProfile strictly excluding missing sentinels and non-finite inputs."""
    specs: dict[str, FeatureScaleSpec] = {}
    active_readings = [r for r in readings if not r.is_padding and not r.empty_hopper]

    for name in FEATURE_KEYS:
        valid_vals: list[float] = []
        missing_count = 0
        for row in active_readings:
            raw = getattr(row, name)
            if _is_sentinel_or_invalid(raw, sentinels):
                missing_count += 1
            else:
                valid_vals.append(float(raw))
        center, spread, is_constant = compute_safe_dispersion(valid_vals)
        specs[name] = FeatureScaleSpec(
            feature_name=name,
            center=center,
            spread=spread,
            valid_count=len(valid_vals),
            missing_count=missing_count,
            is_constant=is_constant,
            min_observed=min(valid_vals) if valid_vals else 0.0,
            max_observed=max(valid_vals) if valid_vals else 0.0,
        )

    return ScalingProfile(recipe_version, FEATURE_KEYS, specs, len(active_readings), clip_sigma)


def _safe_zscore(raw_value: float, spec: FeatureScaleSpec, clip_sigma: float) -> float:
    if spec.is_constant or spec.spread == 0.0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = HIGH_PREC_DIGITS
        scaled = float((Decimal.from_float(raw_value) - Decimal.from_float(spec.center)) / Decimal.from_float(spec.spread))
    if not math.isfinite(scaled):
        return math.copysign(clip_sigma, raw_value - spec.center)
    return max(-clip_sigma, min(clip_sigma, scaled))


def transform_reading(
    reading: HopperReading,
    profile: ScalingProfile,
    sentinels: frozenset[float] = DEFAULT_SENTINELS,
) -> ScaledHopperSample:
    """Apply a versioned ScalingProfile to a single hopper reading."""
    if reading.tap_density is None or not math.isfinite(reading.tap_density):
        raise ValueError(f"hopper {reading.hopper_id} missing finite tap_density target")

    scaled_vals: list[float] = []
    missing_flags: list[bool] = []
    for name in profile.feature_order:
        raw = getattr(reading, name)
        if _is_sentinel_or_invalid(raw, sentinels):
            scaled_vals.append(0.0)
            missing_flags.append(True)
        else:
            scaled_vals.append(_safe_zscore(float(raw), profile.spec_for(name), profile.clip_sigma))
            missing_flags.append(False)

    return ScaledHopperSample(
        canonical_key=reading.canonical_key(),
        kiln_id=reading.kiln_id,
        hopper_id=reading.hopper_id,
        shard_id=reading.effective_shard(),
        sinter_ts_sec=reading.sinter_ts_sec,
        recipe_version=profile.recipe_version,
        scaled_features=tuple(scaled_vals),
        missing_mask=tuple(missing_flags),
        tap_density=float(reading.tap_density),
        base_weight=float(reading.sample_weight),
    )


class CarbonRescaleService:
    """Manages versioned scaling profiles for carbonization recipes."""

    def __init__(self, missing_sentinels: Iterable[float] = DEFAULT_SENTINELS, clip_sigma: float = 12.0) -> None:
        self._sentinels = frozenset(float(v) for v in missing_sentinels)
        self._clip_sigma = float(clip_sigma)
        self._profiles: dict[str, ScalingProfile] = {}

    def fit_and_register(self, readings: Sequence[HopperReading], recipe_version: str) -> ScalingProfile:
        profile = fit_scaling_profile(readings, recipe_version, self._sentinels, self._clip_sigma)
        self._profiles[recipe_version] = profile
        return profile

    def get_profile(self, recipe_version: str) -> ScalingProfile:
        if recipe_version not in self._profiles:
            raise KeyError(f"scaling profile not registered for recipe {recipe_version}")
        return self._profiles[recipe_version]

    def transform_slice(self, batch_slice: HopperBatchSlice, profile: ScalingProfile) -> list[ScaledHopperSample]:
        return [transform_reading(r, profile, self._sentinels) for r in batch_slice.active_readings]
