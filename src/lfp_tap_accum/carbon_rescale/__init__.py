"""Versioned process-feature rescaling, sentinel isolation, and extreme-magnitude guards."""

from .contracts import FeatureScaleSpec, ScaledHopperSample, ScalingProfile
from .service import CarbonRescaleService, compute_safe_dispersion, fit_scaling_profile, transform_reading

__all__ = [
    "CarbonRescaleService", "FeatureScaleSpec", "ScaledHopperSample",
    "ScalingProfile", "compute_safe_dispersion", "fit_scaling_profile", "transform_reading",
]
