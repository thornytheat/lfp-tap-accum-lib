"""Rule-version-locked micro-batch ridge gradient accumulation and norm-clipped stepping."""

from .contracts import GradientStepReport, OptimizerConfig, OptimizerState, RecipeVersionLockError
from .service import TapOptimizerService, clip_gradient_vector, compute_exact_ridge_gradient, predict_tap_density

__all__ = [
    "GradientStepReport", "OptimizerConfig", "OptimizerState", "RecipeVersionLockError",
    "TapOptimizerService", "clip_gradient_vector", "compute_exact_ridge_gradient", "predict_tap_density",
]
