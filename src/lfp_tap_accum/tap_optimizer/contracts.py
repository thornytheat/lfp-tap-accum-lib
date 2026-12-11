"""Contracts for version-locked tap density ridge regression optimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..rotary_combine.contracts import ShardAccumulator


class RecipeVersionLockError(ValueError):
    """Raised when an incoming shard attempts to mix with a different locked recipe version."""


@dataclass(frozen=True)
class OptimizerConfig:
    """Hyperparameters for weighted ridge regression micro-batch accumulation."""

    feature_dim: int = 4
    learning_rate: float = 0.04
    ridge_alpha: float = 0.015
    max_grad_norm: float = 4.0
    strict_version_lock: bool = True

    def __post_init__(self) -> None:
        if self.feature_dim <= 0 or self.learning_rate <= 0.0 or self.ridge_alpha < 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("invalid optimizer hyperparameters")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OptimizerState:
    """Serializable parameter state and version-locked pending accumulator."""

    recipe_version: str
    step_count: int
    version_reset_count: int
    weights: tuple[float, ...]
    bias: float
    pending_accumulator: ShardAccumulator
    pending_micro_batches: int

    @classmethod
    def initial(
        cls,
        recipe_version: str = "carb-v1",
        feature_dim: int = 4,
        initial_bias: float = 1.25,
    ) -> "OptimizerState":
        return cls(
            recipe_version, 0, 0, tuple(0.0 for _ in range(feature_dim)),
            float(initial_bias), ShardAccumulator.empty(feature_dim, "pending"), 0,
        )

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "step_count": self.step_count,
            "version_reset_count": self.version_reset_count,
            "weights": list(self.weights),
            "bias": self.bias,
            "pending_accumulator": self.pending_accumulator.to_snapshot_dict(),
            "pending_micro_batches": self.pending_micro_batches,
        }

    @classmethod
    def from_snapshot_dict(cls, payload: dict[str, Any]) -> "OptimizerState":
        return cls(
            recipe_version=str(payload["recipe_version"]),
            step_count=int(payload["step_count"]),
            version_reset_count=int(payload["version_reset_count"]),
            weights=tuple(float(v) for v in payload["weights"]),
            bias=float(payload["bias"]),
            pending_accumulator=ShardAccumulator.from_snapshot_dict(payload["pending_accumulator"]),
            pending_micro_batches=int(payload["pending_micro_batches"]),
        )


@dataclass(frozen=True)
class GradientStepReport:
    """Telemetry produced after applying a version-locked micro-batch gradient step."""

    recipe_version: str
    step_index: int
    micro_batches_merged: int
    active_samples: int
    weight_sum: float
    loss_before: float
    loss_after: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    grad_weights: tuple[float, ...]
    grad_bias: float
    weights_after: tuple[float, ...]
    bias_after: float
    key_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["grad_weights"] = list(self.grad_weights)
        data["weights_after"] = list(self.weights_after)
        return data
