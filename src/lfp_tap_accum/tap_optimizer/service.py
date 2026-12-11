"""Exact weighted ridge gradient evaluation, norm clipping, and version-isolated stepping."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from ..rotary_combine.contracts import DEC_PRECISION, ShardAccumulator
from ..rotary_combine.service import merge_accumulators
from .contracts import GradientStepReport, OptimizerConfig, OptimizerState, RecipeVersionLockError


def _dec(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def predict_tap_density(features: Sequence[float], weights: Sequence[float], bias: float) -> float:
    """Predict cathode tap density (g/cm^3) from scaled process features."""
    if len(features) != len(weights):
        raise ValueError(f"feature dim {len(features)} != weight dim {len(weights)}")
    with localcontext() as ctx:
        ctx.prec = DEC_PRECISION
        total = _dec(bias)
        for x, w in zip(features, weights):
            total += _dec(x) * _dec(w)
        return float(total)


def compute_exact_ridge_gradient(
    accumulator: ShardAccumulator,
    weights: Sequence[float],
    bias: float,
    ridge_alpha: float,
) -> tuple[tuple[float, ...], float, float]:
    """Compute (grad_weights, grad_bias, objective_loss) exactly from anchored sufficient moments."""
    dim = accumulator.feature_dim
    if len(weights) != dim:
        raise ValueError(f"weight dim {len(weights)} != accumulator dim {dim}")
    if accumulator.is_empty:
        return tuple(0.0 for _ in range(dim)), 0.0, 0.0

    with localcontext() as ctx:
        ctx.prec = DEC_PRECISION
        w_vec = [_dec(v) for v in weights]
        alpha_dec = _dec(ridge_alpha)
        total_w = accumulator.weight_sum

        r0 = _dec(bias) - accumulator.anchor_y + sum((w_vec[j] * accumulator.anchor_x[j] for j in range(dim)), Decimal(0))
        w_dot_sx = sum((w_vec[j] * accumulator.shifted_wx[j] for j in range(dim)), Decimal(0))
        sum_alpha_r = total_w * r0 + w_dot_sx - accumulator.shifted_wy
        grad_b_dec = sum_alpha_r / total_w

        grad_w_dec: list[Decimal] = []
        quad_wxx = dot_wxy = Decimal(0)
        for j in range(dim):
            wxx_j = sum((w_vec[k] * accumulator.shifted_wxx[j][k] for k in range(dim)), Decimal(0))
            quad_wxx += w_vec[j] * wxx_j
            dot_wxy += w_vec[j] * accumulator.shifted_wxy[j]
            num_j = accumulator.anchor_x[j] * sum_alpha_r + r0 * accumulator.shifted_wx[j] + wxx_j - accumulator.shifted_wxy[j]
            grad_w_dec.append((num_j / total_w) + alpha_dec * w_vec[j])

        sum_r2 = max(
            Decimal(0),
            total_w * r0 * r0
            + Decimal(2) * r0 * (w_dot_sx - accumulator.shifted_wy)
            + quad_wxx
            - Decimal(2) * dot_wxy
            + accumulator.shifted_wyy,
        )
        w_sq_norm = sum((wj * wj for wj in w_vec), Decimal(0))
        loss_dec = (sum_r2 / (Decimal(2) * total_w)) + (Decimal("0.5") * alpha_dec * w_sq_norm)
        return tuple(float(g) for g in grad_w_dec), float(grad_b_dec), float(loss_dec)


def clip_gradient_vector(
    grad_weights: Sequence[float],
    grad_bias: float,
    max_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Apply L2 gradient norm clipping without overflow on large gradients."""
    full_vec = list(grad_weights) + [grad_bias]
    max_abs = max((abs(v) for v in full_vec), default=0.0)
    if max_abs == 0.0:
        return tuple(0.0 for _ in grad_weights), 0.0, 0.0, 0.0, False

    raw_norm = max_abs * math.sqrt(sum((v / max_abs) ** 2 for v in full_vec))
    if raw_norm <= max_norm:
        return tuple(float(v) for v in grad_weights), float(grad_bias), raw_norm, raw_norm, False

    scale = max_norm / raw_norm
    return tuple(float(v * scale) for v in grad_weights), float(grad_bias * scale), raw_norm, max_norm, True


class TapOptimizerService:
    """Version-locked weighted ridge optimizer supporting micro-batch accumulation."""

    def __init__(self, config: OptimizerConfig | None = None) -> None:
        self._cfg = config or OptimizerConfig()

    @property
    def config(self) -> OptimizerConfig:
        return self._cfg

    def switch_recipe_version(
        self,
        state: OptimizerState,
        new_recipe_version: str,
        reset_parameters: bool = False,
        initial_bias: float = 1.25,
    ) -> OptimizerState:
        """Transition recipe lock and forcibly clear any pending cross-version accumulator."""
        if new_recipe_version == state.recipe_version and state.pending_accumulator.is_empty:
            return state
        fresh_weights = tuple(0.0 for _ in range(self._cfg.feature_dim)) if reset_parameters else state.weights
        fresh_bias = float(initial_bias) if reset_parameters else state.bias
        return OptimizerState(
            new_recipe_version, state.step_count, state.version_reset_count + 1,
            fresh_weights, fresh_bias, ShardAccumulator.empty(self._cfg.feature_dim, "pending"), 0,
        )

    def accumulate_shard(
        self, state: OptimizerState, shard_accumulator: ShardAccumulator, recipe_version: str
    ) -> OptimizerState:
        """Merge a shard accumulator into pending state after verifying recipe version lock."""
        if recipe_version != state.recipe_version:
            if self._cfg.strict_version_lock:
                raise RecipeVersionLockError(f"recipe mismatch: locked={state.recipe_version}, incoming={recipe_version}")
            state = self.switch_recipe_version(state, recipe_version)
        if shard_accumulator.is_empty:
            return state
        merged = merge_accumulators([state.pending_accumulator, shard_accumulator], "pending")
        return OptimizerState(
            state.recipe_version, state.step_count, state.version_reset_count,
            state.weights, state.bias, merged, state.pending_micro_batches + 1,
        )

    def apply_accumulated_step(self, state: OptimizerState) -> tuple[OptimizerState, GradientStepReport]:
        """Compute exact gradient on pending accumulator, clip norm, step weights, and clear buffer."""
        acc = state.pending_accumulator
        if acc.is_empty:
            zeros = tuple(0.0 for _ in range(self._cfg.feature_dim))
            empty_rep = GradientStepReport(
                state.recipe_version, state.step_count, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
                False, zeros, 0.0, state.weights, state.bias, "",
            )
            return state, empty_rep

        raw_gw, raw_gb, loss_before = compute_exact_ridge_gradient(acc, state.weights, state.bias, self._cfg.ridge_alpha)
        c_gw, c_gb, raw_norm, clip_norm, clipped = clip_gradient_vector(raw_gw, raw_gb, self._cfg.max_grad_norm)
        lr = self._cfg.learning_rate
        new_weights = tuple(w - lr * g for w, g in zip(state.weights, c_gw))
        new_bias = state.bias - lr * c_gb
        _, _, loss_after = compute_exact_ridge_gradient(acc, new_weights, new_bias, self._cfg.ridge_alpha)

        next_step = state.step_count + 1
        next_state = OptimizerState(
            state.recipe_version, next_step, state.version_reset_count, new_weights, new_bias,
            ShardAccumulator.empty(self._cfg.feature_dim, "pending"), 0,
        )
        report = GradientStepReport(
            state.recipe_version, next_step, state.pending_micro_batches, acc.active_count,
            float(acc.weight_sum), loss_before, loss_after, raw_norm, clip_norm, clipped,
            c_gw, c_gb, new_weights, new_bias, acc.key_digest,
        )
        return next_state, report
