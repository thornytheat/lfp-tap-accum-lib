"""Residual reconciliation, five-mode numerical parity checker, and O(N) benchmark runner."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from ..kiln_sentinel.contracts import WeightedSample
from ..rotary_combine.service import RotaryCombineService
from ..tap_optimizer.contracts import OptimizerConfig, OptimizerState
from ..tap_optimizer.service import TapOptimizerService, predict_tap_density
from .contracts import FiveModeParityReport, ModeOutcome, ResidualAudit, ThroughputBenchReport


def _weighted_error_stats(
    samples: Sequence[WeightedSample], weights: Sequence[float], bias: float
) -> tuple[float, float, float, float, int]:
    w_sum = abs_sum = sq_sum = max_abs = 0.0
    count = 0
    for ws in samples:
        if ws.effective_weight <= 0.0:
            continue
        err = abs(predict_tap_density(ws.sample.scaled_features, weights, bias) - ws.sample.tap_density)
        wt = ws.effective_weight
        w_sum += wt
        abs_sum += wt * err
        sq_sum += wt * err * err
        max_abs = max(max_abs, err)
        count += 1
    if w_sum <= 0.0 or count == 0:
        return 0.0, 0.0, 0.0, 0.0, 0
    return abs_sum / w_sum, math.sqrt(sq_sum / w_sum), max_abs, w_sum, count


def compare_residuals(
    samples: Sequence[WeightedSample],
    state_before: OptimizerState,
    state_after: OptimizerState,
) -> ResidualAudit:
    """Compare weighted MAE, RMSE, and max error before vs after a gradient step."""
    mae_b, rmse_b, max_b, w_sum, cnt = _weighted_error_stats(samples, state_before.weights, state_before.bias)
    mae_a, rmse_a, max_a, _, _ = _weighted_error_stats(samples, state_after.weights, state_after.bias)
    return ResidualAudit(
        cnt, w_sum, mae_b, mae_a, rmse_b, rmse_a, max_b, max_a, rmse_a - rmse_b, rmse_a <= rmse_b + 1e-12
    )


def _run_chunked_mode(
    mode_name: str,
    chunks: Sequence[Sequence[WeightedSample]],
    initial_state: OptimizerState,
    opt_service: TapOptimizerService,
    combine_service: RotaryCombineService,
) -> ModeOutcome:
    state = initial_state
    for idx, chunk in enumerate(chunks):
        acc = combine_service.reduce_slice(chunk, shard_id=f"{mode_name}-{idx}")
        state = opt_service.accumulate_shard(state, acc, initial_state.recipe_version)
    _, rep = opt_service.apply_accumulated_step(state)
    return ModeOutcome(
        mode_name, rep.weights_after, rep.bias_after, rep.grad_weights,
        rep.grad_bias, rep.loss_before, rep.loss_after, rep.key_digest,
    )


def verify_five_mode_parity(
    samples: Sequence[WeightedSample],
    initial_state: OptimizerState,
    optimizer_config: OptimizerConfig | None = None,
    micro_batch_size: int = 4,
    tolerance: float = 1e-12,
    shuffle_seed: int = 1410,
) -> FiveModeParityReport:
    """Verify exact equivalence across single, micro-batch, full-batch, shuffled, and sharded paths."""
    cfg = optimizer_config or OptimizerConfig(feature_dim=len(initial_state.weights))
    opt_svc, comb_svc = TapOptimizerService(cfg), RotaryCombineService(cfg.feature_dim)

    ordered = list(samples)
    span = max(1, micro_batch_size)
    shuf_span = max(2, span - 1)
    shuffled = list(ordered)
    random.Random(shuffle_seed).shuffle(shuffled)

    by_shard: dict[str, list[WeightedSample]] = {}
    for ws in ordered:
        by_shard.setdefault(ws.sample.shard_id, []).append(ws)

    mode_inputs = (
        ("single_record", [[s] for s in ordered]),
        ("micro_batch", [ordered[i : i + span] for i in range(0, len(ordered), span)]),
        ("full_batch", [ordered] if ordered else []),
        ("shuffled_order", [shuffled[i : i + shuf_span] for i in range(0, len(shuffled), shuf_span)]),
        ("multi_kiln_sharded", [by_shard[sid] for sid in sorted(by_shard.keys(), reverse=True)]),
    )
    outcomes = tuple(_run_chunked_mode(name, chunks, initial_state, opt_svc, comb_svc) for name, chunks in mode_inputs)

    ref = outcomes[2]
    max_param_diff = max_grad_diff = max_loss_diff = 0.0
    digest_aligned = True
    for item in outcomes:
        max_param_diff = max(
            max_param_diff, abs(ref.bias - item.bias), *(abs(a - b) for a, b in zip(ref.weights, item.weights))
        )
        max_grad_diff = max(
            max_grad_diff, abs(ref.grad_bias - item.grad_bias), *(abs(a - b) for a, b in zip(ref.grad_weights, item.grad_weights))
        )
        max_loss_diff = max(max_loss_diff, abs(ref.loss_before - item.loss_before), abs(ref.loss_after - item.loss_after))
        if item.key_digest != ref.key_digest:
            digest_aligned = False

    all_ok = max_param_diff <= tolerance and max_grad_diff <= tolerance and max_loss_diff <= tolerance and digest_aligned
    return FiveModeParityReport(
        ref.mode_name, tolerance, max_param_diff, max_grad_diff, max_loss_diff, digest_aligned, all_ok, outcomes
    )


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals)) - 1)))]


class DensityDiffService:
    """Reconciliation, parity verification, and O(N) performance telemetry service."""

    def audit_step(
        self, samples: Sequence[WeightedSample], state_before: OptimizerState, state_after: OptimizerState
    ) -> ResidualAudit:
        return compare_residuals(samples, state_before, state_after)

    def check_five_modes(
        self,
        samples: Sequence[WeightedSample],
        initial_state: OptimizerState,
        optimizer_config: OptimizerConfig | None = None,
        micro_batch_size: int = 4,
        tolerance: float = 1e-12,
    ) -> FiveModeParityReport:
        return verify_five_mode_parity(samples, initial_state, optimizer_config, micro_batch_size, tolerance)

    def benchmark_reduction(
        self,
        samples: Sequence[WeightedSample],
        initial_state: OptimizerState,
        batch_span: int = 32,
        optimizer_config: OptimizerConfig | None = None,
    ) -> ThroughputBenchReport:
        """Benchmark O(N) micro-batch reduction throughput, P95 slice latency, and peak memory."""
        cfg = optimizer_config or OptimizerConfig(feature_dim=len(initial_state.weights))
        opt_svc, comb_svc = TapOptimizerService(cfg), RotaryCombineService(cfg.feature_dim)
        span = max(1, int(batch_span))
        slices = [samples[i : i + span] for i in range(0, len(samples), span)]

        tracemalloc.start()
        t_start = time.perf_counter()
        latencies_ms: list[float] = []
        state = initial_state
        for idx, chunk in enumerate(slices):
            s0 = time.perf_counter()
            acc = comb_svc.reduce_slice(chunk, shard_id=f"bench-{idx}")
            state = opt_svc.accumulate_shard(state, acc, initial_state.recipe_version)
            latencies_ms.append((time.perf_counter() - s0) * 1000.0)
        opt_svc.apply_accumulated_step(state)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.sort()
        throughput = (len(samples) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        parity = verify_five_mode_parity(samples[: min(len(samples), 64)], initial_state, cfg, max(2, min(8, span)))
        return ThroughputBenchReport(
            len(samples), span, len(slices), elapsed_ms, throughput,
            _percentile(latencies_ms, 0.95), peak_bytes / 1024.0, parity.all_equivalent,
        )
