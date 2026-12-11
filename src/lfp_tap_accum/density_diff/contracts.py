"""Contracts for tap density residual reconciliation, five-mode parity, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualAudit:
    """Pre-step vs post-step weighted tap density residual metrics."""

    sample_count: int
    weight_sum: float
    mae_before: float
    mae_after: float
    rmse_before: float
    rmse_after: float
    max_abs_err_before: float
    max_abs_err_after: float
    rmse_delta: float
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModeOutcome:
    """Parameter and gradient summary for a single execution mode."""

    mode_name: str
    weights: tuple[float, ...]
    bias: float
    grad_weights: tuple[float, ...]
    grad_bias: float
    loss_before: float
    loss_after: float
    key_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        data["grad_weights"] = list(self.grad_weights)
        return data


@dataclass(frozen=True)
class FiveModeParityReport:
    """Equivalence check across single, micro-batch, full-batch, shuffled, and sharded modes."""

    reference_mode: str
    tolerance: float
    max_param_diff: float
    max_grad_diff: float
    max_loss_diff: float
    digest_aligned: bool
    all_equivalent: bool
    modes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_mode": self.reference_mode,
            "tolerance": self.tolerance,
            "max_param_diff": self.max_param_diff,
            "max_grad_diff": self.max_grad_diff,
            "max_loss_diff": self.max_loss_diff,
            "digest_aligned": self.digest_aligned,
            "all_equivalent": self.all_equivalent,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class ThroughputBenchReport:
    """Runtime throughput, P95 slice latency, and tracemalloc peak memory report."""

    hoppers: int
    batch_span: int
    slices_executed: int
    elapsed_ms: float
    throughput_hoppers_per_sec: float
    p95_ms: float
    peak_kb: float
    parity_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "hoppers": self.hoppers,
            "batch_span": self.batch_span,
            "slices_executed": self.slices_executed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_hoppers_per_sec": round(self.throughput_hoppers_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "parity_ok": self.parity_ok,
        }
