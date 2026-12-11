"""Public contracts for the cathode tap density transactional SQLite ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..tap_optimizer.contracts import GradientStepReport, OptimizerState


class OptimisticLockError(RuntimeError):
    """Raised when a commit targets a stale ledger revision."""


class BatchContentConflictError(RuntimeError):
    """Raised when a retried batch_id carries different hopper data than the booked receipt.

    The ledger is intentionally left untouched: callers must allocate a new batch_id
    (or explicitly retract the old one) instead of silently overwriting the receipt.
    """


@dataclass(frozen=True)
class CarbonRecipeRule:
    """Registered carbonization process rule version."""

    recipe_version: str
    learning_rate: float
    ridge_alpha: float
    max_grad_norm: float
    notes: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Idempotent transaction receipt for an aligned kiln batch commit."""

    batch_id: str
    recipe_version: str
    shard_id: str
    status: str
    duplicate: bool
    revision: int
    active_samples: int
    key_digest: str
    step_report: GradientStepReport
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "recipe_version": self.recipe_version,
            "shard_id": self.shard_id,
            "status": self.status,
            "duplicate": self.duplicate,
            "revision": self.revision,
            "active_samples": self.active_samples,
            "key_digest": self.key_digest,
            "step_report": self.step_report.to_dict(),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of rolling back a late or invalid kiln shard batch."""

    batch_id: str
    retracted: bool
    already_retracted: bool
    new_revision: int
    restored_step_count: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LedgerRecoveryReport:
    """Telemetry for rebuilding the checkpoint purely from the remaining booked batches."""

    batches_replayed: int
    batches_skipped_retracted: int
    recovered_revision: int
    recovered_step_count: int
    weights: tuple[float, ...]
    bias: float
    elapsed_ms: float
    peak_kb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batches_replayed": self.batches_replayed,
            "batches_skipped_retracted": self.batches_skipped_retracted,
            "recovered_revision": self.recovered_revision,
            "recovered_step_count": self.recovered_step_count,
            "weights": list(self.weights),
            "bias": self.bias,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_kb": round(self.peak_kb, 3),
        }


@dataclass(frozen=True)
class LedgerSnapshot:
    """Current materialized checkpoint state and recent commits from SQLite."""

    revision: int
    recipe_version: str
    state: OptimizerState
    committed_batches: int
    retracted_batches: int
    recent_receipts: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "recipe_version": self.recipe_version,
            "state": self.state.to_snapshot_dict(),
            "committed_batches": self.committed_batches,
            "retracted_batches": self.retracted_batches,
            "recent_receipts": list(self.recent_receipts),
        }
