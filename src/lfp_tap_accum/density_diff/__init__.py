"""Pre/post tap density residual auditing, five-mode equivalence verification, and O(N) benchmarking."""

from .contracts import FiveModeParityReport, ModeOutcome, ResidualAudit, ThroughputBenchReport
from .service import DensityDiffService, compare_residuals, verify_five_mode_parity

__all__ = [
    "DensityDiffService", "FiveModeParityReport", "ModeOutcome", "ResidualAudit",
    "ThroughputBenchReport", "compare_residuals", "verify_five_mode_parity",
]
