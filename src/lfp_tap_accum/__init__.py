"""LFP rotary carbonization kiln tap density micro-batch gradient alignment package."""

from .pipeline import (
    AlignmentRunResult,
    CathodeAlignmentPipeline,
    generate_kiln_hopper_stream,
)

__version__ = "0.2.0"

__all__ = [
    "AlignmentRunResult",
    "CathodeAlignmentPipeline",
    "__version__",
    "generate_kiln_hopper_stream",
]
