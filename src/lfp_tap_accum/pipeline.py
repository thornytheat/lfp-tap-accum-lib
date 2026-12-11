"""End-to-end orchestration pipeline for LFP rotary kiln tap density gradient alignment."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import threading
from typing import Any, Sequence

from .carbon_rescale.contracts import ScalingProfile
from .carbon_rescale.service import CarbonRescaleService
from .cathode_ledger.contracts import (
    BatchCommitReceipt,
    CarbonRecipeRule,
    LedgerRecoveryReport,
    LedgerSnapshot,
    RetractionResult,
)
from .cathode_ledger.service import CathodeLedgerService
from .density_diff.contracts import FiveModeParityReport, ResidualAudit, ThroughputBenchReport
from .density_diff.service import DensityDiffService
from .hopper_slice.contracts import FEATURE_KEYS, HopperReading, SinterWindow, SliceAudit
from .hopper_slice.service import HopperSliceService
from .kiln_sentinel.contracts import KilnSentinelConfig, SentinelSummary, WeightedSample
from .kiln_sentinel.service import KilnSentinelService
from .rotary_combine.contracts import ShardAccumulator
from .rotary_combine.service import RotaryCombineService, merge_accumulators
from .tap_optimizer.contracts import OptimizerConfig, OptimizerState
from .tap_optimizer.service import TapOptimizerService


@dataclass(frozen=True)
class AlignmentRunResult:
    """Structured result emitted after aligning, stepping, auditing, and committing a batch."""

    receipt: BatchCommitReceipt
    slice_audit: SliceAudit
    sentinel_summary: SentinelSummary
    residual_audit: ResidualAudit
    parity_report: FiveModeParityReport | None
    scaling_profile: ScalingProfile

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt": self.receipt.to_dict(),
            "slice_audit": self.slice_audit.to_dict(),
            "sentinel_summary": self.sentinel_summary.to_dict(),
            "residual_audit": self.residual_audit.to_dict(),
            "parity_report": self.parity_report.to_dict() if self.parity_report else None,
            "scaling_profile": self.scaling_profile.to_dict(),
        }


def _load_powder_limits(config_dir: Path | None = None) -> dict[str, Any]:
    candidates = [config_dir / "powder_limits.json"] if config_dir is not None else []
    candidates.append(Path(__file__).resolve().parents[2] / "config" / "powder_limits.json")
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def generate_kiln_hopper_stream(
    count: int = 120,
    seed: int = 1410,
    base_ts_sec: int = 1733800000,
    recipe_version: str = "carb-v1",
    inject_faults: bool = False,
) -> list[HopperReading]:
    """Generate realistic multi-kiln LFP carbonization hopper observations."""
    rng = random.Random(seed)
    kilns = ("RCK-01", "RCK-02", "RCK-03")
    readings: list[HopperReading] = []

    for idx in range(count):
        kiln_id = kilns[idx % len(kilns)]
        ts_sec = base_ts_sec + idx * 15
        carbon = 0.016 + 0.004 * math.sin(idx * 0.21) + rng.uniform(-0.002, 0.002)
        rpm = 2.4 + 0.25 * math.cos(idx * 0.17) + rng.uniform(-0.08, 0.08)
        oxygen = 95.0 + 25.0 * math.sin(idx * 0.13) + rng.uniform(-8.0, 8.0)
        peak_temp = 750.0 + 12.0 * math.cos(idx * 0.19) + rng.uniform(-4.0, 4.0)

        if idx % 25 == 7:
            carbon = 0.028 + rng.uniform(0.0, 0.004)
            oxygen = 110.0 + rng.uniform(-10.0, 10.0)
            tap_density = 1.48 + rng.uniform(-0.03, 0.06)
        else:
            raw_td = (
                1.24 + 6.2 * (carbon - 0.016) - 0.035 * (rpm - 2.4)
                - 0.0005 * (oxygen - 95.0) + 0.0018 * (peak_temp - 750.0) + rng.uniform(-0.012, 0.012)
            )
            tap_density = max(0.90, min(1.65, raw_td))

        is_padding = False
        if inject_faults:
            if idx % 31 == 3:
                oxygen = 510.0
            elif idx % 37 == 5:
                carbon = -999.0
            elif idx % 41 == 9:
                is_padding = True
            elif idx % 43 == 11:
                peak_temp = 980.0

        readings.append(
            HopperReading(
                kiln_id, f"H-{kiln_id[-2:]}-{idx:04d}", ts_sec, idx, round(carbon, 6),
                round(rpm, 4), round(oxygen, 3), round(peak_temp, 3), round(tap_density, 6),
                1.0, is_padding, False, recipe_version, kiln_id,
            )
        )
    return readings


class CathodeAlignmentPipeline:
    """Facade composing all seven LFP tap density alignment subsystems."""

    def __init__(self, db_path: str | Path = ":memory:", config_dir: Path | None = None) -> None:
        limits = _load_powder_limits(config_dir)
        sentinels = limits.get("missing_sentinels", [-999.0, -9999.0, 999999.0])
        opt_defaults = limits.get("optimizer_defaults", {})

        self.hopper_slice = HopperSliceService(missing_sentinels=sentinels)
        self.carbon_rescale = CarbonRescaleService(missing_sentinels=sentinels)
        self.kiln_sentinel = KilnSentinelService(KilnSentinelConfig.from_limits_dict(limits))
        self.rotary_combine = RotaryCombineService(feature_dim=len(FEATURE_KEYS))
        self.default_opt_config = OptimizerConfig(
            len(FEATURE_KEYS),
            float(opt_defaults.get("learning_rate", 0.04)),
            float(opt_defaults.get("ridge_alpha", 0.015)),
            float(opt_defaults.get("max_grad_norm", 4.0)),
            True,
        )
        self.ledger = CathodeLedgerService(db_path=db_path, feature_dim=len(FEATURE_KEYS))
        self.density_diff = DensityDiffService()
        # Crews report concurrently: serialize the full prepare->commit critical section so
        # every handed-off continuation trains from a checkpoint that has a booked receipt.
        self._commit_lock = threading.RLock()

    def close(self) -> None:
        self.ledger.close()

    def register_rule(
        self,
        recipe_version: str,
        learning_rate: float = 0.04,
        ridge_alpha: float = 0.015,
        max_grad_norm: float = 4.0,
        notes: str = "",
    ) -> CarbonRecipeRule:
        return self.ledger.register_recipe(CarbonRecipeRule(recipe_version, learning_rate, ridge_alpha, max_grad_norm, notes))

    def _optimizer_for_recipe(self, recipe_version: str) -> TapOptimizerService:
        rule = self.ledger.get_recipe(recipe_version)
        if rule is None:
            return TapOptimizerService(self.default_opt_config)
        return TapOptimizerService(OptimizerConfig(len(FEATURE_KEYS), rule.learning_rate, rule.ridge_alpha, rule.max_grad_norm, True))

    def prepare_weighted_samples(
        self,
        readings: Sequence[HopperReading],
        recipe_version: str,
        batch_span: int = 16,
        window: SinterWindow | None = None,
    ) -> tuple[list[WeightedSample], SliceAudit, SentinelSummary, ScalingProfile]:
        slices, slice_audit = self.hopper_slice.ingest_and_slice(readings, batch_size=batch_span, window=window)
        active_raw = [r for sl in slices for r in sl.active_readings]
        profile = self.carbon_rescale.fit_and_register(active_raw, recipe_version=recipe_version)
        scaled = [s for sl in slices for s in self.carbon_rescale.transform_slice(sl, profile)]
        weighted, sentinel_summary = self.kiln_sentinel.screen_batch(active_raw, scaled)
        return weighted, slice_audit, sentinel_summary, profile

    def align_and_commit_batch(
        self,
        batch_id: str,
        readings: Sequence[HopperReading],
        recipe_version: str = "carb-v1",
        batch_span: int = 16,
        window: SinterWindow | None = None,
        shard_id: str = "multi-kiln",
        expected_revision: int | None = None,
        verify_parity: bool = True,
    ) -> AlignmentRunResult:
        """Run full 7-stage alignment, residual audit, optional 5-mode parity check, and commit."""
        with self._commit_lock:
            weighted, slice_audit, sentinel_summary, profile = self.prepare_weighted_samples(
                readings, recipe_version, batch_span, window
            )
            opt_svc = self._optimizer_for_recipe(recipe_version)
            current_rev, state_before = self.ledger.load_checkpoint()
            base_state = (
                opt_svc.switch_recipe_version(state_before, recipe_version)
                if state_before.recipe_version != recipe_version
                else state_before
            )
            working = base_state
            span = max(1, batch_span)
            slice_accumulators: list[ShardAccumulator] = []
            for idx in range(0, len(weighted), span):
                acc = self.rotary_combine.reduce_slice(weighted[idx : idx + span], f"{shard_id}-{idx}")
                slice_accumulators.append(acc)
                working = opt_svc.accumulate_shard(working, acc, recipe_version)

            state_after, step_report = opt_svc.apply_accumulated_step(working)
            # Exact sufficient statistics for the whole batch: retraction replay reconstructs
            # this same step without re-ingesting any hopper readings.
            batch_accumulator = merge_accumulators(slice_accumulators, f"{shard_id}-batch")
            residual_audit = self.density_diff.audit_step(weighted, state_before, state_after)
            parity = (
                self.density_diff.check_five_modes(weighted, base_state, opt_svc.config, max(1, min(span, 8)))
                if verify_parity and weighted
                else None
            )
            receipt = self.ledger.commit_batch(
                batch_id, shard_id, state_before, state_after, step_report,
                expected_revision if expected_revision is not None else current_rev,
                accumulator=batch_accumulator,
                optimizer_config=opt_svc.config,
            )
            return AlignmentRunResult(receipt, slice_audit, sentinel_summary, residual_audit, parity, profile)

    def retract_shard(self, batch_id: str, reason: str = "late_hopper_retraction") -> RetractionResult:
        with self._commit_lock:
            return self.ledger.retract_batch(batch_id, reason)

    def recover_ledger(self, persist: bool = False) -> LedgerRecoveryReport:
        """Rebuild checkpoint weights from the surviving booked batches (shift handover)."""
        with self._commit_lock:
            return self.ledger.recover_checkpoint(persist=persist)

    def ledger_snapshot(self, limit: int = 20) -> LedgerSnapshot:
        return self.ledger.snapshot(limit)

    def run_benchmark(self, hoppers: int = 600, batch_span: int = 32) -> ThroughputBenchReport:
        readings = generate_kiln_hopper_stream(count=hoppers, seed=1410, inject_faults=False)
        weighted, _, _, _ = self.prepare_weighted_samples(readings, "carb-v1", batch_span)
        init_state = OptimizerState.initial("carb-v1", len(FEATURE_KEYS))
        return self.density_diff.benchmark_reduction(weighted, init_state, batch_span, self.default_opt_config)
